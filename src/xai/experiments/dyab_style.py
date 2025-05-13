import os

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from xai.constants import DATA_PATH, SRIRED_WT_SEQ
from xai.experiments.dimsum import ReplicateNormalizer
from xai.tool import mutation
from xai.tool.h5 import H5EmbeddingStore

# TODO: Remove this patch once we store sequence in embedding instead of variant headers
seq_to_variant = lambda seq: mutation.Variant.from_mutated_seq(
    seq, wildtype=SRIRED_WT_SEQ
)


def embed(seqs: list[str]) -> torch.Tensor:
    variants = [
        seq_to_variant(seq) for seq in seqs
    ]  # TODO: Remove this patch once we store sequence in embedding instead of variant headers
    if not all(v in embeddings for v in variants):
        raise NotImplementedError("Fresh embeddings needed....")
    return torch.stack(
        [torch.as_tensor(embeddings[v], dtype=torch.float32) for v in variants]
    )


if __name__ == "__main__":
    esmc_h5_path = os.path.join(
        DATA_PATH, "processed", "embeddings_srired_chx_cpa_esmc_300m.h5"
    )
    df_lrdms_path = os.path.join(
        DATA_PATH, "processed", "srired_chx_cpa_ngs_fitness_long_aa.csv"
    )

    df_lrdms = pd.read_csv(df_lrdms_path)
    quality_pre_filter = "(experiment == 1) & (s0_count > 15) & (s0_pop_frac > 2e-5)"
    embeddings = H5EmbeddingStore(esmc_h5_path)

    # %% DEVELOP space
    seqs = list(
        map(
            lambda v: mutation.Variant.from_str(v).get_sequence(SRIRED_WT_SEQ),
            df_lrdms.aa_variant.unique(),
        )
    )

    embed(seqs[:10])

    df = df_lrdms.query(quality_pre_filter).copy().drop(columns=["experiment"])

    # ... add a 'in_all_replicas' column to the df
    _tmp = df.groupby(["aa_variant"]).agg(
        {"replica": "nunique", "s0_count": "min", "s1_count": "min"}
    )
    df["has_s0_in_all_replica"] = df["aa_variant"].isin(
        _tmp.query("replica == 3 & s0_count > 0").index
    )
    df["s0_min_count"] = _tmp.query("replica == 3 & s0_count > 0")["s0_count"].min()
    df["has_s1_in_all_replica"] = df["aa_variant"].isin(
        _tmp.query("replica == 3 & s1_count > 0").index
    )
    df["s1_min_count"] = _tmp.query("replica == 3 & s1_count > 0")["s1_count"].min()

    # ... compute raw enrichments
    df["enrichment_raw"] = df.s1_count / df.s0_count

    def get_nr_matrix(df, values: str):
        """Get a (n_variants, n_replicas) matrix of the values"""
        return (
            df.pivot_table(
                index=["aa_variant", "aa_nham"], columns="replica", values=values
            )
            .reset_index(drop=False)
            .sort_values(["aa_nham", "aa_variant"])
            .drop(columns=["aa_nham"])
            .set_index("aa_variant")
        )

    # ... perform scale & shift for all non-na & non-inf values
    normalizer_model_filter = "has_s0_in_all_replica & has_s1_in_all_replica"
    replica_normalizer = ReplicateNormalizer(anchor_replicate=0)
    _df = get_nr_matrix(df.query(normalizer_model_filter), "fitness_raw")
    _data_matrix = _df.values
    _wt_mask = _df.index.str.startswith("WT")
    replica_normalizer.fit(_data_matrix, _wt_mask)
    df["fitness_norm"] = df.apply(
        lambda x: replica_normalizer.transform_single(
            x["fitness_raw"], x["replica"] - 1
        ),
        axis=1,
    )

    # ... get standard deviation of wildtype enrichment between replica to add to total variance later
    error_model_filter = "has_s0_in_all_replica & has_s1_in_all_replica"
    wt_enrichment_std = (
        df.query("aa_variant == 'WT'")
        .apply(lambda x: x.s1_count / x.s0_count, axis=1)
        .std()
    )
    df["fitness_raw_std"] = df.groupby(["aa_variant"])["fitness_raw"].transform("std")
    df["fitness_norm_std"] = df.groupby(["aa_variant"])["fitness_norm"].transform("std")

    # ... compute count correction
    # ... wild-type term:
    var_wt = np.sum(
        1 / df.query("aa_variant == 'WT'")[["s0_count", "s1_count"]].values, axis=1
    )

    def get_poisson_count_error(replica_idx, s0_count, s1_count, var_wt, scales=None):
        if scales is None:
            replica_scale = 1
        else:
            replica_scale = scales[replica_idx]
        try:
            return replica_scale * np.sqrt(
                (1 / s0_count) + (1 / s1_count) + var_wt[replica_idx]
            )
        except:
            return np.nan

    df["sig_count_raw"] = df.apply(
        lambda x: get_poisson_count_error(
            x.replica - 1,
            x["s0_count"],
            x["s1_count"],
            var_wt,
            replica_normalizer.scale_,
        ),
        axis=1,
    )

    # ... prepare data for error model
    import itertools

    _df_error_model = df.query(error_model_filter).copy()
    fitness_mat = get_nr_matrix(_df_error_model, "fitness_norm")
    nham_mat = fitness_mat.index.map(
        _df_error_model.set_index("aa_variant").aa_nham.to_dict()
    ).values.reshape(-1, 1)
    fitness_mat = fitness_mat.values
    s0_count_mat = get_nr_matrix(_df_error_model, "s0_count").values
    s1_count_mat = get_nr_matrix(_df_error_model, "s1_count").values
    sig_poisson_mat = get_nr_matrix(_df_error_model, "sig_count_raw").values
    n_variants, n_replicas = fitness_mat.shape
    replicate_subsets = []
    for k in range(2, n_replicas + 1):
        replicate_subsets.extend(list(itertools.combinations(range(n_replicas), k)))

    def error_model(s0_count, s1_count, s0_scale, s1_scale, offset):
        s0_count = np.atleast_1d(s0_count)
        s1_count = np.atleast_1d(s1_count)
        var_estimate = (s0_scale / s0_count) + (s1_scale / s1_count) + offset
        return var_estimate

    # ... define objective function
    def loss(params):
        params = params.reshape(3, n_replicas)

        loss = 0.0
        for replica in replicate_subsets:
            subset_size = len(replica)
            weight = (
                np.ones(n_variants)
                * subset_size
                / (sig_poisson_mat[:, replica]).mean(axis=1)
            )

            target_variance = fitness_mat[:, replica].var(axis=1)
            s0_scale = params[0, replica]
            s1_scale = params[1, replica]
            offset = params[2, replica]
            model_variance = error_model(
                s0_count_mat[:, replica],
                s1_count_mat[:, replica],
                s0_scale,
                s1_scale,
                offset,
            ).mean(axis=1)

            loss += np.sum(weight * (target_variance - model_variance) ** 2)

        return loss

    init_params = np.concatenate(
        [np.ones(n_replicas), np.ones(n_replicas), np.zeros(n_replicas)]
    )
    bounds = [(0.1, None)] * 2 * n_replicas + [(None, None)] * n_replicas
    res = minimize(loss, init_params, method="L-BFGS-B", bounds=bounds)


# %%
def fit_dimsum_error_model(
    df: pd.DataFrame,
    variant_filter: str,
    fitness_col="fitness_norm",
    poisson_col="sig_count_raw",
    n_boot=0,
    n_sample=10000,
    random_state=1603,
):
    """Fit DiMSum error model in Python, mirroring the R reference."""
    work = df.query(variant_filter).copy()

    # ---------- matrices ----------
    fitness_mat = get_nr_matrix(work, fitness_col).values
    s0_mat = get_nr_matrix(work, "s0_count").values
    s1_mat = get_nr_matrix(work, "s1_count").values
    sig_poisson_mat = get_nr_matrix(work, poisson_col).values  # SD already

    N, R = fitness_mat.shape

    # ---------- per‑variant factors ----------
    mean_cbe_sq = (sig_poisson_mat**2).mean(axis=1)  # Ew_i
    nham_arr = (
        work.drop_duplicates("aa_variant")
        .set_index("aa_variant")
        .loc[get_nr_matrix(work, fitness_col).index, "aa_nham"]
        .values
    )
    nham_counts = pd.Series(nham_arr).value_counts().to_dict()
    error_model_weighting = np.sqrt(
        np.maximum(np.vectorize(nham_counts.__getitem__)(nham_arr), np.sqrt(N))
    )  # Dw_i

    inv_Ew_Dw = 1.0 / mean_cbe_sq / error_model_weighting  # 1/Ew / Dw

    # ---------- replicate subsets (k ≥ 2) ----------
    subsets = [s for k in range(2, R + 1) for s in itertools.combinations(range(R), k)]

    # ---------- optimisation function ----------
    def _optimize_params(fit_fitness, fit_s0, fit_s1, fit_inv_ew_dw):
        def _loss(theta):
            theta = theta.reshape(3, R)
            m_in, m_out, a = theta
            loss = 0.0
            for subset in subsets:
                s = np.array(subset)
                var_emp = fit_fitness[:, s].var(axis=1, ddof=1)
                sigma2 = (m_in[s] / fit_s0[:, s] + m_out[s] / fit_s1[:, s] + a[s]).mean(
                    axis=1
                )
                resid2 = (var_emp - sigma2) ** 2
                # replicate‑subset weight nR (larger subsets contribute more)
                loss += np.sum(s.size * fit_inv_ew_dw * resid2)
            # ... regularize m_in to stay similar to each other (L1)
            loss += np.sum(np.abs(m_in - m_in.mean())) / 2.0
            # ... regularize m_out to stay similar to each other (L1)
            loss += np.sum(np.abs(m_out - m_out.mean())) / 2.0
            return loss

        x0 = np.r_[np.ones(R), np.ones(R), np.zeros(R)]
        bounds = [(1, None)] * (2 * R) + [(0, None)] * R
        sol = minimize(_loss, x0, bounds=bounds, method="L-BFGS-B")
        if not sol.success:
            raise ValueError(f"Optimization failed: {sol.message}")
        m_in_opt, m_out_opt, a_opt = sol.x.reshape(3, R)
        return {"m_in": m_in_opt, "m_out": m_out_opt, "a": a_opt}

    # ---------- main optimization and bootstrap ----------
    bootstrap = n_boot > 0
    rng = np.random.default_rng(random_state)

    # First optimize on the whole dataset
    params = _optimize_params(fitness_mat, s0_mat, s1_mat, inv_Ew_Dw)

    # Optional bootstrap
    traces = None
    if bootstrap:
        traces = {k: np.zeros((n_boot, R)) for k in params}
        for b in range(n_boot):
            # Resample indices with replacement
            idxs = rng.choice(N, size=min(n_sample, N), replace=True)

            # Get bootstrapped data
            boot_fitness = fitness_mat[idxs]
            boot_s0 = s0_mat[idxs]
            boot_s1 = s1_mat[idxs]
            boot_inv_ew_dw = inv_Ew_Dw[idxs]

            # Fit model on bootstrapped data
            boot_params = _optimize_params(
                boot_fitness, boot_s0, boot_s1, boot_inv_ew_dw
            )

            # Store bootstrap results
            for k in params:
                traces[k][b] = boot_params[k]

        # Update parameters with bootstrap mean
        for k in params:
            params[k] = traces[k].mean(axis=0)

    return params, traces


params, traces = fit_dimsum_error_model(df, error_model_filter, n_boot=20)
print(params)


def error_model(s0_count, s1_count, replica_idx):
    return np.sqrt(
        (params["m_in"][replica_idx] / s0_count)
        + (params["m_out"][replica_idx] / s1_count)
        + params["a"][replica_idx]
    )


sig1 = error_model(s0_mat[:, 0], s1_mat[:, 0], 0)
plt.scatter(sig1, fitness_mat.std(axis=1, ddof=1))
sig2 = error_model(s0_mat[:, 1], s1_mat[:, 1], 1)
plt.scatter(sig2, fitness_mat.std(axis=1, ddof=1))
sig3 = error_model(s0_mat[:, 2], s1_mat[:, 2], 2)
plt.scatter(sig3, fitness_mat.std(axis=1, ddof=1))
