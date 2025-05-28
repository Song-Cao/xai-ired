import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from xai.constants import DATA_PATH, SRIRED_WT_SEQ
from xai.experiments.dimsum import DimsumErrorModel, ReplicateNormalizer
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


def embed_variants(variants: list[mutation.Variant]) -> torch.Tensor:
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
    replica_normalizer = ReplicateNormalizer(anchor_replicate=0, center_wt=True)
    _df = get_nr_matrix(df.query(normalizer_model_filter), "fitness_raw")
    _data_matrix = _df.values
    _wt_mask = _df.index.str.startswith("WT")
    replica_normalizer.fit(_data_matrix, wt_mask=_wt_mask)
    df["fitness_norm"] = df.apply(
        lambda x: replica_normalizer.transform_single(
            x["fitness_raw"], x["replica"] - 1
        ),
        axis=1,
    )
    df["fitness_norm_std"] = df.groupby(["aa_variant"])["fitness_norm"].transform(
        "std", ddof=1
    )
    df["fitness_norm_mean"] = df.groupby(["aa_variant"])["fitness_norm"].transform(
        np.nanmean
    )
    df.groupby(["aa_variant", "aa_nham", "round"]).agg(
        {"replica": "nunique", "fitness_norm": ["mean", "std"]}
    )

    # Show the distribution of fitness_norm for each replicate
    import matplotlib.pyplot as plt

    for i in range(1, 4):
        plt.hist(
            df.query(f"replica == {i} & has_s0_in_all_replica & has_s1_in_all_replica")[
                "fitness_norm"
            ],
            label=f"Replicate {i}",
            bins=50,
            alpha=0.5,
        )
    plt.legend()
    plt.show()

    error_model_filter = "has_s0_in_all_replica & has_s1_in_all_replica"
    _df_error_model = df.query(error_model_filter).copy()
    fitness_mat = get_nr_matrix(_df_error_model, "fitness_norm")
    nham_mat = fitness_mat.index.map(
        _df_error_model.set_index("aa_variant").aa_nham.to_dict()
    ).values
    fitness_mat = fitness_mat.values
    s0_count_mat = get_nr_matrix(_df_error_model, "s0_count").values
    s1_count_mat = get_nr_matrix(_df_error_model, "s1_count").values

    error_model = DimsumErrorModel(
        n_bootstraps=100,
        n_samples_per_bootstrap=10_000,
        input_regularization=1e-4,
        output_regularization=1e-4,
        # optimizer="L-BFGS-B",
    )
    error_model.fit(fitness_mat, s0_count_mat, s1_count_mat, nham_mat)
    dfo = pd.DataFrame.from_records(error_model.summary_per_bootstrap_)

    # ... plot predicted vs observed std
    std_pred = error_model.predict(
        get_nr_matrix(_df_error_model, "s0_count"),
        get_nr_matrix(_df_error_model, "s1_count"),
    )

    # %%
    # ... combine fitness scores
    fitness_all = get_nr_matrix(df, "fitness_norm").clip(-10)
    std_pred_all = error_model.predict(
        # ... add pseudo-count to avoid division by zero
        get_nr_matrix(df, "s0_count").fillna(0),
        get_nr_matrix(df, "s1_count").fillna(0) + 1,
    )
    _isnan = fitness_all.isna()
    nominator = (fitness_all / std_pred_all**2).sum(axis=1)
    divisor = (std_pred_all ** (-2)).where(~_isnan).sum(axis=1)
    replica_correction = _isnan.sum(axis=1) * 0.5
    fitness_combined = nominator / divisor
    std_combined = 1 / np.sqrt(divisor) + replica_correction

    # %% Plot error model results
    import matplotlib.gridspec as gridspec
    from scipy import stats

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        fitness_combined,
        fitness_all.mean(axis=1),
        c=std_combined,
        cmap="viridis",
        alpha=0.6,
    )
    plt.plot([-5, 5], [-5, 5], "k--", label="y=x")
    plt.colorbar(scatter, label="Standard deviation")
    plt.xlabel("Combined fitness")
    plt.ylabel("Mean fitness")
    plt.title("Combined fitness vs Mean fitness")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

    # Calculate metrics for all plots
    poisson_std = (1 / s0_count_mat + 1 / s1_count_mat).mean(axis=1)
    observed_std = fitness_mat.std(axis=1, ddof=1)
    model_std = error_model.predict(s0_count_mat, s1_count_mat).mean(axis=1)

    # Create figure with 3 subplots side by side
    fig = plt.figure(figsize=(15, 5))
    gs = gridspec.GridSpec(1, 3)

    # Plot 1: Poisson vs Observed
    ax1 = plt.subplot(gs[0])
    ax1.scatter(poisson_std, observed_std, marker=".", color="gray", alpha=0.5)
    ax1.plot([0, 2.5], [0, 2.5], "k--")
    r2_1 = stats.pearsonr(poisson_std, observed_std)[0] ** 2
    spearman_1 = stats.spearmanr(poisson_std, observed_std)[0]
    ax1.set_title(f"R²={r2_1:.3f}, ρ={spearman_1:.3f}")
    ax1.set_xlabel("Poisson std")
    ax1.set_ylabel("Observed std")

    # Plot 2: Poisson vs Model
    ax2 = plt.subplot(gs[1])
    ax2.scatter(poisson_std, model_std, marker=".", color="orange", alpha=0.5)
    ax2.plot([0, 2.5], [0, 2.5], "k--")
    r2_2 = stats.pearsonr(poisson_std, model_std)[0] ** 2
    spearman_2 = stats.spearmanr(poisson_std, model_std)[0]
    ax2.set_title(f"R²={r2_2:.3f}, ρ={spearman_2:.3f}")
    ax2.set_xlabel("Poisson std")
    ax2.set_ylabel("Error model std")

    # Plot 3: Model vs Observed
    ax3 = plt.subplot(gs[2])
    ax3.scatter(model_std, observed_std, marker=".", alpha=0.5)
    ax3.plot([0, 2.5], [0, 2.5], "k--")
    r2_3 = stats.pearsonr(model_std, observed_std)[0] ** 2
    spearman_3 = stats.spearmanr(model_std, observed_std)[0]
    ax3.set_title(f"R²={r2_3:.3f}, ρ={spearman_3:.3f}")
    ax3.set_xlabel("Error model std")
    ax3.set_ylabel("Observed std")

    plt.tight_layout()
    plt.show()

    # Display outliers
    outliers = fitness_all[(fitness_combined > 1) & (fitness_all.mean(axis=1) < -1)]
    if not outliers.empty:
        # outliers["s0_count"] = s0_count_mat[outliers.index]
        # outliers["s1_count"] = s1_count_mat[outliers.index]
        outliers["fitness_mean"] = fitness_all.mean(axis=1)
        outliers["fitness_combined"] = fitness_combined[outliers.index]
        outliers["std_combined"] = std_combined[outliers.index]
        outliers["fitness_diff"] = fitness_all.mean(axis=1) - fitness_combined
        outliers = outliers.sort_values("fitness_diff", ascending=False)
        print("\nOutliers (high combined fitness but low mean fitness):")
        print(outliers)

    # %% Create training data
    df_model = (
        df.groupby(
            [
                "aa_variant",
                "aa_nham",
                "round",
                "has_s0_in_all_replica",
                "has_s1_in_all_replica",
            ]
        )
        .agg({"replica": "unique"})
        .sort_values(["aa_nham", "aa_variant"])
        .reset_index()
        .set_index("aa_variant")
    )
    df_model["fitness_combined"] = fitness_combined
    df_model["std_combined"] = std_combined
    df_model["fitness_mean"] = fitness_all.mean(axis=1)
    df_model["fitness_diff"] = fitness_all.mean(axis=1) - fitness_combined
    df_model

    # %% Plot a histogram of fitness_combined
    plt.figure(figsize=(8, 6))
    plt.hist(df_model["fitness_combined"], bins=50, edgecolor="black")
    plt.xlabel("Fitness combined")
    plt.ylabel("Frequency")
    plt.title("Histogram of fitness combined")
    plt.show()

    # %% Split into train - test based on aa_nham (aa_nham <= 2: train, aa_nham > 2: test)
    df_train = df_model[df_model["aa_nham"] <= 2]
    df_val = df_model[df_model["aa_nham"] > 2]
    # ... save to csv
    today = datetime.now().strftime("%Y-%m-%d")
    df_model.to_csv(
        os.path.join(
            DATA_PATH, "processed", f"srired_chx_cpa_ngs_fitness_merged_v{today}.csv"
        )
    )

    # %% Make simple CNN and train

    # %%

# %%
#     # ... get standard deviation of wildtype enrichment between replica to add to total variance later
#     error_model_filter = "has_s0_in_all_replica & has_s1_in_all_replica"
#     wt_enrichment_std = (
#         df.query("aa_variant == 'WT'")
#         .apply(lambda x: x.s1_count / x.s0_count, axis=1)
#         .std()
#     )
#     df["fitness_raw_std"] = df.groupby(["aa_variant"])["fitness_raw"].transform("std")
#     df["fitness_norm_std"] = df.groupby(["aa_variant"])["fitness_norm"].transform("std")

#     # ... compute count correction
#     # ... wild-type term:
#     var_wt = np.sum(
#         1 / df.query("aa_variant == 'WT'")[["s0_count", "s1_count"]].values, axis=1
#     )

#     def get_poisson_count_error(replica_idx, s0_count, s1_count, var_wt, scales=None):
#         if scales is None:
#             replica_scale = 1
#         else:
#             replica_scale = scales[replica_idx]
#         try:
#             return replica_scale * np.sqrt(
#                 (1 / s0_count) + (1 / s1_count) + var_wt[replica_idx]
#             )
#         except:
#             return np.nan

#     df["sig_count_raw"] = df.apply(
#         lambda x: get_poisson_count_error(
#             x.replica - 1,
#             x["s0_count"],
#             x["s1_count"],
#             var_wt,
#             replica_normalizer.scale_,
#         ),
#         axis=1,
#     )

#     # ... prepare data for error model
#     import itertools

#     _df_error_model = df.query(error_model_filter).copy()
#     fitness_mat = get_nr_matrix(_df_error_model, "fitness_norm")
#     nham_mat = fitness_mat.index.map(
#         _df_error_model.set_index("aa_variant").aa_nham.to_dict()
#     ).values.reshape(-1, 1)
#     fitness_mat = fitness_mat.values
#     s0_count_mat = get_nr_matrix(_df_error_model, "s0_count").values
#     s1_count_mat = get_nr_matrix(_df_error_model, "s1_count").values
#     sig_poisson_mat = get_nr_matrix(_df_error_model, "sig_count_raw").values
#     n_variants, n_replicas = fitness_mat.shape
#     replicate_subsets = []
#     for k in range(2, n_replicas + 1):
#         replicate_subsets.extend(list(itertools.combinations(range(n_replicas), k)))

#     def error_model(s0_count, s1_count, s0_scale, s1_scale, offset):
#         s0_count = np.atleast_1d(s0_count)
#         s1_count = np.atleast_1d(s1_count)
#         var_estimate = (s0_scale / s0_count) + (s1_scale / s1_count) + offset
#         return var_estimate

#     # ... define objective function
#     def loss(params):
#         params = params.reshape(3, n_replicas)

#         loss = 0.0
#         for replica in replicate_subsets:
#             subset_size = len(replica)
#             weight = (
#                 np.ones(n_variants)
#                 * subset_size
#                 / (sig_poisson_mat[:, replica]).mean(axis=1)
#             )

#             target_variance = fitness_mat[:, replica].var(axis=1)
#             s0_scale = params[0, replica]
#             s1_scale = params[1, replica]
#             offset = params[2, replica]
#             model_variance = error_model(
#                 s0_count_mat[:, replica],
#                 s1_count_mat[:, replica],
#                 s0_scale,
#                 s1_scale,
#                 offset,
#             ).mean(axis=1)

#             loss += np.sum(weight * (target_variance - model_variance) ** 2)

#         return loss

#     init_params = np.concatenate(
#         [np.ones(n_replicas), np.ones(n_replicas), np.zeros(n_replicas)]
#     )
#     bounds = [(0.1, None)] * 2 * n_replicas + [(None, None)] * n_replicas
#     res = minimize(loss, init_params, method="L-BFGS-B", bounds=bounds)


# # %%


# params, traces = fit_dimsum_error_model(df, error_model_filter, n_boot=20)
# print(params)


# def error_model(s0_count, s1_count, replica_idx):
#     return np.sqrt(
#         (params["m_in"][replica_idx] / s0_count)
#         + (params["m_out"][replica_idx] / s1_count)
#         + params["a"][replica_idx]
#     )


# sig1 = error_model(s0_mat[:, 0], s1_mat[:, 0], 0)
# plt.scatter(sig1, fitness_mat.std(axis=1, ddof=1))
# sig2 = error_model(s0_mat[:, 1], s1_mat[:, 1], 1)
# plt.scatter(sig2, fitness_mat.std(axis=1, ddof=1))
# sig3 = error_model(s0_mat[:, 2], s1_mat[:, 2], 2)
# plt.scatter(sig3, fitness_mat.std(axis=1, ddof=1))

# %%
