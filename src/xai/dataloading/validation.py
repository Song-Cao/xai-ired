import warnings

import numpy as np
import pandas as pd

VARIANTS_OF_INTEREST = [
    "WT",
    "T241A",
    "S68P",
    "P203Q",
    "S68P,T241A",
    "S68P,P203Q",
    "P203Q,T241A",
    "S68P,P203Q,T241A",
    "S68P,P203Q,T241A,H244Y",
]


def create_query_based_validation_subset(
    data: pd.DataFrame,
    query: str,
    n_samples: int | None = None,
    random_state: int = 42,
) -> np.ndarray:
    if n_samples is None:
        return data.query(query).index.values
    else:
        candidates = data.query(query)
        if n_samples > len(candidates):
            warnings.warn(
                f"n_samples ({n_samples}) is greater than the number of candidates ({len(candidates)}). Using all candidates."
            )
            n_samples = len(candidates)
        return candidates.sample(
            n_samples, random_state=random_state, replace=False
        ).index.values


def create_quantile_based_validation_subset(
    data: pd.DataFrame,
    candidate_query: str = "has_s0_in_all_replica & (aa_nham > 2)",
    inclusion_query: str = "aa_variant in @VARIANTS_OF_INTEREST",
    n_quantiles: int = 10,
    n_samples_per_quantile: int = 1,
    sampling_strategy: str = "head",
    random_state: int = 42,
) -> np.ndarray:
    candidate_data = data.query(candidate_query).copy()

    # ... divide included candidates into n_quantiles groups of equal density
    candidate_data["fitness_quantile"] = pd.qcut(
        candidate_data["fitness_combined"],
        q=n_quantiles,
        labels=False,
        duplicates="drop",
    )

    # ... pick n_candidates_per_quantile from each quantile
    candidate_indices = []
    for quantile in candidate_data["fitness_quantile"].unique():
        quantile_candidates = candidate_data[
            candidate_data["fitness_quantile"] == quantile
        ]
        quantile_candidates = quantile_candidates.sort_values(
            by="fitness_combined", ascending=False
        )
        if n_samples_per_quantile == -1:
            candidate_indices.extend(
                quantile_candidates.index.tolist()
            )
            continue
        if sampling_strategy == "head":
            candidate_indices.extend(
                quantile_candidates.head(n_samples_per_quantile).index.tolist()
            )
        elif sampling_strategy == "random":
            candidate_indices.extend(
                quantile_candidates.sample(
                    n_samples_per_quantile, random_state=random_state
                ).index.tolist()
            )
        else:
            raise ValueError(f"Invalid sampling strategy: {sampling_strategy}")

    # ... add candidates based on special inclusion query
    special_candidates = data.query(inclusion_query)
    candidate_indices.extend(special_candidates.index.tolist())

    # ... remove duplicates while preserving order
    idxs = np.unique(candidate_indices)

    return idxs
