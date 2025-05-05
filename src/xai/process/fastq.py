import gzip
from typing import Literal

import numpy as np
import pandas as pd
from biotite.sequence.io import fastq
from loguru import logger
from tqdm.auto import tqdm


def read_fastq(
    file_path: str,
    offset: int
    | tuple[
        int, Literal["Sanger", "Solexa", "Illumina-1.3", "Illumina-1.5", "Illumina-1.8"]
    ] = "Sanger",
):
    open_func = gzip.open if file_path.endswith(".gz") else open
    with open_func(file_path, "rt") as f:
        return fastq.FastqFile.read(f, offset=offset)


def prob_to_phred(prob: float | np.ndarray) -> float | np.ndarray:
    """Convert error probabilities to phred scores."""
    return -10 * np.log10(prob)


def phred_to_prob(phred: float | np.ndarray) -> float | np.ndarray:
    """Convert phred scores to error probabilities."""
    return 10.0 ** (-phred / 10.0)


def fastq_to_df(
    fq: fastq.FastqFile | str,
    add_id: bool = True,
    add_seq: bool = True,
    add_phred: bool = True,
    select: slice | None = None,
    offset: str | None = None,
) -> pd.DataFrame:
    if isinstance(fq, str):
        if offset is None:
            logger.warning("No offset provided, using default Sanger offset")
            offset = "Sanger"
        fq = read_fastq(fq, offset=offset)

    # Pre-allocate lists with known size for better memory efficiency
    n_rows = (
        len(fq)
        if select is None
        else (select.stop - select.start) // (select.step or 1)
    )
    data = {
        "nt_seq_len": np.empty(n_rows, dtype=np.int32),
        "min_phred": np.empty(n_rows, dtype=np.int8),
        "q1_phred": np.empty(n_rows, dtype=np.int8),
        "q5_phred": np.empty(n_rows, dtype=np.int8),
        "q10_phred": np.empty(n_rows, dtype=np.int8),
        "median_phred": np.empty(n_rows, dtype=np.int8),
    }
    if add_id:
        data["id"] = [None] * n_rows
    if add_seq:
        data["nt_seq"] = [None] * n_rows
    if add_phred:
        data["phred"] = [None] * n_rows

    # Calculate percentiles in one operation using np.percentile
    percentiles = [1, 5, 10, 50]  # 50 for median

    if select is not None:
        select = slice(*select.indices(len(fq)))

    for i, (id, (nt_seq, phred_scores)) in tqdm(
        enumerate(fq.items()), total=n_rows, desc="Processing reads"
    ):
        if select is not None:
            if (i - select.start) % select.step != 0:
                continue
            elif i >= select.stop:
                break

        if add_id:
            data["id"][i] = id
        if add_seq:
            data["nt_seq"][i] = nt_seq
        if add_phred:
            data["phred"][i] = phred_scores

        # Compute all stats at once
        phred_array = np.array(phred_scores)
        data["nt_seq_len"][i] = len(nt_seq)
        data["min_phred"][i] = np.min(phred_array)
        percs = np.percentile(phred_array, percentiles)
        data["q1_phred"][i] = percs[0]
        data["q5_phred"][i] = percs[1]
        data["q10_phred"][i] = percs[2]
        data["median_phred"][i] = percs[3]

    return pd.DataFrame(data)


def compute_bayes_consensus(
    reads: list[str], phreds: list[np.ndarray], phred_cap: float = 80.0
) -> tuple[str, np.ndarray, bool]:
    """
    Combine phred scores using Bayes rule, under the assumption that all reads are from the same underlying sequence.

    Args:
        reads: List of nucleotide sequences for each read
        phreds: List of phred score arrays for each read

    Returns:
        tuple: (consensus_seq, combined_phred, likely_same_gene) - The consensus sequence and phred scores,
            and a boolean indicating if the reads are likely to come from the same gene
    """
    # Get sequence length
    seq_len = len(reads[0])

    # Nucleotide mapping for vectorized operations
    nt_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    inv_nt_map = {0: "A", 1: "C", 2: "G", 3: "T"}

    # Initialize prior probabilities (equal for all nucleotides)
    # Shape: (4, seq_len) - rows represent A, C, G, T; columns are positions
    nt_probs = np.ones((4, seq_len)) * 0.25

    # Track nucleotide counts at each position for fast consensus determination
    nt_counts = np.zeros((4, seq_len), dtype=int)
    max_phreds = np.zeros((4, seq_len), dtype=float)

    # Process each read
    for seq, phred in zip(reads, phreds, strict=False):
        assert len(seq) == len(phred), (
            f"Sequence and phred score arrays must be the same length: {len(seq)} != {len(phred)}"
        )
        assert len(seq) == seq_len, f"Sequence length mismatch: {len(seq)} != {seq_len}"

        # Convert phreds to error probabilities
        error_probs = phred_to_prob(phred)

        # For each position in this read
        for pos in range(seq_len):
            # Get current nucleotide and its index
            current_nt = seq[pos]
            if current_nt not in nt_map:  # Handle non-standard bases (N, etc.)
                continue

            nt_idx = nt_map[current_nt]
            nt_counts[nt_idx, pos] += 1
            max_phreds[nt_idx, pos] = max(max_phreds[nt_idx, pos], phred[pos])
            # Current error probability at this position
            error_prob = error_probs[pos]

            # Create likelihood array for this observation
            # Correct base has probability (1-error_prob)
            # Incorrect bases share error_prob/3 probability
            likelihoods = np.ones(4) * (error_prob / 3)
            likelihoods[nt_idx] = 1 - error_prob

            # Update probabilities using Bayes rule (vectorized across nucleotides)
            # P(nt|obs) ∝ P(obs|nt) * P(nt)
            nt_probs[:, pos] *= likelihoods

    # Normalize probabilities at each position
    col_sums = nt_probs.sum(axis=0)
    col_sums = np.where(col_sums == 0, 1.0, col_sums)  # Avoid division by zero
    nt_probs = nt_probs / col_sums

    # Determine consensus sequence and convert posterior to phred scores
    consensus_indices = np.argmax(nt_probs, axis=0)
    consensus_seq = "".join(inv_nt_map[idx] for idx in consensus_indices)

    # Convert to phred scores (Q = -10*log10(1-p))
    # Use maximum probability at each position
    max_probs = nt_probs.max(axis=0)
    combined_phred = prob_to_phred(1 - max_probs)
    combined_phred = np.clip(combined_phred, 0, phred_cap)

    # Quick estimate if the sequence reads are likely to come from the same gene
    #   ... identify any position where 2 or more reads have a phred score > 0
    disputed_pos = np.where((max_phreds > 0).sum(axis=0) > 1)[0]
    likely_same_gene = True
    #   ... get the most disputed position (i.e. the max second highest phred score)
    if len(disputed_pos) > 0:
        disputed_phreds = max_phreds[:, disputed_pos]
        disputed_phreds = np.sort(disputed_phreds, axis=0)[::-1]
        max_second_phred = np.max(disputed_phreds[1, :])
        #   ... if the max second highest phred score is , then it's likely that the reads are not from the same gene
        likely_same_gene = 10 ** (max_second_phred / 10) < len(reads)

    return consensus_seq, combined_phred, likely_same_gene
