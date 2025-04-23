import gzip
from typing import Literal

import numpy as np
import pandas as pd
from biotite.sequence.io import fastq
from tqdm.auto import tqdm


def read_fastq(
    file_path: str,
    offset: int
    | tuple[
        int, Literal["Sanger", "Solexa", "Illumina-1.3", "Illumina-1.5", "Illumina-1.8"]
    ] = "Sanger",
):
    with gzip.open(file_path, "rt") as f:
        return fastq.FastqFile.read(f, offset=offset)


def phred_to_prob(phred: int | float | np.ndarray) -> float | np.ndarray:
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

    for i, (id, (nt_seq, phred_scores)) in tqdm(enumerate(fq.items()), total=n_rows):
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
