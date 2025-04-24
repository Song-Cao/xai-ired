import hashlib
import os
import tarfile
import time
from typing import Literal

import numpy as np
import requests
from biotite.sequence import ProteinSequence, align
from biotite.sequence.io import fasta
from loguru import logger


def fetch_msa_from_colabfold(
    sequence: str,
    out_dir: str = None,
    endpoint_url: str = "https://api.colabfold.com",
) -> str:
    """
    Minimal function to submit a sequence to the MMseqs2 server and get an MSA.

    Args:
        sequence: A protein sequence.
        out_dir: Directory to save the MSA.
        endpoint_url: MMseqs2 API URL.

    Returns:
        str: MSA in a3m format.
    """
    # Create a temporary directory
    seq_hash = hashlib.md5(sequence.encode("utf-8")).hexdigest()
    tmp_dir = f"msa_{seq_hash}"
    tmp_dir = os.path.join(out_dir, tmp_dir) if out_dir else tmp_dir
    os.makedirs(tmp_dir, exist_ok=True)

    # Early exit if file already exists
    if os.path.exists(os.path.join(tmp_dir, f"cf_msa_{seq_hash}.tar.gz")):
        logger.info(f"MSA already exists in {tmp_dir}. Returning...")
        return os.path.join(tmp_dir, f"cf_msa_{seq_hash}.tar.gz")

    # Submit job
    logger.info("Submitting job to mmseqs2 server...")
    query = f">query_{seq_hash}\n{sequence}\n"
    res = requests.post(f"{endpoint_url}/ticket/msa", data={"q": query, "mode": "env"})
    job = res.json()
    logger.info(f"Job submitted with id: {job['id']}. Waiting for completion...")

    if job.get("status") in ["ERROR", "MAINTENANCE"]:
        raise Exception(f"MMseqs2 error: {job.get('status')}")

    # Wait for job to complete
    job_id = job["id"]
    while True:
        res = requests.get(f"{endpoint_url}/ticket/{job_id}")
        status = res.json().get("status")

        if status == "COMPLETE":
            break
        elif status in ["ERROR", "MAINTENANCE"]:
            raise Exception(f"MMseqs2 error: {status}")

        time.sleep(5)

    # Download and extract results
    logger.info("Job completed. Downloading results...")
    res = requests.get(f"{endpoint_url}/result/download/{job_id}")
    tar_file = f"{tmp_dir}/cf_msa_{seq_hash}.tar.gz"

    with open(tar_file, "wb") as f:
        f.write(res.content)
    with tarfile.open(tar_file) as tar:
        tar.extractall(tmp_dir)

    return tar_file


def parse_a3m(
    a3m_path: str, drop_insertions: Literal[True] = True
) -> tuple[align.Alignment, list[str]]:
    """
    Parse an A3M file into a biotite Alignment object.

    A3M is a standard format for Multiple Sequence Alignments (MSA) where lowercase letters
    indicate insertion characters. This function handles the parsing of A3M files and optionally
    removes insertions as per A3M format specifications.

    Args:
        a3m_path: Path to the A3M file to parse
        drop_insertions: Whether to remove insertion characters (lowercase) as per A3M format.
                         Must be True - support for keeping insertions is not implemented.

    Returns:
        alignment: A biotite Alignment object containing the aligned sequences
        ids: List of sequence identifiers from the A3M file

    Raises:
        NotImplementedError: If drop_insertions is False
    """
    if not drop_insertions:
        raise NotImplementedError("Keeping insertions is not implemented")

    # Read the A3M file
    a3m_as_fasta = fasta.FastaFile.read(a3m_path)

    # Get the sequences as strings and ids
    seqs_ungapped = []
    seq_strings = []
    ids = []

    for header, seq in a3m_as_fasta.items():
        # Remove insertion characters (lowercase) as per a3m format
        seq = "".join(c for c in seq if not c.islower())
        seq_strings.append(seq)
        # Remove gaps and null characters from ungapped sequences (TODO: Submit PR to biotite to drop 'null' characters)
        seqs_ungapped.append(ProteinSequence(seq.replace("-", "").rstrip("\x00")))
        ids.append(header)

    # Create trace from the aligned sequences
    trace = align.Alignment.trace_from_strings(seq_strings)

    # Create and return the alignment object
    alignment = align.Alignment(sequences=seqs_ungapped, trace=trace)

    return alignment, ids


def plot_msa(
    alignment: align.Alignment,
    selection: np.ndarray = None,
    box_pos0: np.ndarray = None,
    figsize: tuple = None,
    target_sequences: int = 50,
    **plot_alignment_type_kwargs,
):
    """
    Plot a selection of sequences from a Multiple Sequence Alignment with automatic sizing.

    Args:
        alignment: A biotite Alignment object containing the aligned sequences
        selection: Numpy array of indices to select from the alignment. If None,
                   automatically selects ~50 sequences evenly distributed.
        box_pos0: Numpy array of positions to draw a box around. 0-indexed.
        figsize: Tuple of (width, height) for the figure. If None, size is automatically
                 calculated based on alignment dimensions.
        spacing: Spacing between rows in the alignment visualization
        color_scheme: Color scheme for the alignment, options from biotite
        show_numbers: Whether to show sequence position numbers
        target_sequences: Target number of sequences to display when selection is None

    Returns:
        fig, ax: The matplotlib figure and axis objects
    """
    import biotite.sequence.graphics as graphics
    import matplotlib.pyplot as plt

    # Create selection if not provided
    if selection is None:
        total_sequences = len(alignment.sequences)
        # Calculate step size to get approximately target_sequences
        step = max(1, total_sequences // target_sequences)
        selection = np.arange(0, total_sequences, step)
        # If we still have too many sequences, trim down to target
        if len(selection) > target_sequences:
            # Ensure we keep first and last sequence
            keep_first_last = np.array([selection[0], selection[-1]])
            middle = selection[1:-1]
            # Randomly select from middle to reach target count
            if len(middle) > (target_sequences - 2):
                indices = np.linspace(
                    0, len(middle) - 1, target_sequences - 2, dtype=int
                )
                middle = middle[indices]
            selection = np.sort(np.concatenate([keep_first_last, middle]))

    # Calculate appropriate figure dimensions if not specified
    if figsize is None:
        width = 0.1 * len(alignment)  # Width based on alignment length
        height = 0.2 * len(selection)  # Height based on selection size
        figsize = (width, height)

    # Create the figure
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111)

    # Plot the alignment
    graphics.plot_alignment_type_based(
        ax,
        alignment[:, selection],
        labels=selection,
        symbols_per_line=len(alignment),
        show_line_position=True,
        **plot_alignment_type_kwargs,
    )

    if box_pos0 is not None:
        for pos in box_pos0:
            ax.axvspan(pos, pos + 1, edgecolor="red", fill=False)

    # Configure layout and ticks
    fig.tight_layout()
    ax.xaxis.set_ticks(
        np.arange(0, len(alignment) + 1, 10) - 0.5, np.arange(0, len(alignment) + 1, 10)
    )
    ax.set_xlim(0, len(alignment))
    ax.xaxis.set_tick_params(top=True, bottom=True, labeltop=True, labelbottom=True)

    return fig, ax
