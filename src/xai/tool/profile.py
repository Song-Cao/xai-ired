import numpy as np


def get_consensus_seq(seqs: np.ndarray, profile: np.ndarray | None = None) -> str:
    """Compute the consensus sequence of a set of one-letter sequences.

    WARNING! This assumes that the sequences are all of the same length or alternatively aligned with gaps/insertions.

    Returns a byte array of the consensus sequence.
    """
    if profile is None:
        profile = get_sequence_profile(seqs)
    # ... get consensus sequence
    consensus_seq = profile.argmax(axis=0)
    # ... decode into ascii string
    return consensus_seq.astype("int8").tobytes().decode("ascii")


def get_sequence_profile(seqs: np.ndarray) -> np.ndarray:
    """Compute the sequence profile of a set of one-letter sequences.

    WARNING! This assumes that the sequences are all of the same length or alternatively aligned with gaps/insertions.

    Returns a tuple of the mode and the unique counts of the sequences.
    """
    # Convert to byte array and reshape
    seq_array = np.asarray(seqs, dtype="S").view(np.uint8).reshape(len(seqs), -1)

    # Get full count matrix using bincount (if needed)
    profile = np.apply_along_axis(lambda x: np.bincount(x, minlength=256), 0, seq_array)

    return profile
