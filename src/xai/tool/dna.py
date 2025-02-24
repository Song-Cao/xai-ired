import biotite.sequence as seq
import numpy as np
from biotite.sequence import NucleotideSequence

HUMAN_CODON_TABLE = seq.CodonTable.load("Standard")
BACTERIAL_CODON_TABLE = seq.CodonTable.load("Bacterial, Archaeal and Plant Plastid")


def translate(
    nt_seqs: np.ndarray,
    codon_table: seq.CodonTable = BACTERIAL_CODON_TABLE,
    complete: bool = True,
    met_start: bool = False,
) -> np.ndarray:
    """Convenience function to translate from DNA to Protein."""
    _return_single = False
    if isinstance(nt_seqs, str):
        _return_single = True
        nt_seqs = [nt_seqs]

    # Preallocate output array
    aa_seqs = np.empty(len(nt_seqs), dtype=object)

    # Vectorized operation using numpy
    for i, nt_seq in enumerate(nt_seqs):
        # Convert to biotite sequence and translate
        nuc_seq = NucleotideSequence(nt_seq)
        aa_seqs[i] = str(
            nuc_seq.translate(
                complete=complete,
                codon_table=codon_table,
                met_start=met_start,
            )
        )

    if _return_single:
        assert len(aa_seqs) == 1
        return aa_seqs[0]
    return aa_seqs
