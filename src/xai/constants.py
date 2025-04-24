import os
from typing import Final

import dotenv

dotenv.load_dotenv()

PROJECT_PATH = os.getenv(
    "PROJECT_PATH",
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
)
DATA_PATH = os.getenv("DATA_PATH", os.path.join(PROJECT_PATH, "data"))
SHARED_PATH = os.getenv("SHARED_PATH", os.path.join(PROJECT_PATH, "outputs", "shared"))

AA_CODE_TO_LETTER: Final[dict[str, str]] = {
    "ALA": "A",
    "CYS": "C",
    "ASP": "D",
    "GLU": "E",
    "PHE": "F",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LYS": "K",
    "LEU": "L",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "GLN": "Q",
    "ARG": "R",
    "SER": "S",
    "THR": "T",
    "VAL": "V",
    "TRP": "W",
    "TYR": "Y",
    "ASX": "B",
    "GLX": "Z",
    "UNK": "X",
    "*": " * ",
}
"""A dictionary that maps three-letter amino acid codes to one-letter codes.

Reference:
    - Biotite: https://github.com/biotite-dev/biotite/blob/v0.41.0/src/biotite/sequence/seqtypes.py#L348-L556
"""

NA_CODE_TO_LETTER: Final[dict[str, str]] = {
    "DA": "A",
    "DC": "C",
    "DG": "G",
    "DT": "T",
    "DN": "N",
    "A": "A",
    "C": "C",
    "G": "G",
    "T": "T",
    "U": "U",
    "N": "N",
}


STANDARD_AA: Final[tuple[str, ...]] = tuple(
    sorted(
        [
            "ALA",
            "ARG",
            "ASN",
            "ASP",
            "CYS",
            "GLN",
            "GLU",
            "GLY",
            "HIS",
            "ILE",
            "LEU",
            "LYS",
            "MET",
            "PHE",
            "PRO",
            "SER",
            "THR",
            "TRP",
            "TYR",
            "VAL",
        ]
    )
)
"""Tuple of the CCD codes for the standard 20 amino acids, alphabetically sorted by their CCD codes."""

STANDARD_AA_ONE_LETTER: Final[tuple[str, ...]] = tuple(
    map(AA_CODE_TO_LETTER.get, STANDARD_AA)
)
"""Tuple of the one-letter symbols for the standard 20 amino acids, alphabetically sorted by their CCD codes."""

STANDARD_RNA: Final[tuple[str, ...]] = tuple(sorted(["A", "C", "G", "U"]))
"""Tuple of the CCD codes for the standard 4 RNA nucleotides. These happen to be the same as the one-letter symbols."""

STANDARD_DNA: Final[tuple[str, ...]] = tuple(sorted(["DA", "DC", "DG", "DT"]))
"""Tuple of the CCD codes for the standard 4 DNA nucleotides. These happen to be the same as the one-letter symbols."""

STANDARD_DNA_ONE_LETTER: Final[tuple[str, ...]] = tuple(
    map(NA_CODE_TO_LETTER.get, STANDARD_DNA)
)
"""Tuple of the one-letter symbols for the standard 4 DNA nucleotides, alphabetically sorted by their CCD codes."""

STANDARD_AA_ONE_LETTER: Final[tuple[str, ...]] = tuple(
    [AA_CODE_TO_LETTER.get(aa) for aa in STANDARD_AA]
)

SRIRED_WT_SEQ: Final[str] = (
    "MRDTDVTVLGLGLMGQALAGAFLKDGHATTVWNRSEGKAGQLAEQGAVLASSARDAAEASPLVVVCVSDHAAVRAVLDPLGDVLAGRVLVNLTSGTSEQARATAEWAAERGITYLDGAIMAIPQVVGTADAFLLYSGPEAAYEAHEPTLRSLGAGTTYLGADHGLSSLYDVALLGIMWGTLNSFLHGAALLGTAKVEATTFAPFANRWIEAVTGFVSAYAGQVDQGAYPALDATIDTHVATVDHLIHESEAAGVNTELPRLVRTLADRALAGGQGGLGYAAMIEQFRSPS"
)
"""The wildtype amino acid sequence for SrIRED"""

SRIRED_CATALYTIC_RESIDUES_0: Final[tuple[int, ...]] = (93, 169, 177)
"""The 0-indexed indices of the catalytic residues in SrIRED"""

SRIRED_CATALYTIC_RESIDUES_1: Final[tuple[int, ...]] = (94, 170, 178)
"""The 1-indexed indices of the catalytic residues in SrIRED"""
