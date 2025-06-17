import copy
from collections.abc import Sequence
from functools import cached_property
from typing import Union

import numpy as np
import torch
from torch import nn

from xai.constants import STANDARD_AA_ONE_LETTER

STANDARD_AA_ALPHABET = {aa: i for i, aa in enumerate(STANDARD_AA_ONE_LETTER)}


class SequenceTokenizer:
    """Convert a sequence to a list of integers."""

    def __init__(self, alphabet: dict = STANDARD_AA_ALPHABET):
        self.alphabet = copy.deepcopy(alphabet)

    @cached_property
    def reverse_alphabet(self):
        return {v: k for k, v in self.alphabet.items()}

    @property
    def num_classes(self):
        return len(self.alphabet)

    def encode_single(self, sequence: str, to_one_hot: bool = True) -> np.ndarray:
        tokenised_seq = np.array([self.alphabet[aa] for aa in sequence])
        if to_one_hot:
            tokenised_seq = np.eye(self.num_classes)[tokenised_seq]

        return tokenised_seq

    def encode_batch(
        self, sequences: Sequence[str], to_one_hot: bool = False
    ) -> np.ndarray:
        tokenised_batch = np.stack(
            [
                self.encode_single(sequence, to_one_hot=to_one_hot)
                for sequence in sequences
            ]
        )
        return tokenised_batch

    def encode(self, data: str | Sequence[str], to_one_hot: bool = False):
        return (
            self.encode_single(data, to_one_hot)
            if isinstance(data, str)
            else self.encode_batch(data, to_one_hot)
        )

    def decode_single(
        self, sequence: Union["torch.Tensor", np.ndarray], from_one_hot: bool = False
    ) -> str:
        if from_one_hot:
            sequence = np.argmax(sequence, axis=-1)
        return "".join([self.reverse_alphabet[int(aa)] for aa in sequence])

    def decode_batch(
        self, sequences: Union["torch.Tensor", np.ndarray], from_one_hot: bool = False
    ) -> list[str]:
        if from_one_hot:
            sequences = np.argmax(sequences, axis=-1)
        return [self.decode_single(sequence) for sequence in sequences]

    def __call__(self, data: str | Sequence[str], to_one_hot: bool = False):
        return self.encode(data, to_one_hot)


class OneHotEmbedding(nn.Module):
    def __init__(
        self,
        tokenizer: SequenceTokenizer = SequenceTokenizer(),
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.device = device

    def to(self, device: torch.device):
        self.device = device
        return self

    def embed(self, seqs: list[str]) -> torch.Tensor:
        encoded = torch.tensor(
            self.tokenizer.encode_batch(seqs, to_one_hot=False),
            device=self.device,
            dtype=torch.long,
        )
        return torch.nn.functional.one_hot(
            encoded, num_classes=self.tokenizer.num_classes
        ).float()
