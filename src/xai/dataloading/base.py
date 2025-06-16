import itertools
from collections import defaultdict
from enum import IntEnum

import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
from loguru import logger

from xai.embedding.base import EmbedderWithCache
from xai.tool.torch_utils import device_of


class Label(IntEnum):
    P1_IS_BETTER = 0
    SIMILAR = 1
    P0_IS_BETTER = 2

    @classmethod
    def get_cost_matrix(cls):
        return np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]])


class PairSampler:
    def __init__(
        self,
        idxs: np.ndarray,
        random_state: int | None = None,
        buffer_size: int = 1_000_000,
        shuffle: bool = True,
        symmetric: bool = False,
    ):
        self.idxs = idxs
        self.buffer_size = buffer_size
        self.rng = np.random.default_rng(random_state)
        self.shuffle = shuffle
        self.symmetric = symmetric

        # If buffer size is smaller than 10% of the number of pairs, warn
        if self.buffer_size < 0.1 * len(self):
            logger.warning(
                "Buffer size is less than 10% of the number of pairs. This will restrict randomness."
            )

    def __len__(self):
        n = len(self.idxs)
        n_choose_2 = n * (n - 1) // 2
        return 2 * n_choose_2 if self.symmetric else n_choose_2

    def __iter__(self):
        if self.shuffle:
            idxs = self.idxs[self.rng.permutation(len(self.idxs))]
        else:
            idxs = self.idxs

        pair_iter = itertools.combinations(idxs.tolist(), 2)
        if self.symmetric:
            swapped_iterator = itertools.combinations(idxs[::-1].tolist(), 2)
            pair_iter = itertools.chain(pair_iter, swapped_iterator)

        buffer = []
        for pair in pair_iter:
            buffer.append(pair)
            if len(buffer) >= self.buffer_size:
                if self.shuffle:
                    self.rng.shuffle(buffer)
                for p in buffer:
                    yield p
                buffer = []

        # Handle remaining pairs in buffer
        if buffer:
            if self.shuffle:
                self.rng.shuffle(buffer)
            for p in buffer:
                yield p


class DeterministicPairSampler:
    def __init__(self, idxs: np.ndarray, **kwargs):
        assert idxs.ndim == 2 and idxs.shape[1] == 2
        self.idxs = idxs
        self.kwargs = kwargs

    def __len__(self):
        return len(self.idxs)

    def __iter__(self):
        for pair in self.idxs:
            yield tuple(pair)


class PandasDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        if self.transform:
            row = self.transform(row)

        return row


class PairDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset: torch.utils.data.Dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __getitem__(self, idx: tuple[int, int]):
        data = (self.dataset[idx[0]], self.dataset[idx[1]])
        if self.transform:
            data = self.transform(data)
        return data


def pair_collate(
    batch: list[tuple[pd.Series, pd.Series]],
    embedder: EmbedderWithCache,
    pin_memory: bool = True,
) -> dict[str, dict]:
    """
    Collate function optimized for multiprocessing DataLoader.
    Creates tensors on CPU with pinned memory for async GPU transfer.
    """
    # ... disable pin_memory for MPS
    pin_memory = False if not torch.cuda.is_available() else pin_memory
    device = device_of(embedder)
    data: dict[str, list] = defaultdict(list)
    meta: dict[str, list] = defaultdict(list)

    # Process batch data
    for pair in batch:
        p0, p1 = pair
        # ... metadata
        meta["var"].append((p0.aa_variant, p1.aa_variant))
        meta["seq"].extend([p0.aa_seq, p1.aa_seq])
        meta["idx"].append((p0.name, p1.name))
        meta["fitness"].extend([p1.fitness_combined, p0.fitness_combined])
        meta["std"].extend([p0.std_combined, p1.std_combined])
        meta["has_s1_in_all_replica"].extend(
            [p0.has_s1_in_all_replica, p1.has_s1_in_all_replica]
        )

        # ... data (test hypothesis p1 > p0)
        fitness = p1.fitness_combined - p0.fitness_combined
        std = np.sqrt(p0.std_combined**2 + p1.std_combined**2)
        zscore = fitness / std
        pval = 1 - stats.norm.cdf(zscore)
        if pval < 0.10:
            label = Label.P1_IS_BETTER  # p1 > p0
        elif pval < 0.90:
            label = Label.SIMILAR  # p1 ~ p0
        else:
            label = Label.P0_IS_BETTER  # p1 < p0

        data["fitness"].append(float(fitness))
        data["std"].append(float(std))
        data["zscore"].append(float(zscore))
        data["pval_p1>p0"].append(float(pval))
        data["label"].append(label.value)

        # Quality criterion:
        high_quality = (
            (p0.has_s1_in_all_replica)
            & (p1.has_s1_in_all_replica)
            & (p0.fitness_combined > -2)
            & (p1.fitness_combined > -2)
        )
        data["high_quality"].append(high_quality)

    # Get embeddings
    embeddings = embedder.embed(meta["seq"])
    N, L, C = embeddings.shape
    embeddings = embeddings.view(N // 2, 2, L, C).diff(dim=1).squeeze(1)

    # Tensors
    if device.type == "cpu":
        data_tensors = {
            # TODO: Fix this
            "embedding": embeddings.pin_memory() if pin_memory else embeddings,
            "fitness": torch.tensor(
                data["fitness"], dtype=torch.float32, pin_memory=pin_memory
            ),
            "std": torch.tensor(
                data["std"], dtype=torch.float32, pin_memory=pin_memory
            ),
        }
    else:
        data_tensors = {
            "embedding": embeddings,
            "fitness": torch.tensor(
                data["fitness"], dtype=torch.float32, device=device
            ),
            "std": torch.tensor(data["std"], dtype=torch.float32, device=device),
            "label": torch.tensor(data["label"], dtype=torch.long, device=device),
            "high_quality": torch.tensor(
                data["high_quality"], dtype=torch.bool, device=device
            ),
        }

    # Metadata
    meta_arrays = {
        "idx": np.asarray(meta["idx"]),
        "fitness": np.asarray(meta["fitness"]),
        "std": np.asarray(meta["std"]),
        "var": np.asarray(meta["var"]),
    }

    return {"data": data_tensors, "meta": meta_arrays}
