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

    @property
    def name(self) -> str:
        return {
            self.P1_IS_BETTER: "p1_is_better",
            self.SIMILAR: "similar",
            self.P0_IS_BETTER: "p0_is_better",
        }[self]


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

    def __repr__(self):
        n_rows, n_cols = self.df.shape
        return f"{self.__class__.__name__}({n_rows=}, {n_cols=}) at {hex(id(self))}"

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


def single_collate(
    batch: list[pd.Series],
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
    for row in batch:
        # ... metadata
        meta["var"].append(row.aa_variant)
        meta["seq"].append(row.aa_seq)
        meta["idx"].append(row.name)
        meta["fitness"].append(row.fitness_combined)
        meta["std"].append(row.std_combined)
        meta["has_s1_in_all_replica"].append(row.has_s1_in_all_replica)

        # ... data
        data["fitness"].append(float(row.fitness_combined))
        data["std"].append(float(row.std_combined))
        # ... compute zscore and label
        zscore = row.fitness_combined / (row.std_combined + 1e-2)
        pval = 1 - stats.norm.cdf(zscore)
        # (NOTE: The implicit p0 here is the WT, which is assumed to have fitness 0)
        if pval < 0.10:
            label = Label.P1_IS_BETTER  # p1 > p0
        elif pval < 0.90:
            label = Label.SIMILAR  # p1 ~ p0
        else:
            label = Label.P0_IS_BETTER  # p1 < p0

        high_quality = (row.has_s1_in_all_replica) & (row.fitness_combined > -2)
        data["zscore"].append(float(zscore))
        data["label"].append(int(label))
        data["high_quality"].append(high_quality)

    # Get embeddings
    seqs = meta.pop("seq")
    embeddings = embedder.embed(seqs).to(device)  # [B, L, C]
    data["embedding"] = embeddings

    # Tensors
    pin_memory = pin_memory and (device.type == "cpu")
    _t = lambda x, dtype: torch.tensor(
        x, dtype=dtype, pin_memory=pin_memory, device=device
    )
    data_tensors = {
        "embedding": embeddings.pin_memory() if pin_memory else embeddings,
        "fitness": _t(data["fitness"], dtype=torch.float32),
        "std": _t(data["std"], dtype=torch.float32),
        "zscore": _t(data["zscore"], dtype=torch.float32),
        "label": _t(data["label"], dtype=torch.long),
        "high_quality": _t(data["high_quality"], dtype=torch.bool),
    }

    # Metadata
    meta_arrays = {key: np.asarray(val) for key, val in meta.items() if key != "seq"}

    return {"data": data_tensors, "meta": meta_arrays}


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
        meta["fitness"].append((p0.fitness_combined, p1.fitness_combined))
        meta["std"].append((p0.std_combined, p1.std_combined))
        meta["has_s1_in_all_replica"].append(
            (p0.has_s1_in_all_replica, p1.has_s1_in_all_replica)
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
        data["label"].append(label.value)
        meta["label"].append(label)

        # Quality criterion:
        high_quality = (
            (p0.has_s1_in_all_replica)
            & (p1.has_s1_in_all_replica)
            & (p0.fitness_combined > -2)
            & (p1.fitness_combined > -2)
        )
        data["high_quality"].append(high_quality)

    # Get embeddings
    seqs = meta.pop("seq")
    embeddings = embedder.embed(seqs)  # [B*2, L, C]
    B2, L, C = embeddings.shape
    embeddings = embeddings.view(B2 // 2, 2, L, C).diff(dim=1).squeeze(1)  # [B, L, C]

    # Tensors
    pin_memory = pin_memory and (device.type == "cpu")
    _t = lambda x, dtype: torch.tensor(
        x, dtype=dtype, pin_memory=pin_memory, device=device
    )
    data_tensors = {
        "embedding": embeddings.pin_memory() if pin_memory else embeddings,
        "fitness": _t(data["fitness"], dtype=torch.float32),
        "std": _t(data["std"], dtype=torch.float32),
        "zscore": _t(data["zscore"], dtype=torch.float32),
        "label": _t(data["label"], dtype=torch.long),
        "high_quality": _t(data["high_quality"], dtype=torch.bool),
    }

    # Metadata
    meta_arrays = {key: np.asarray(val) for key, val in meta.items() if key != "seq"}

    return {"data": data_tensors, "meta": meta_arrays}
