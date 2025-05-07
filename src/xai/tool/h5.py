import os
from functools import lru_cache

import h5py
import numpy as np
import torch


class H5EmbeddingStore:
    """
    Memory-efficient, multiprocessing-compatible wrapper for protein embeddings stored in HDF5 format.

    Features:
    - Lazy file handle initialization for multiprocessing compatibility
    - Fast random access by header
    - Optional LRU caching for frequently accessed embeddings
    - Memory efficient - only loads requested embeddings

    Example:
        store = H5EmbeddingStore("embeddings.h5", cache_size=128)
        if "T241A" in store:
            emb = store["T241A"]  # Returns a torch.Tensor
    """

    def __init__(self, h5_path: str, cache_size: int = 0):
        """
        Initialize the embedding store with lazy file handle creation.

        Args:
            h5_path: Path to the HDF5 file containing embeddings
            cache_size: Number of embeddings to cache (0 disables caching)
        """
        self.h5_path = os.path.abspath(h5_path)  # Store absolute path for reliability
        self.cache_size = cache_size
        self._h5_handle = None
        self._embeddings = None

        # Initialize headers immediately (small memory footprint)
        with h5py.File(self.h5_path, "r") as f:
            headers = f["headers"]
            if np.issubdtype(headers.dtype, np.bytes_):
                self._headers = [h.decode("utf-8") for h in headers[:]]
            else:
                self._headers = [str(h) for h in headers[:]]
            self._header_to_idx = {
                header: idx for idx, header in enumerate(self._headers)
            }

        # Setup caching
        if cache_size > 0:
            self._get_embedding = lru_cache(maxsize=cache_size)(
                self._get_embedding_uncached
            )
        else:
            self._get_embedding = self._get_embedding_uncached

    def _ensure_file_handle(self):
        """Lazily initialize the file handle when needed."""
        if self._h5_handle is None:
            self._h5_handle = h5py.File(self.h5_path, "r")
            self._embeddings = self._h5_handle["embeddings"]

    def _get_embedding_uncached(self, header: str) -> torch.Tensor:
        """Retrieve embedding without using cache."""
        idx = self._header_to_idx[header]
        self._ensure_file_handle()
        # Copy data to ensure it's valid even if file handle is closed
        return self._embeddings[idx].copy()

    def __getitem__(self, header: str) -> torch.Tensor:
        """Get embedding by header."""
        if header not in self._header_to_idx:
            raise KeyError(f"Header '{header}' not found in embeddings file")
        return self._get_embedding(header)

    def __contains__(self, header: str) -> bool:
        """Check if header exists in the dataset."""
        return header in self._header_to_idx

    def __len__(self) -> int:
        """Get number of embeddings."""
        return len(self._headers)

    def __iter__(self):
        """Iterate over all headers."""
        return iter(self._headers)

    def keys(self):
        """Get all headers."""
        return self._headers

    def _close(self):
        """Explicitly close the file handle."""
        if self._h5_handle is not None:
            self._h5_handle.close()
            self._h5_handle = None
            self._embeddings = None

    def __del__(self):
        """Cleanup resources."""
        self._close()

    def __getstate__(self):
        """Prepare object for pickling."""
        state = self.__dict__.copy()
        # Don't pickle file handles
        state["_h5_handle"] = None
        state["_embeddings"] = None
        # If using lru_cache, need to handle that separately
        if self.cache_size > 0:
            state["_get_embedding"] = None
        return state

    def __setstate__(self, state):
        """Restore object from pickle."""
        self.__dict__.update(state)
        # Restore caching if it was enabled
        if self.cache_size > 0:
            self._get_embedding = lru_cache(maxsize=self.cache_size)(
                self._get_embedding_uncached
            )
        else:
            self._get_embedding = self._get_embedding_uncached
