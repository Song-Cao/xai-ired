import torch
from torch import Tensor, nn

from xai.constants import SRIRED_WT_SEQ
from xai.tool import mutation
from xai.tool.h5 import H5EmbeddingStore
from xai.tool.torch_utils import get_device


# TODO: Remove this patch
def seq_to_variant(seq: str) -> mutation.Variant:
    return mutation.Variant.from_mutated_seq(seq, wildtype=SRIRED_WT_SEQ)


class EmbedderWithCache(nn.Module):
    def __init__(
        self,
        model: nn.Module = None,
        cache: H5EmbeddingStore = None,
        device: torch.device = get_device(),
    ):
        super().__init__()
        self.cache = cache
        self.device = device
        if model is not None:
            self.model = model.to(device)
        else:
            self.model = None

    def _from_cache(self, seqs: list[str]) -> tuple[list[int], list[int], list[Tensor]]:
        if self.cache is None:
            return [], list(range(len(seqs))), []

        cache_hits, cache_misses, cache_values = [], [], []
        for i, seq in enumerate(seqs):
            variant = seq_to_variant(seq)  # TODO: Remove this patch
            if variant in self.cache:
                cache_hits.append(i)
                cache_values.append(
                    torch.as_tensor(
                        self.cache[variant], dtype=torch.float32, device=self.device
                    )
                )
            else:
                cache_misses.append(i)
        return cache_hits, cache_misses, cache_values

    def embed(self, seqs: list[str]) -> Tensor:
        # ... first check cache
        cache_hits, cache_misses, cache_values = self._from_cache(seqs)

        # ... embed cache misses
        computed_values: list[Tensor] = (
            [self.model.embed([seqs[i] for i in cache_misses])] if cache_misses else []
        )

        # ... stack cache hits and computed values
        if cache_values:
            embeddings = torch.stack(cache_values)
        elif computed_values:
            embeddings = computed_values[0]
        elif cache_values and computed_values:
            embeddings = torch.stack(cache_values + computed_values)
        else:
            raise ValueError("No embeddings found")

        # ... re-order embeddings to original order
        current_order = torch.tensor(
            cache_hits + cache_misses, dtype=torch.long, device=self.device
        )
        original_order = torch.argsort(current_order)
        embeddings = embeddings[original_order]

        return embeddings
