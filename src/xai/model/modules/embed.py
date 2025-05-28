import enum
import math

import torch
from einops import einsum
from jaxtyping import Float, Int
from torch import Tensor, nn

from xai.model.modules.mixin import SummaryMixin


class IntegerEmbedding(enum.Enum):
    SINUSOIDAL = "sinusoidal"
    LEARNABLE = "learnable"

    def build(self, **kwargs) -> nn.Module:
        if self == IntegerEmbedding.SINUSOIDAL:
            return SinusoidalIntegerEmbedding(**kwargs)
        elif self == IntegerEmbedding.LEARNABLE:
            return LearnableIntegerEmbedding(**kwargs)


class LearnableIntegerEmbedding(nn.Module, SummaryMixin):
    def __init__(self, d_embed: int, max_int: int):
        super().__init__()
        self.d_embed = d_embed
        self.max_int = max_int
        self.embedding = nn.Embedding(max_int, d_embed)

    def forward(self, x: Int[Tensor, "* t"]) -> Float[Tensor, "* t d_embed"]:
        return self.embedding(x)


class SinusoidalIntegerEmbedding(nn.Module, SummaryMixin):
    """Sinusoidal embedding for integer features."""

    def __init__(self, d_embed: int, max_int: int, learnable: bool = False):
        super().__init__()
        assert max_int > 0, "max_int must be positive"
        self.d_embed = d_embed
        self.max_int = max_int
        self.learnable = learnable

        # ... init parameters
        num = torch.arange(max_int)  # [max_int]

        div = torch.exp(
            -math.log(2 * max_int) * torch.arange(0, d_embed, 2) / d_embed
        )  # [d_embed / 2]
        freq = einsum(num, div, "t, d -> t d")  # [max_int, d_embed / 2]
        pos_embedding = torch.zeros(max_int, d_embed)
        pos_embedding[:, 0::2] = torch.sin(freq)
        pos_embedding[:, 1::2] = torch.cos(freq)

        self.pos_embedding = nn.Parameter(pos_embedding, requires_grad=learnable)

    def forward(self, x: Int[Tensor, "* t"]) -> Float[Tensor, "* t d_embed"]:
        return self.pos_embedding[x]
