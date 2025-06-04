import einops
import torch
import torch.nn as nn
from jaxtyping import Float

# from dataclasses import dataclass
from pydantic.dataclasses import dataclass

from xai.model.modules.embed import IntegerEmbedding
from xai.model.modules.mixin import SummaryMixin, SymmetricAntisymmetricMixin
from xai.model.modules.pooling import PoolingStrategy


def split_symmetric_antisymmetric(f, x):
    f_plus = f(x)
    f_minus = f(-x)
    symmetric = (f_plus + f_minus) / 2.0
    antisymmetric = (f_plus - f_minus) / 2.0
    return symmetric, antisymmetric


@dataclass
class SimpleTransformerConfig:
    d_in: int
    d_embed: int
    d_ff: int
    d_out: int
    n_layers: int = 4
    n_heads: int = 8
    max_seq_len: int = 1_000
    dropout: float = 0.1
    pos_embedding: IntegerEmbedding = IntegerEmbedding.SINUSOIDAL
    pooling: PoolingStrategy = PoolingStrategy.MEAN


def squash(x, eps=1e-4):
    return torch.sign(x) * torch.log1p(torch.abs(x) / eps)


class SimpleTransformer(nn.Module, SummaryMixin, SymmetricAntisymmetricMixin):
    def __init__(
        self,
        cfg: SimpleTransformerConfig,
    ):
        super().__init__()

        self.in_proj = nn.Linear(cfg.d_in, cfg.d_embed, bias=False)
        self.pos_embed = cfg.pos_embedding.build(
            d_embed=cfg.d_embed, max_int=cfg.max_seq_len
        )
        self.in_norm = nn.LayerNorm(cfg.d_embed)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_embed,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.trunk = nn.TransformerEncoder(encoder_layer, num_layers=cfg.n_layers)

        self.pooling = cfg.pooling.build(seq_dim=1)
        self.out_proj = nn.Linear(cfg.d_embed, cfg.d_out, bias=False)
        # self.out_proj = nn.Sequential(
        #     nn.LayerNorm(cfg.d_embed),
        #     nn.Dropout(cfg.dropout),
        #     nn.Linear(cfg.d_embed, cfg.d_embed // 2, bias=False),
        #     nn.GELU(),
        #     nn.Dropout(cfg.dropout / 2),
        #     nn.Linear(cfg.d_embed // 2, cfg.d_out, bias=False),
        # )

    def forward(
        self, x: Float[torch.Tensor, "B L C"]
    ) -> Float[torch.Tensor, "B D_OUT"]:
        B, L, C = x.shape
        # x = squash(x, eps=1e-2)
        x = squash(x, eps=1e-4)
        x = self.in_proj(x)
        x = x + self.pos_embed(torch.arange(L, device=x.device))
        x = self.in_norm(x)
        x = self.trunk(x)
        x = self.pooling(x)
        x = self.out_proj(x)
        return x


class LinearBaseline(nn.Module, SummaryMixin, SymmetricAntisymmetricMixin):
    def __init__(
        self, d_in: int = 960, d_out: int = 1, d_embed: int = 64, max_seq_len: int = 292
    ):
        super().__init__()
        self.channel_proj = nn.Linear(d_in, d_embed, bias=False)
        self.pos_proj = nn.Linear(max_seq_len, 1, bias=False)
        self.out_proj = nn.Linear(d_embed, d_out, bias=False)

    def forward(
        self, x: Float[torch.Tensor, "B L C"]
    ) -> Float[torch.Tensor, "B D_OUT"]:
        B, L, C = x.shape
        x = self.channel_proj(x)
        x = einops.rearrange(x, "B L C -> B C L")
        x = self.pos_proj(x)
        x = x.squeeze(-1)
        x = self.out_proj(x)
        return x
