import enum

import torch
import torch.nn as nn


class PoolingStrategy(enum.Enum):
    MEAN = "mean"
    MAX = "max"
    CLS = "cls"
    ATTENTION = "attention"

    def build(self, **kwargs) -> nn.Module:
        if self == PoolingStrategy.MEAN:
            return MeanPooling(**kwargs)
        elif self == PoolingStrategy.MAX:
            return MaxPooling(**kwargs)
        elif self == PoolingStrategy.CLS:
            return CLSPooling(**kwargs)


class MeanPooling(nn.Module):
    def __init__(self, seq_dim: int = 1):
        super().__init__()
        self.seq_dim = seq_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=self.seq_dim)


class MaxPooling(nn.Module):
    def __init__(self, seq_dim: int = 1):
        super().__init__()
        self.seq_dim = seq_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.max(dim=self.seq_dim)[0]


class CLSPooling(nn.Module):
    """Learnable CLS token approach"""

    def __init__(self, d_embed: int, seq_dim: int = 1):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_embed) * 0.02)
        self.seq_dim = seq_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=self.seq_dim)  # Prepend CLS token
        return x[:, 0].mean(dim=self.seq_dim)  # Return CLS token representation


class AttentionPooling(nn.Module):
    """Learnable attention-based pooling"""

    def __init__(self, d_embed: int, seq_dim: int = 1):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(d_embed, d_embed // 4), nn.Tanh(), nn.Linear(d_embed // 4, 1)
        )
        self.seq_dim = seq_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute attention weights
        attn_weights = self.attention(x)  # (B, L, 1)
        attn_weights = torch.softmax(attn_weights, dim=self.seq_dim)

        # Weighted sum
        return (x * attn_weights).sum(dim=self.seq_dim)
