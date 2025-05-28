from jaxtyping import Float
from torch import Tensor, nn

from xai.model.modules.mixin import SummaryMixin


class SwiGLUFeedForward(nn.Module, SummaryMixin):
    """SwiGLU feed forward layer"""

    def __init__(
        self,
        d_embed: int,
        d_ff: int | None = None,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        """A common upscale factor for d_ff/d_embed is e.g. 2 (AF3)"""
        super().__init__()

        # ... register params
        self.d_embed = d_embed
        self.d_ff = d_ff or 4 * d_embed
        self.dropout = dropout
        self.bias = bias

        # ... init parameters
        #     3 weight matrices, one for the gate, upscale & downscale
        self.to_gate = nn.Linear(d_embed, d_ff, bias=bias)
        self.to_upscale = nn.Linear(d_embed, d_ff, bias=bias)
        self.to_downscale = nn.Linear(d_ff, d_embed, bias=bias)

        # ... regularization
        self.apply_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Float[Tensor, "* d_embed"]) -> Float[Tensor, "* d_embed"]:
        gate = nn.functional.silu(self.to_gate(x))
        x = self.to_upscale(x)
        x = gate * x
        x = self.apply_dropout(x)
        x = self.to_downscale(x)
        return x


class GELUFeedForward(nn.Module, SummaryMixin):
    """GELU feed forward layer"""

    def __init__(
        self,
        d_embed: int,
        d_ff: int | None = None,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()

        # ... register params
        self.d_embed = d_embed
        self.d_ff = d_ff or 4 * d_embed
        self.dropout = dropout
        self.bias = bias

        # ... init parameters
        self.to_upscale = nn.Linear(d_embed, d_ff, bias=bias)
        self.to_downscale = nn.Linear(d_ff, d_embed, bias=bias)
        self.apply_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Float[Tensor, "* d_embed"]) -> Float[Tensor, "* d_embed"]:
        x = self.to_upscale(x)
        x = nn.functional.gelu(x)
        x = self.apply_dropout(x)
        x = self.to_downscale(x)
        return x


class RELUFeedForward(nn.Module, SummaryMixin):
    """RELU feed forward layer"""

    def __init__(
        self,
        d_embed: int,
        d_ff: int | None = None,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()

        # ... register params
        self.d_embed = d_embed
        self.d_ff = d_ff or 4 * d_embed
        self.dropout = dropout
        self.bias = bias

        # ... init parameters
        self.to_upscale = nn.Linear(d_embed, d_ff, bias=bias)
        self.to_downscale = nn.Linear(d_ff, d_embed, bias=bias)
        self.apply_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Float[Tensor, "* d_embed"]) -> Float[Tensor, "* d_embed"]:
        x = self.to_upscale(x)
        x = nn.functional.relu(x)
        x = self.apply_dropout(x)
        x = self.to_downscale(x)
        return x
