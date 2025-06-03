from collections.abc import Callable
from functools import cached_property
from typing import Any

import torch
from jaxtyping import Float
from torch import Tensor


class SummaryMixin:
    def summary(self, *args, **kwargs):
        try:
            import torchinfo

            return torchinfo.summary(self, *args, **kwargs)
        except ImportError:
            raise ImportError(
                "torchinfo is not installed. Please install it with `pip install torchinfo`"
            )
        return None

    @cached_property
    def n_trainable_parameters(self):
        return sum(p.numel() for p in self.parameters())

    @cached_property
    def n_buffers(self):
        return sum(p.numel() for p in self.buffers())

    @property
    def device(self):
        if self.n_trainable_parameters > 0:
            return next(self.parameters()).device
        else:
            return next(self.buffers()).device


def split_symmetric_antisymmetric_double_forward(
    f: Callable, x: Any
) -> tuple[Any, Any]:
    assert hasattr(x, "__neg__"), "x must be an object with a __neg__ method"
    f_plus = f(x)
    f_minus = f(-x)
    symmetric = (f_plus + f_minus) / 2.0
    antisymmetric = (f_plus - f_minus) / 2.0
    return symmetric, antisymmetric


def split_symmetric_antisymmetric_single_forward(
    f: Callable, x: Tensor
) -> tuple[Tensor, Tensor]:
    B, L, *D = x.shape
    x_stack = torch.stack([x, -x]).view(2 * B, L, *D)
    f_stack = f(x_stack)
    f_plus, f_minus = f_stack[:B], f_stack[B:]
    symmetric = (f_plus + f_minus) / 2.0
    antisymmetric = (f_plus - f_minus) / 2.0
    return symmetric, antisymmetric


class SymmetricAntisymmetricMixin:
    def forward_symm_antisymm(
        self, x: Float[Tensor, "..."], *, single_forward: bool = True
    ) -> tuple[Float[Tensor, "..."], Float[Tensor, "..."]]:
        if single_forward:
            fwd = split_symmetric_antisymmetric_single_forward
        else:
            fwd = split_symmetric_antisymmetric_double_forward

        symmetric, antisymmetric = fwd(self.forward, x)
        return symmetric, antisymmetric
