from collections.abc import Callable
from functools import cached_property
from typing import Any

import torchinfo
from jaxtyping import Float
from torch import Tensor


class SummaryMixin:
    def summary(self, *args, **kwargs):
        return torchinfo.summary(self, *args, **kwargs)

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


def split_symmetric_antisymmetric(f: Callable, x: Any) -> tuple[Any, Any]:
    assert hasattr(x, "__neg__"), "x must be an object with a __neg__ method"
    f_plus = f(x)
    f_minus = f(-x)
    symmetric = (f_plus + f_minus) / 2.0
    antisymmetric = (f_plus - f_minus) / 2.0
    return symmetric, antisymmetric


class SymmetricAntisymmetricMixin:
    def forward_symm_antisymm(
        self, x: Float[Tensor, "..."]
    ) -> tuple[Float[Tensor, "..."], Float[Tensor, "..."]]:
        symmetric, antisymmetric = split_symmetric_antisymmetric(self.forward, x)
        return symmetric, antisymmetric
