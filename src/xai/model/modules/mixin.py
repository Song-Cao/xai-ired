from functools import cached_property

import torchinfo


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
