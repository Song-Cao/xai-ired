import gc
from abc import ABC
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from lightning.fabric.wrappers import _FabricOptimizer
import toolz

from xai.tool.torch_utils import print_rank_0


class BaseCallback(ABC):
    """Abstract base class used to build new callbacks.

    Where possible, use names consistent with PyTorch Lightning's callback names (see references below).
    Note that if using any callbacks directly within a Model, they must also adhere to this schema.

    NOTE:
     - All callbacks must receive `trainer` - the general trainer object that gives access to the training
        state.
     - All arguments must be passed as keyword arguments.

    References:
        - Pytorch Lightning Hooks (https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#hooks)
        - Calbacks Flow (https://pytorch-lightning.readthedocs.io/en/0.10.0/callbacks.html#callbacks)
    """

    # Epoch loops
    def on_fit_start(
        self, *, trainer: Any | None = None, model: nn.Module = None, **kwargs
    ):
        pass

    def on_fit_end(self, *, trainer: Any | None = None, **kwargs):
        pass

    # Training loop
    def on_train_epoch_start(self, *, trainer: Any | None = None, **kwargs):
        pass

    def on_train_batch_start(
        self, *, batch_idx: int, trainer: Any | None = None, **kwargs
    ):
        pass

    def on_after_train_loader_iter(self, *, trainer: Any | None = None, **kwargs):
        pass

    def on_after_train_loader_next(
        self, *, batch: Any, batch_idx: int, trainer: Any | None = None, **kwargs
    ):
        pass

    def on_after_train_step(self, **kwargs):
        pass

    def on_before_optimizer_step(
        self, *, optimizer: _FabricOptimizer, trainer: Any | None = None, **kwargs
    ):
        pass

    def on_after_optimizer_step(
        self, *, optimizer: _FabricOptimizer, trainer: Any | None = None, **kwargs
    ):
        """WARNING: Do not call this directly. The _FabricOptimizer will call this automatically at the end of optimizer.step()"""
        pass

    def on_train_batch_end(
        self,
        *,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        trainer: Any | None = None,
        **kwargs,
    ):
        pass

    def on_train_epoch_end(self, *, trainer: Any | None = None, **kwargs):
        pass

    # Validation loop
    def on_validation_epoch_start(self, *, trainer: Any | None = None, **kwargs):
        pass

    def on_validation_batch_start(
        self,
        *,
        batch: Any,
        batch_idx: int,
        num_batches: int | None = None,
        trainer: Any | None = None,
        dataset_name: str | None = None,
        **kwargs,
    ):
        pass

    def on_validation_batch_end(
        self,
        *,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        num_batches: int,
        trainer: Any | None = None,
        dataset_name: str | None = None,
        **kwargs,
    ):
        pass

    def on_validation_epoch_end(self, *, trainer: Any | None = None, **kwargs):
        pass

    # Saving and Loading
    def on_save_checkpoint(
        self, *, state: dict[str, Any], trainer: Any | None = None, **kwargs
    ):
        pass


class TimingCallback(BaseCallback):
    """Fabric callback to print timing metrics."""

    def __init__(self, **kwargs):
        from xai.tool.torch_utils import Timers

        super().__init__()
        self.log_freq = kwargs.get("log_freq", 100)
        self.timers = Timers()

    def on_train_epoch_start(self, **kwargs):
        self.timers.start("train_loader_iter")

    def on_after_train_loader_iter(self, **kwargs):
        self.timers.stop("train_loader_iter")

    def on_train_batch_start(self, **kwargs):
        self.timers.start("train_step", "train_loader_next")

    def on_after_train_loader_next(self, **kwargs):
        self.timers.start("forward_loss_backward")
        self.timers.stop("train_loader_next")

    def on_after_train_step(self, **kwargs):
        self.timers.stop("forward_loss_backward")

    def on_before_optimizer_step(self, **kwargs):
        self.timers.start("optimizer_step")

    def on_after_optimizer_step(self, **kwargs):
        self.timers.stop("optimizer_step")

    def on_train_batch_end(self, trainer, **kwargs):
        self.timers.stop("train_step")
        if trainer.state.get("global_step", 0) % self.log_freq == 0:
            timings = self.timers.elapsed(*self.timers.timers.keys(), reset=True)
            # trainer.fabric.log_dict(timings, step=trainer.state.get("global_step", 0))
            import pprint

            print_rank_0(pprint.pformat(timings))


@dataclass
class TrackerCache:
    """Cache for tracking gradients, weights, and activations."""

    cache: dict[str, float | list[float]] = field(default_factory=lambda: {})

    def is_empty(self):
        return len(self.cache) == 0

    def __repr__(self):
        return f"{self.__class__.__name__}(n_entries={len(self.cache)})"

    def _to_item_or_list(self, value: float | list[float]) -> float | list[float]:
        if isinstance(value, (float, int, np.number, list)):
            return value
        elif isinstance(value, (np.ndarray, torch.Tensor)):
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu()
            if value.size == 1:
                return value.item()
            return value.tolist()
        else:
            raise ValueError(
                f"Unsupported type: {type(value)}. Cannot convert to item or list."
            )

    def _add(self, key: str, value: float | list[float]):
        value = self._to_item_or_list(value)
        if key not in self.cache:
            self.cache[key] = []
            self.cache[key].append(value)
            return

        # Validate type and length consistency
        existing = self.cache[key][0]
        if not isinstance(value, type(existing)):
            raise ValueError(
                f"Type mismatch for {key}: expected {type(existing)}, got {type(value)}"
            )

        if isinstance(value, list) and len(value) != len(existing):
            raise ValueError(
                f"Length mismatch for {key}: expected {len(existing)}, got {len(value)}"
            )

        self.cache[key].append(value)

    def add_grad(self, name: str, value: float | list[float]):
        self._add("grads/" + name, value)

    def add_weight(self, name: str, value: float | list[float]):
        self._add("weights/" + name, value)

    def add_activation(self, name: str, value: float | list[float]):
        self._add("activations/" + name, value)

    def clear(self):
        """Reset the cache."""
        self.cache.clear()

    def update(self, other: "TrackerCache"):
        """Update the cache with another cache.

        Args:
            other: Another TrackerCache instance whose values will be appended to this cache.
        """
        for key, values in other.cache.items():
            if key not in self.cache:
                self.cache[key] = []
            self.cache[key].extend(values)


class TrainingHealthTracker(BaseCallback):
    """Fabric callback to track gradients, activations, and weights during training.

    This callback logs gradient, weight, and activation statistics at specified intervals.
    Integrates with FabricTrainer through the BaseCallback interface.

    Args:
        log_freq (int): Frequency of logging (every N steps). Defaults to 100.
        log_grads (bool): Whether to log gradient statistics. Defaults to True.
        log_weights (bool): Whether to log weight statistics. Defaults to True.
        log_activations (bool): Whether to log activation statistics. Defaults to True.
        keep_cache (bool): Whether to keep a local cache of all logged stats. Defaults to False.
        filter_grads (callable): Function (name, param) -> bool to filter gradient tracking. None means all.
        filter_weights (callable): Function (name, param) -> bool to filter weight tracking. None means all.
        filter_activations (callable): Function (name, module) -> bool to filter activation tracking.
                                     None means default types (Linear, Conv1d, Conv2d, MultiheadAttention).

    Example:
        # Track only transformer layers for activations
        def transformer_modules(name, module):
            return 'transformer' in name and isinstance(module, nn.Linear)

        callback = TrainingHealthTracker(
            log_freq=50,
            log_activations=True,
            filter_activations=transformer_modules,
            keep_cache=True
        )
        trainer = FabricTrainer(callbacks=[callback])
    """

    def __init__(
        self,
        log_freq: int = 100,
        log_grads: bool = True,
        log_weights: bool = True,
        log_activations: bool = True,
        keep_cache: bool = False,
        filter_grads: callable = None,
        filter_weights: callable = None,
        filter_activations: callable = None,
    ):
        super().__init__()
        self.log_freq = log_freq
        self.log_grads = log_grads
        self.log_weights = log_weights
        self.log_activations = log_activations
        self.keep_cache = keep_cache
        self.filter_grads = filter_grads
        self.filter_weights = filter_weights
        self.filter_activations = filter_activations

        self._hooks = []  # Store activation hooks for cleanup
        self._temp_cache = TrackerCache()
        self._cache = TrackerCache()

    def on_fit_start(self, *, model: nn.Module = None, **kwargs):
        """Initialize the callback and register activation hooks."""
        if self.log_activations:
            self._register_activation_hooks(model)

    def on_train_batch_start(self, *, trainer: Any | None = None, **kwargs):
        """Called at the start of a training batch - track current step."""
        if trainer is not None:
            self._current_step = trainer.state.get("global_step", 0)

    def on_before_optimizer_step(self, trainer: Any | None = None, **kwargs):
        """Log gradients, weights, and activations before optimizer step."""
        if trainer is None:
            return

        current_step = trainer.state.get("global_step", 0)

        if current_step % self.log_freq == 0:
            model = trainer.state.get("model")
            if model is None:
                return

            # Collect weight & gradient stats
            if self.log_grads or self.log_weights:
                self._collect_parameter_stats(model, current_step)

            # Log all collected stats at once using trainer's fabric instance
            if not self._temp_cache.is_empty() and hasattr(trainer, "fabric"):
                trainer.fabric.log_dict(
                    toolz.valfilter(
                        lambda x: isinstance(x, (float, int)), self._temp_cache.cache
                    ),
                    step=current_step,
                )

            if self.keep_cache:
                self._cache.update(self._temp_cache)

    def on_train_batch_end(self, **kwargs):
        """Called at the end of a training batch - clear temporary cache."""
        self._temp_cache.clear()

    def _collect_parameter_stats(self, model, step: int):
        """Collect gradient and weight statistics in a single parameter iteration."""
        _C = self._temp_cache  # alias

        for name, param in model.named_parameters():
            # Gradient stats
            if self.log_grads and self._should_track_grad(name, param):
                grad = param.grad
                _C.add_grad(name + "/mean", grad.mean().item())
                _C.add_grad(name + "/std", grad.std().item())
                _C.add_grad(name + "/norm", grad.norm().item())
                _C.add_grad(name + "/max", grad.max().item())
                _C.add_grad(name + "/min", grad.min().item())
                _C.add_grad(
                    name + "/hist", grad.detach().abs().histc(bins=40, min=0.0, max=1.0)
                )
                _C.add_grad(name + "/step", step)

            # Weight stats
            if self.log_weights and self._should_track_weight(name, param):
                _C.add_weight(name + "/mean", param.data.mean().item())
                _C.add_weight(name + "/std", param.data.std().item())
                _C.add_weight(name + "/norm", param.data.norm().item())
                _C.add_weight(name + "/max", param.data.max().item())
                _C.add_weight(name + "/min", param.data.min().item())
                _C.add_weight(
                    name + "/hist",
                    param.data.detach().abs().histc(bins=40, min=0.0, max=1.0),
                )
                _C.add_weight(name + "/step", step)

    def _should_track_grad(self, name: str, param: torch.Tensor) -> bool:
        """Check if we should track gradients for this parameter."""
        has_grad = param.grad is not None
        if self.filter_grads is None:
            return has_grad
        return self.filter_grads(name, param) and has_grad

    def _should_track_weight(self, name: str, param: torch.Tensor) -> bool:
        """Check if we should track weights for this parameter."""
        if self.filter_weights is None:
            return True
        return self.filter_weights(name, param)

    def _should_track_activation(self, name: str, module: nn.Module) -> bool:
        """Check if we should track activations for this module."""
        if self.filter_activations is None:
            return True
        return self.filter_activations(name, module)

    def _register_activation_hooks(self, model):
        """Register forward hooks to accumulate activations."""
        _C = self._temp_cache  # alias

        def create_activation_hook(name):
            def hook(module, input, output):
                # Use the current step stored during on_train_batch_start
                current_step = getattr(self, "_current_step", 0)
                if isinstance(output, torch.Tensor) and (
                    current_step % self.log_freq == 0
                ):
                    _C.add_activation(name + "/mean", output.mean().item())
                    _C.add_activation(name + "/std", output.std().item())
                    _C.add_activation(name + "/norm", output.norm().item())
                    _C.add_activation(name + "/max", output.max().item())
                    _C.add_activation(name + "/min", output.min().item())
                    _C.add_activation(
                        name + "/hist",
                        output.detach().abs().histc(bins=40, min=0.0, max=10.0),
                    )
                    _C.add_activation(name + "/step", current_step)

            return hook

        # Register hooks for filtered modules
        for name, module in model.named_modules():
            if self._should_track_activation(name, module):
                hook = module.register_forward_hook(create_activation_hook(name))
                self._hooks.append(hook)

    def on_fit_end(self, **kwargs):
        """Clean up activation hooks at the end of training."""
        self._remove_activation_hooks()

    def _remove_activation_hooks(self):
        """Remove activation hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def __del__(self):
        self._remove_activation_hooks()
        del self._temp_cache
        del self._cache
        gc.collect()


class ModelSummaryCallback(BaseCallback):
    """Print a summary of the model at the start of training."""

    def on_fit_start(self, *, model: nn.Module = None, **kwargs):
        try:
            import torchinfo

            print_rank_0(torchinfo.summary(model))
        except ImportError:
            print_rank_0(
                f"torchinfo not installed. Please install it to use this callback."
            )


# if __name__ == "__main__":
#     import torch
#     import torch.nn as nn
#     import numpy as np
#     callback = TrainingHealthTracker(
#         log_freq=1, log_grads=True, log_weights=True, log_activations=True, keep_cache=True
#     )
#     # Create a simple model
#     model = nn.Sequential(
#         nn.Linear(100, 100),
#         nn.ReLU(),
#         nn.LayerNorm(100),
#         nn.Linear(100, 100),
#         nn.ReLU(),
#         nn.LayerNorm(100),
#         nn.Linear(100, 100),
#         nn.ReLU(),
#         nn.LayerNorm(100),
#         nn.Linear(100, 1),
#     )
#     callback._register_activation_hooks(model)
#     loss_fn = nn.MSELoss()
#     optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
#     for i in range(10):
#         print(i)
#         callback.on_train_batch_start(trainer=None, batch=None, batch_idx=i)
#         loss = loss_fn(model(torch.randn(100)), torch.randn(1))
#         loss.backward()
#         callback.on_before_optimizer_step(model, i)
#         optimizer.step()
#         optimizer.zero_grad()
#         callback.on_train_batch_end(model, i)

#     # callback._short_term_cache.cache
#     callback._cache.cache

#     # import matplotlib.pyplot as plt
#     # plt.matshow(np.array(callback._cache.cache["activations/0/hist"]))
