import functools
import gc
import time
import types
from abc import ABC
from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from lightning.fabric.utilities.rank_zero import rank_zero_only
from lightning.fabric.wrappers import _FabricOptimizer

from xai.tool.torch_utils import get_memory_usage, print_rank_0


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
        self.n_steps_since_last_log = 0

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
        step = trainer.state.get("global_step", 0)
        self.n_steps_since_last_log += 1
        if step % self.log_freq == 0:
            timings = self.timers.elapsed(*self.timers.timers.keys(), reset=True)
            timings = {
                f"timings/{k}": v / self.n_steps_since_last_log
                for k, v in timings.items()
            }

            # Log timings
            trainer.fabric.log_dict(timings, step=step)

            if trainer.fabric.is_global_zero:
                self._print_timings(timings)

    def _print_timings(self, timings: dict[str, float]):
        # Print timings
        box_width = (
            max(len(str(k)) + len(f"{v:.3f}") + 4 for k, v in timings.items()) + 4
        )
        border = "+" + "-" * box_width + "+"

        print_rank_0(border)
        header = f"Timing stats (over {self.n_steps_since_last_log} steps)"
        padding = box_width - len(header) - 4
        print_rank_0(f"| {header:<{padding}} ")
        print_rank_0(border)
        for k, v in timings.items():
            row = f"{k}: {v:.3f}"
            padding = box_width - len(row) - 4
            print_rank_0(f"| {row:<{padding}} ")
        print_rank_0(border)

        # Reset step counter
        self.n_steps_since_last_log = 0


SUMMARY_STATISTICS = types.MappingProxyType(
    {
        "mean": torch.mean,
        "std": torch.std,
        "norm": torch.norm,
        "max": torch.amax,
        "min": torch.amin,
    }
)
"""Summary statistics to log for gradients, weights, and activations."""

HISTOGRAMS = types.MappingProxyType(
    {
        "activations": lambda x: np.histogram(x.abs().cpu(), bins=40, range=(0, 10)),
        "grads": lambda x: np.histogram(x.abs().cpu(), bins=40, range=(0, 1)),
        "weights": lambda x: np.histogram(x.abs().cpu(), bins=40, range=(0, 1)),
    }
)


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
        log_grads: dict[str, callable] = SUMMARY_STATISTICS,
        log_weights: dict[str, callable] = SUMMARY_STATISTICS,
        log_activations: dict[str, callable] = SUMMARY_STATISTICS,
        log_histograms: dict[str, callable] = HISTOGRAMS,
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
        self.log_histograms = log_histograms
        self.keep_cache = keep_cache
        self.filter_grads = filter_grads
        self.filter_weights = filter_weights
        self.filter_activations = filter_activations

        self._hooks = []  # Store activation hooks for cleanup
        self._temp_cache = {"scalars": {}, "histograms": {}}
        self._cache = defaultdict(list)

    def on_fit_start(
        self, *, model: nn.Module = None, trainer: Any | None = None, **kwargs
    ):
        """Initialize the callback and register activation hooks."""
        # Check that we either have loggers attached or keep_cache is True, otherwise the
        #  data will be computed but not logged.
        if not self.keep_cache and not trainer.fabric.loggers:
            raise ValueError(
                "TrainingHealthTracker requires loggers or keep_cache=True. "
                "Otherwise the data will be computed but not logged."
            )

    @rank_zero_only
    def on_train_batch_start(self, *, trainer, **kwargs):
        step = trainer.state["global_step"]
        model = trainer.state["model"]
        if (self.log_activations or "activations" in self.log_histograms) and (
            step % self.log_freq == 0
        ):
            self._register_activation_hooks(model, trainer, step)

    @rank_zero_only
    def on_before_optimizer_step(self, trainer: Any | None = None, **kwargs):
        """Log gradients, weights, and activations before optimizer step."""
        step = trainer.state.get("global_step", 0)

        if step % self.log_freq == 0:
            model = trainer.state["model"]

            # Collect weight & gradient stats
            _should_log_some_grads = self.log_grads or ("grads" in self.log_histograms)
            _should_log_some_weights = self.log_weights or (
                "weights" in self.log_histograms
            )
            if _should_log_some_grads or _should_log_some_weights:
                self._collect_parameter_stats(trainer, model, step)

            # Log all collected stats at once using trainer's fabric instance
            if (
                len(self._temp_cache["scalars"]) > 0
                and hasattr(trainer, "fabric")
                and trainer.fabric.loggers
            ):
                trainer.fabric.log_dict(
                    self._temp_cache["scalars"],
                    step=step,
                )

            if self.keep_cache:
                self._cache["step"].append(torch.tensor(step))
                for key, value in self._temp_cache["scalars"].items():
                    self._cache[key].append(value)
                for key, value in self._temp_cache["histograms"].items():
                    if key.endswith("hist"):
                        self._cache[key].append(value)

    def on_train_batch_end(self, **kwargs):
        """Called at the end of a training batch - clear temporary cache."""
        self._temp_cache["scalars"].clear()
        self._temp_cache["histograms"].clear()
        self._remove_activation_hooks()

    def on_fit_end(self, **kwargs):
        """Clean up activation hooks at the end of training."""
        self._remove_activation_hooks()

    def on_validation_epoch_start(self, *, trainer: Any, **kwargs):
        # Temporarily remove any hooks for validation
        self._remove_activation_hooks()

    @rank_zero_only
    def on_save_checkpoint(
        self, *, state: dict[str, Any], trainer: Any | None = None, **kwargs
    ):
        self._remove_activation_hooks()

    def _collect_parameter_stats(self, trainer, model, step: int):
        """Collect gradient and weight statistics in a single parameter iteration."""
        cache = self._temp_cache  # alias

        for name, param in model.named_parameters():
            # Gradient stats
            if (
                (self.log_grads or "grads" in self.log_histograms)
                and param.grad is not None
                and self._should_track_grad(name)
            ):
                grad = param.grad.detach()
                for stat_name, stat_fn in self.log_grads.items():
                    cache["scalars"]["grads/" + name + "/" + stat_name] = stat_fn(grad)
                if "grads" in self.log_histograms:
                    counts, bin_edges = self.log_histograms["grads"](grad)
                    cache["histograms"]["grads/" + name + "/hist"] = counts
                    cache["histograms"]["grads/" + name + "/hist_bin_edges"] = bin_edges
                    self._log_histograms(
                        trainer, "grads/" + name, grad, counts, bin_edges, step
                    )

            # Weight stats
            if (
                self.log_weights or "weights" in self.log_histograms
            ) and self._should_track_weight(name):
                for stat_name, stat_fn in self.log_weights.items():
                    cache["scalars"]["weights/" + name + "/" + stat_name] = stat_fn(
                        param.data
                    )
                if "weights" in self.log_histograms:
                    counts, bin_edges = self.log_histograms["weights"](param.data)
                    cache["histograms"]["weights/" + name + "/hist"] = counts
                    cache["histograms"]["weights/" + name + "/hist_bin_edges"] = (
                        bin_edges
                    )
                    self._log_histograms(
                        trainer, "weights/" + name, param.data, counts, bin_edges, step
                    )

    @functools.cache
    def _should_track_grad(self, name: str) -> bool:
        """Check if we should track gradients for this parameter."""
        if self.filter_grads is None:
            return True
        return self.filter_grads(name)

    @functools.cache
    def _should_track_weight(self, name: str) -> bool:
        """Check if we should track weights for this parameter."""
        if self.filter_weights is None:
            return True
        return self.filter_weights(name)

    @functools.cache
    def _should_track_activation(self, name: str, module_type: type[nn.Module]) -> bool:
        """Check if we should track activations for this module."""
        if self.filter_activations is None:
            return True
        return self.filter_activations(name, module_type)

    def _register_activation_hooks(self, model, trainer, step: int):
        """Register forward hooks to accumulate activations."""
        cache = self._temp_cache  # alias

        def create_activation_hook(name):
            def hook(module, input, output):
                if isinstance(output, torch.Tensor) and (step % self.log_freq == 0):
                    output = output.detach()
                    for stat_name, stat_fn in self.log_activations.items():
                        cache["activations/" + name + "/" + stat_name] = stat_fn(output)
                    if "activations" in self.log_histograms:
                        counts, bin_edges = self.log_histograms["activations"](output)
                        cache["histograms"]["activations/" + name + "/hist"] = counts
                        cache["histograms"][
                            "activations/" + name + "/hist_bin_edges"
                        ] = bin_edges
                        self._log_histograms(
                            trainer,
                            "activations/" + name,
                            output,
                            counts,
                            bin_edges,
                            step,
                        )

            return hook

        # Register hooks for filtered modules
        for name, module in model.named_modules():
            if self._should_track_activation(name, type(module)):
                hook = module.register_forward_hook(create_activation_hook(name))
                self._hooks.append(hook)

    @rank_zero_only
    def _log_histograms(self, trainer, name, output, counts, bin_edges, step):
        for logger in trainer.fabric.loggers:
            if logger.__class__.__name__ == "TensorBoardLogger":
                self._log_tensorboard_histogram(
                    logger, name, output, counts, bin_edges, step
                )
            elif logger.__class__.__name__ == "WandbLogger":
                self._log_wandb_histogram(logger, name, counts, bin_edges, step)

    @rank_zero_only
    def _log_tensorboard_histogram(
        self,
        logger: "TensorBoardLogger",
        name: str,
        output: torch.Tensor,
        counts: np.ndarray,
        bin_edges: np.ndarray,
        step: int,
    ):
        cum_counts = np.cumsum(np.greater(counts, 0))
        start, end = np.searchsorted(cum_counts, [0, cum_counts[-1] - 1], side="right")
        start = int(start)
        end = int(end) + 1
        del cum_counts

        # TensorBoard only includes the right bin edges. To still have the leftmost limit
        # included, we include an empty bin left.
        # If start == 0, we need to add an empty one left, otherwise we can just include the bin left to the
        # first nonzero-count bin:
        counts = (
            counts[start - 1 : end]
            if start > 0
            else np.concatenate([[0], counts[:end]])
        )
        bin_edges = bin_edges[start : end + 1]
        logger.experiment.add_histogram_raw(
            name + "/hist",
            min=output.amin().item(),
            max=output.amax().item(),
            num=output.numel(),
            sum=output.sum().item(),
            sum_squares=output.pow(2).sum().item(),
            bucket_limits=bin_edges.tolist(),
            bucket_counts=counts.tolist(),
            global_step=step,
            walltime=None,
        )

    @rank_zero_only
    def _log_wandb_histogram(
        self,
        logger: "WandbLogger",
        name: str,
        counts: np.ndarray,
        bin_edges: np.ndarray,
        step: int,
    ):
        import wandb

        logger.experiment.log(
            {
                name + "/hist": wandb.Histogram(np_histogram=(counts, bin_edges)),
                "trainer/global_step": step,
            },
        )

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
                "torchinfo not installed. Please install it to use this callback."
            )


class PrintCallback(BaseCallback):
    """Callback to print training progress at specified intervals."""

    def __init__(self, log_freq: int = 1):
        super().__init__()
        self.log_freq = log_freq
        self.start_time = None

    @rank_zero_only
    def on_train_epoch_start(self, **kwargs):
        """Reset timing at the start of each epoch."""
        self.start_time = time.time()

    @rank_zero_only
    def on_train_batch_end(
        self,
        *,
        trainer: "FabricTrainer",
        loss: torch.Tensor,
        grad_norm: float | None,
        **kwargs,
    ):
        """Print training progress at specified intervals."""
        step = trainer.state.get("global_step", 0)
        epoch = trainer.state.get("current_epoch", 0)

        # Print on first step or at specified intervals
        if step == 0 or (step + 1) % self.log_freq == 0:
            if self.start_time is None:
                self.start_time = time.time()
                return

            elapsed = time.time() - self.start_time
            steps_per_second = self.log_freq / elapsed if elapsed > 0 else 0
            scheduler = trainer.state.get("scheduler")
            lr = scheduler.get_last_lr()[0] if scheduler is not None else 0.0
            device = trainer.fabric.device

            print_rank_0(
                f"|epoch {epoch:3d} "
                f"| step {step:6d} "
                f"| {elapsed * 1000 / self.log_freq:5.1f} ms/step "
                f"| loss {loss:8.3f} "
                f"| grad_norm {grad_norm:8.3f} "
                f"| lr {lr:8.5f} "
                f"| {steps_per_second:5.2f} steps/s "
                f"| mem: {get_memory_usage(device):8.3f}GB"
            )

            self.start_time = time.time()


class LossLoggingCallback(BaseCallback):
    """Callback to log training and validation losses.

    Accumulates losses across batches and logs epoch-level aggregated metrics.
    Only logs scalar values - skips per-sample losses or computes additional
    statistics from them if needed.
    """

    def __init__(self, log_per_sample_stats: bool = False):
        """
        Args:
            log_per_sample_stats: If True, compute and log additional statistics
                from per-sample losses (std, min, max). Defaults to False.
        """
        super().__init__()
        self.log_per_sample_stats = log_per_sample_stats
        self.accumulate = defaultdict(list)

    def _is_scalar_loggable(self, value) -> bool:
        """Check if a value can be logged as a scalar."""
        if isinstance(value, torch.Tensor):
            return value.numel() == 1  # Only single-element tensors
        return isinstance(value, (int, float))

    def _extract_loggable_components(self, loss_dict: dict, prefix: str = "") -> dict:
        """Extract only scalar components from loss_dict."""
        loggable = {}

        for key, value in loss_dict.items():
            if self._is_scalar_loggable(value):
                # Direct scalar logging
                if isinstance(value, torch.Tensor):
                    loggable[prefix + key] = value.detach().cpu()
                else:
                    loggable[prefix + key] = value

            elif (
                self.log_per_sample_stats
                and isinstance(value, torch.Tensor)
                and value.numel() > 1
            ):
                # Compute statistics from per-sample losses
                if "per_sample" in key:
                    value_cpu = value.detach().cpu()
                    loggable[f"{prefix}{key}_std"] = value_cpu.std()
                    loggable[f"{prefix}{key}_min"] = value_cpu.min()
                    loggable[f"{prefix}{key}_max"] = value_cpu.max()

        return loggable

    def on_batch_end(self, name: str, outputs, loss, trainer):
        """Collect training loss from each batch."""
        step = trainer.state.get("global_step", 0)
        loss_dict = outputs.get("loss_dict", {})
        loss_dict["loss"] = loss
        loggable_components = self._extract_loggable_components(
            loss_dict, prefix=name + "/"
        )
        trainer.fabric.log_dict(
            loggable_components,
            step=step,
        )
        self.accumulate[f"{name}/loss"].append(loss)

    def on_epoch_end(self, name: str, trainer):
        step = trainer.state.get("global_step", 0)
        losses = self.accumulate.pop(name, [])
        if len(losses) == 0:
            print_rank_0(f"WARNING: No losses accumulated for {name}")
            return

        # Log main loss
        split_name = name.split("/")
        split_name[0] = split_name[0] + "-epoch"
        name = "/".join(split_name)
        mean_loss = torch.stack(losses).mean().item()
        trainer.fabric.log_dict({name: mean_loss}, step=step)

        # Print summary
        loss_summary = f"Epoch {trainer.state['current_epoch']}: {name}={mean_loss:.6f} across {len(losses)} batches."
        print_rank_0(loss_summary)

    def on_train_batch_end(self, *, outputs, trainer, **kwargs):
        """Collect training loss from each batch."""
        loss = outputs["loss"]
        self.on_batch_end("train", outputs, loss, trainer)

    def on_train_epoch_end(self, *, trainer=None, **kwargs):
        """Log aggregated training losses at end of epoch."""
        names = list(self.accumulate.keys())
        for name in names:
            if name.startswith("train"):
                self.on_epoch_end(name, trainer)

    def on_validation_batch_end(self, *, outputs, dataset_name, trainer=None, **kwargs):
        loss = outputs["loss"]
        self.on_batch_end("val/" + dataset_name, outputs, loss, trainer)

    def on_validation_epoch_end(self, *, trainer=None, **kwargs):
        """Log aggregated validation losses at end of validation epoch."""
        names = list(self.accumulate.keys())
        for name in names:
            if name.startswith("val"):
                self.on_epoch_end(name, trainer)
