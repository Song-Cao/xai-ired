import functools
import gc
import itertools
import pickle
import time
import types
from abc import ABC
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import PIL.Image
import torch
import torch.nn as nn
from lightning.fabric.utilities.rank_zero import rank_zero_only
from lightning.fabric.wrappers import _FabricOptimizer
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    mean_absolute_error,
    ndcg_score,
    precision_recall_fscore_support,
    r2_score,
)
from toolz.curried import merge_with, valfilter

import xai.tool.nested_dict as nd
from xai.dataloading.base import Label
from xai.tool.torch_utils import get_memory_usage, map_to, print_rank_0
from xai.tool.tournament import process_round_robin_trueskill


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
    def on_validation_epoch_start(
        self, *, trainer: Any | None = None, dataset_name: str | None = None, **kwargs
    ):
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

    def on_validation_epoch_end(
        self, *, trainer: Any | None = None, dataset_name: str | None = None, **kwargs
    ):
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

    def on_batch_end(self, name: str, outputs, loss, trainer, log: bool = True):
        """Collect training loss from each batch."""
        step = trainer.state.get("global_step", 0)
        loss_dict = outputs.get("loss_dict", {})
        loss_dict["loss"] = loss
        loggable_components = self._extract_loggable_components(
            loss_dict, prefix=name + "/"
        )
        if log:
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
        self.on_batch_end("train", outputs, loss, trainer, log=True)

    def on_train_epoch_end(self, *, trainer=None, **kwargs):
        """Log aggregated training losses at end of epoch."""
        names = list(self.accumulate.keys())
        for name in names:
            if name.startswith("train"):
                self.on_epoch_end(name, trainer)

    def on_validation_batch_end(self, *, outputs, dataset_name, trainer=None, **kwargs):
        loss = outputs["loss"]
        self.on_batch_end("val/" + dataset_name, outputs, loss, trainer, log=False)

    def on_validation_epoch_end(self, *, trainer=None, **kwargs):
        """Log aggregated validation losses at end of validation epoch."""
        names = list(self.accumulate.keys())
        for name in names:
            if name.startswith("val"):
                self.on_epoch_end(name, trainer)


class RankValidationViaTournament(BaseCallback):
    """Callback to log ranking performance across validation sets.

    Supports both contrastive (tournament-style) and non-contrastive ranking evaluation.
    Computes ranking correlations, classification metrics, and saves detailed results.
    """

    def __init__(
        self,
        val_loader_names: list[str] | None = None,
        labels: list[str] | None = ["p1_better", "similar", "p0_better"],
        save_results: bool = True,
    ):
        """
        Args:
            val_loader_names: List of validation loader names to process. If None, processes all.
            labels: List of label names to process. If None, processes all.
            save_results: Whether to save detailed results to disk as pickle files.
            compute_tournament_consistency: Whether to compute symmetry metrics for tournament games.
        """
        super().__init__()
        self.val_loader_names = val_loader_names
        self.save_results = save_results
        self.labels = labels

        # Will be set & reset during validation
        self.results_by_dataset = {}

    def should_run(self, dataset_name: str) -> bool:
        """Check if we should process this dataset."""
        if self.val_loader_names is None:
            return True
        return dataset_name in self.val_loader_names

    def on_validation_epoch_start(
        self,
        *,
        trainer: Any | types.NoneType = None,
        dataset_name: str | None = None,
        **kwargs,
    ):
        self.results_by_dataset = defaultdict(lambda: defaultdict(list))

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
        """Collect results from each validation batch."""
        if not self.should_run(dataset_name):
            return

        # Get cache for this dataset
        results = self.results_by_dataset[dataset_name]

        # ... and move to CPU to avoid OOM
        meta = map_to(batch["meta"], device="cpu")
        outputs = map_to(outputs, device="cpu")
        data = map_to(batch["data"], device="cpu")

        # ... record outputs and metadata for this batch
        results["data"].append(valfilter(lambda x: x.dim() == 1, data))
        results["out"].append(outputs["outputs"])
        results["loss"].append(
            {n: v for n, v in outputs["loss_dict"].items() if "per_sample" in n}
        )
        results["meta"].append(meta)

    def on_validation_epoch_end(
        self, *, trainer: Any | None = None, dataset_name: str | None = None, **kwargs
    ):
        """Compute and log ranking metrics for all datasets."""
        # If not rank 0, wait for other ranks and return
        if trainer.fabric.global_rank != 0:
            trainer.fabric.barrier()
            self.results_by_dataset = defaultdict(lambda: defaultdict(list))
            return

        # If rank 0, merge results from all ranks and log metrics
        # FIXME: Currently getting a np.str error when all_gather is called
        # all_results = trainer.fabric.all_gather(self.results_by_dataset)
        # self.results_by_dataset = defaultdict(lambda: defaultdict(list))
        # for rank_results in all_results:
        #     for dataset, results in rank_results.items():
        #         for key, values in results.items():
        #             self.results_by_dataset[dataset][key].extend(values)

        trainer.fabric.barrier()

        step = trainer.state["global_step"]
        epoch = trainer.state["current_epoch"]

        save_path = None
        if trainer.output_dir:
            save_path = Path(trainer.output_dir) / "val" / f"{dataset_name}"
            save_path.mkdir(exist_ok=True)

        for dataset_name, results in self.results_by_dataset.items():
            plots = {}
            get = lambda x: nd.get(results, x)

            results["out"] = merge_with(torch.cat, results["out"])
            results["loss"] = merge_with(torch.cat, results["loss"])
            results["meta"] = merge_with(np.concatenate, results["meta"])

            # Extract the variant indices (in the dataset) and fitness values
            idxs = get("meta.idx").flatten()
            # ... get the first occurrence of each idx
            _, first_occurrence = np.unique(idxs, return_index=True)
            idxs = idxs[first_occurrence]
            fitness = get("meta.fitness").flatten()[first_occurrence]

            # TODO: Calculate metrics for the regression task case
            ## REGRESSION TASK METRICS
            if trainer.state["cfg"].task.get("contrastive", True):
                # TODO: Factor out the contrastive metrics computation below
                ## CONTRASTIVE TASK METRICS
                true_label = np.asarray(get("meta.label"))
                pred_label = np.asarray(get("out.label_logits").argmax(-1))
                player0_idx, player1_idx = get("meta.idx").T
                n_variants = np.unique(get("meta.idx")).shape[0]
            else:
                y_pred = np.asarray(get("out.pred"))
                y_true = np.asarray(get("out.true"))

                # Compute regression metrics
                pearson_corr, _ = pearsonr(y_true, y_pred)
                spearman_corr, _ = spearmanr(y_true, y_pred)
                kendall_corr, _ = kendalltau(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)
                r2 = r2_score(y_true, y_pred)

                # Create scatter plot
                plots["fitness_regression"], ax = plt.subplots(figsize=(10, 8))
                ax.scatter(y_true, y_pred, alpha=0.6)
                min_val = min(y_true.min(), y_pred.min())
                max_val = max(y_true.max(), y_pred.max())
                ax.plot([min_val, max_val], [min_val, max_val], "k--", lw=1, alpha=0.1)
                x_range = y_true.max() - y_true.min()
                y_range = y_pred.max() - y_pred.min()
                ax.set_xlim(
                    y_true.min() - 0.05 * x_range, y_true.max() + 0.05 * x_range
                )
                ax.set_ylim(
                    y_pred.min() - 0.05 * y_range, y_pred.max() + 0.05 * y_range
                )
                ax.set_xlabel("True Values")
                ax.set_ylabel("Predicted Values")
                ax.set_title(f"{dataset_name} Fitness Regression")

                metrics_text = (
                    f"Spearman:     {spearman_corr:.3f}\n"
                    f"Kendall:      {kendall_corr:.3f}\n"
                    f"Pearson:      {pearson_corr:.3f}\n"
                    f"MAE:          {mae:.3f}\n"
                    f"R²:           {r2:.3f}"
                )

                # Add text box with nice formatting
                bbox_props = dict(
                    boxstyle="round,pad=0.5",
                    facecolor="white",
                    alpha=0.5,
                    edgecolor="gray",
                )
                ax.text(
                    0.02,
                    0.98,
                    metrics_text,
                    transform=ax.transAxes,
                    bbox=bbox_props,
                    fontsize=10,
                    verticalalignment="top",
                    fontfamily="monospace",
                )
                ax.grid(True, alpha=0.3)

                # ... generate pseudo-games from the regression task for the tournament
                player_idx = get("meta.idx")
                player0_idx, player1_idx, pred_label, true_label = [], [], [], []
                assert len(player_idx) <= 600, "Too many players for the tournament"
                for game_idx, (player0, player1) in enumerate(
                    itertools.combinations(player_idx, 2)
                ):
                    player0_idx.append(player0)
                    player1_idx.append(player1)

                    # TODO: Add tolerance
                    if y_pred[player1] > y_pred[player0]:
                        pred = Label.P1_IS_BETTER
                    elif y_pred[player1] < y_pred[player0]:
                        pred = Label.P0_IS_BETTER
                    else:
                        pred = Label.SIMILAR

                    if y_true[player1] > y_true[player0]:
                        true = Label.P1_IS_BETTER
                    elif y_true[player1] < y_true[player0]:
                        true = Label.P0_IS_BETTER
                    else:
                        true = Label.SIMILAR

                    pred_label.append(pred)
                    true_label.append(true)

                player0_idx, player1_idx = np.array(player0_idx), np.array(player1_idx)
                pred_label, true_label = np.array(pred_label), np.array(true_label)

            # Compute metrics
            metrics = self._compute_contrastive_metrics(
                true_label, pred_label, player0_idx, player1_idx
            )

            # Log metrics with dataset prefix
            flat_metrics = nd.flatten(metrics, fuse_keys=".")
            scalar_metrics = {
                f"{dataset_name}/{k}": v
                for k, v in flat_metrics.items()
                if not hasattr(v, "__len__")
            }
            if scalar_metrics:
                trainer.fabric.log_dict(scalar_metrics, step=step)

            # Get the data
            mu_pred = flat_metrics["tournament.detailed.pred_ratings.mu"]
            mu_true = flat_metrics["tournament.detailed.true_ratings.mu"]

            # Create plots
            plots["confusion_matrix"], ax = plt.subplots(figsize=(10, 8))
            disp = ConfusionMatrixDisplay.from_predictions(
                true_label,
                pred_label,
                labels=np.arange(len(self.labels)),
                display_labels=self.labels,
                ax=ax,
                cmap="Blues",
                colorbar=False,
                normalize="true",
            )
            # Create a divider for the existing axes
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.1)

            # Get the actual data range from the image
            im = disp.im_
            vmin, vmax = im.get_clim()  # Get the color limits from the image

            # Create colorbar with the same normalization as the image
            cbar = plt.colorbar(im, cax=cax)

            # If you want to force the colorbar to show 0-1 range regardless of actual data
            # (useful for normalized confusion matrices)
            im.set_clim(0, 1)
            cbar.set_ticks([0, 0.25, 0.5, 0.75, 1])
            cbar.set_ticklabels(["0", "0.25", "0.5", "0.75", "1"])

            ax.set_title(f"{dataset_name} Confusion Matrix")

            # Compute regression metrics
            y_pred = np.asarray(mu_pred)
            y_true = fitness
            pearson_corr, _ = pearsonr(y_true, y_pred)
            spearman_corr, _ = spearmanr(y_true, y_pred)
            kendall_corr, _ = kendalltau(y_true, y_pred)
            mae = mean_absolute_error(y_true, y_pred)
            r2 = r2_score(y_true, y_pred)

            # Create scatter plot
            plots[f"{dataset_name}_ranking_vs_fitness"], ax = plt.subplots(
                figsize=(10, 8)
            )
            ax.scatter(y_true, y_pred, alpha=0.6)
            min_val = min(y_true.min(), y_pred.min())
            max_val = max(y_true.max(), y_pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], "k--", lw=1, alpha=0.1)
            x_range = y_true.max() - y_true.min()
            y_range = y_pred.max() - y_pred.min()
            ax.set_xlim(y_true.min() - 0.05 * x_range, y_true.max() + 0.05 * x_range)
            ax.set_ylim(y_pred.min() - 0.05 * y_range, y_pred.max() + 0.05 * y_range)
            ax.set_xlabel("Fitness")
            ax.set_ylabel("Trueskill ranking (mu)")
            ax.set_title(f"{dataset_name} Ranking vs Fitness")

            metrics_text = (
                f"Spearman:     {spearman_corr:.3f}\n"
                f"Kendall:      {kendall_corr:.3f}\n"
                f"Pearson:      {pearson_corr:.3f}\n"
                f"MAE:          {mae:.3f}\n"
                f"R²:           {r2:.3f}"
            )

            # Add text box with nice formatting
            bbox_props = dict(
                boxstyle="round,pad=0.5",
                facecolor="white",
                alpha=0.5,
                edgecolor="gray",
            )
            ax.text(
                0.02,
                0.98,
                metrics_text,
                transform=ax.transAxes,
                bbox=bbox_props,
                fontsize=10,
                verticalalignment="top",
                fontfamily="monospace",
            )
            ax.grid(True, alpha=0.3)

            for score in ["mu", "conservative_rating"]:
                plots[f"ratings_scatter_{score}"], ax = plt.subplots(figsize=(10, 8))
                ax.scatter(mu_true, mu_pred, alpha=0.6)
                min_val = min(mu_true.min(), mu_pred.min())
                max_val = max(mu_true.max(), mu_pred.max())
                ax.plot([min_val, max_val], [min_val, max_val], "k--", lw=1, alpha=0.1)
                ax.set_xlabel(f"True Ratings ({score})")
                ax.set_ylabel(f"Predicted Ratings ({score})")
                ax.set_title(f"{dataset_name} Tournament Ratings ({score})")

                _summary = nd.get(metrics, ("tournament", score))
                metrics_text = (
                    f"Spearman:     {_summary['spearman']:.2f}\n"
                    f"Kendall:      {_summary['kendall']:.2f}\n"
                    f"Pearson:      {_summary['pearson']:.2f}\n"
                    f"MAE:          {_summary['mae']:.2f}\n"
                    f"Precision@12: {_summary['precision@12']:.2f}\n"
                    f"Recall@12:    {_summary['recall@12']:.2f}"
                )

                # Add text box with nice formatting
                bbox_props = dict(
                    boxstyle="round,pad=0.5",
                    facecolor="white",
                    alpha=0.5,
                    edgecolor="gray",
                )
                ax.text(
                    0.02,
                    0.98,
                    metrics_text,
                    transform=ax.transAxes,
                    bbox=bbox_props,
                    fontsize=10,
                    verticalalignment="top",
                    fontfamily="monospace",
                )
                ax.grid(True, alpha=0.3)

            if save_path:
                for k, v in plots.items():
                    v.savefig(save_path / f"e{epoch:04d}_s{step:06d}_{k}.pdf")

            for logger in trainer.fabric.loggers:
                # FIXME: Step logging is auto-incrementing steps somewhere which is causing errors
                if logger.__class__.__name__ == "WandbLogger":
                    # ... skip for now
                    continue

                    import wandb

                    logger.experiment.log(
                        {
                            f"{dataset_name}/confusion_matrix": wandb.plot.confusion_matrix(
                                y_true=true_label,
                                preds=pred_label,
                                class_names=self.labels,
                            ),
                        },
                        step=step,
                        commit=False,
                    )

                    # For scatter plot, WandB's built-in scatter requires a table
                    # Create a wandb Table with the ratings data
                    ratings_table = wandb.Table(
                        columns=["true_mu", "pred_mu"],
                        data=[
                            [true, pred]
                            for true, pred in zip(mu_true, mu_pred, strict=False)
                        ],
                    )

                    logger.experiment.log(
                        {
                            f"{dataset_name}/ratings_scatter": wandb.plot.scatter(
                                ratings_table,
                                "true_mu",
                                "pred_mu",
                                title=f"{dataset_name} Tournament Ratings: True vs Predicted",
                            )
                        },
                        step=step,
                        commit=False,
                    )
                    logger.experiment.log(
                        {
                            f"{dataset_name}/ratings_table": ratings_table,
                        },
                        step=step,
                        commit=False,
                    )

                    conservative_pred = flat_metrics[
                        "tournament.detailed.pred_ratings.conservative_rating"
                    ]
                    conservative_true = flat_metrics[
                        "tournament.detailed.true_ratings.conservative_rating"
                    ]

                    conservative_table = wandb.Table(
                        columns=["true_conservative", "pred_conservative"],
                        data=[
                            [true, pred]
                            for true, pred in zip(
                                conservative_true, conservative_pred, strict=False
                            )
                        ],
                    )

                    logger.experiment.log(
                        {
                            f"{dataset_name}/conservative_ratings_scatter": wandb.plot.scatter(
                                conservative_table,
                                "true_conservative",
                                "pred_conservative",
                                title=f"{dataset_name} Conservative Ratings: True vs Predicted",
                            )
                        },
                        step=step,
                        commit=False,
                    )

                elif logger.__class__.__name__ == "TensorBoardLogger":
                    # Helper function to convert figure to tensor
                    def fig_to_tensor(fig):
                        buf = BytesIO()
                        fig.savefig(buf, format="png", bbox_inches="tight")
                        buf.seek(0)
                        img = PIL.Image.open(buf)
                        img_array = np.array(img)
                        if img_array.shape[-1] == 4:
                            img_array = img_array[:, :, :3]
                        return img_array.transpose(2, 0, 1)

                    for k, v in plots.items():
                        logger.experiment.add_image(
                            f"{dataset_name}/{k}", fig_to_tensor(v), global_step=step
                        )

        # Save detailed results to disk
        if save_path:
            results_path = save_path / f"e{epoch:04d}_s{step:06d}_metrics.pkl"
            with open(results_path, "wb") as f:
                pickle.dump(
                    {
                        "epoch": epoch,
                        "step": step,
                        "metrics": flat_metrics,
                    },
                    f,
                )

            print_rank_0(f"Saved ranking results to {results_path}")

    def _compute_contrastive_metrics(
        self,
        true_label: np.ndarray,
        pred_label: np.ndarray,
        player0_idx: np.ndarray,
        player1_idx: np.ndarray,
    ) -> tuple[dict, dict]:
        """Compute metrics for contrastive (tournament) validation."""
        metrics = {}

        # Classification metrics
        # ... precision, recall, F1
        precision, recall, f1, support = precision_recall_fscore_support(
            true_label,
            pred_label,
            labels=np.arange(len(self.labels)),
            average=None,
            zero_division=0,
        )

        for i, label_name in enumerate(self.labels):
            metrics[f"precision_{label_name}"] = float(precision[i])
            metrics[f"recall_{label_name}"] = float(recall[i])
            metrics[f"f1_{label_name}"] = float(f1[i])
            metrics[f"support_{label_name}"] = int(support[i])

        # ... overall metrics
        metrics["accuracy"] = np.mean(pred_label == true_label)
        metrics["macro_f1"] = np.mean(f1)

        # Tournament ranking metrics
        tournament_results = self._run_tournament(
            player0_idx, player1_idx, true_label, pred_label
        )
        metrics["tournament"] = tournament_results

        return metrics

    def _run_tournament(
        self,
        player0_idx: np.ndarray,
        player1_idx: np.ndarray,
        true_label: np.ndarray,
        pred_label: np.ndarray,
    ) -> dict[str, float]:
        """Compute tournament-based rankings using TrueSkill."""

        # Compute metrics
        metrics = {}

        # Create games array for tournament
        games_pred = np.stack([player0_idx.T, player1_idx, pred_label]).T
        games_true = np.stack([player0_idx.T, player1_idx, true_label]).T

        # Run tournaments
        pred_ratings = process_round_robin_trueskill(games_pred)
        true_ratings = process_round_robin_trueskill(games_true)
        # ... ensure players are sorted
        player_idx = list(pred_ratings.keys())
        assert sorted(pred_ratings.keys()) == player_idx
        assert list(true_ratings.keys()) == player_idx

        # Merge dicts
        player_idx = list(pred_ratings.keys())
        from toolz.curried import compose

        pred_ratings = merge_with(compose(np.array, list), pred_ratings.values())
        true_ratings = merge_with(compose(np.array, list), true_ratings.values())

        metrics["n_players"] = len(player_idx)
        metrics["n_games"] = len(games_pred)

        for estimate in ["mu", "conservative_rating"]:
            metrics[estimate] = {}
            m = metrics[estimate]
            # Compute correlation metrics
            for name, fn in zip(
                ["spearman", "kendall", "pearson"],
                [spearmanr, kendalltau, pearsonr],
                strict=False,
            ):
                # ... ratings
                m[name] = fn(true_ratings[estimate], pred_ratings[estimate])[0]
            # Compute rating MAE
            m["mae"] = np.mean(np.abs(true_ratings[estimate] - pred_ratings[estimate]))

            # Compute ranking metrics
            pred_ranking = np.argsort(pred_ratings[estimate])[::-1]
            true_ranking = np.argsort(true_ratings[estimate])[::-1]
            for k in (1, 6, 12, 24, 48, 96, 384):
                # ... top-k ndcg
                m[f"ndcg@{k}"] = ndcg_score(
                    np.clip(true_ratings[estimate], 0, None).reshape(1, -1),
                    np.clip(pred_ratings[estimate], 0, None).reshape(1, -1),
                    k=k,
                )
                # ... top-k precision
                top_k_pred = pred_ranking[:k]
                top_k_true = true_ranking[:k]
                tp = np.intersect1d(top_k_pred, top_k_true).size
                m[f"precision@{k}"] = tp / len(top_k_pred)
                # ... top-k recall
                m[f"recall@{k}"] = tp / len(top_k_true)

        # Record results
        return metrics | {
            "detailed": {
                "player_idx": player_idx,
                "pred_ratings": pred_ratings,
                "true_ratings": true_ratings,
                "pred_ranking": np.argsort(pred_ratings["mu"])[::-1],
                "true_ranking": np.argsort(true_ratings["mu"])[::-1],
                "pred_ranking_conservative": np.argsort(
                    pred_ratings["conservative_rating"]
                )[::-1],
                "true_ranking_conservative": np.argsort(
                    true_ratings["conservative_rating"]
                )[::-1],
            },
        }
