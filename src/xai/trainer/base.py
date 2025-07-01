"""Generic training harness built atop PyTorch Lightning Fabric.

In addition to standard harness features (gradient accumulation, mixed precision, etc.), includes native support for EMA.

References:
    - Pytorch Lightning Trainer Example (https://github.com/Lightning-AI/pytorch-lightning/blob/master/examples/fabric/build_your_own_trainer/trainer.py)
    - Lightning Hydra Template (https://github.com/ashleve/lightning-hydra-template)
"""

import inspect
import math
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import torch
from lightning.fabric.accelerators import Accelerator
from lightning.fabric.loggers import Logger
from lightning.fabric.strategies import DDPStrategy, Strategy
from lightning.fabric.wrappers import (
    _FabricDataLoader,
)
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.optim.lr_scheduler import LRScheduler

from xai.callbacks import BaseCallback
from xai.common import default
from xai.tool.torch_utils import RankedLogger, compute_grad_norm, print_rank_0

log_rank_0 = RankedLogger(__name__, rank_zero_only=True)

### PATCH WANDB LOGGER TO LOG GLOBAL STEP
# from wandb.integration.lightning.fabric.logger import (
#     WandbLogger,
#     _add_prefix,
#     rank_zero_only,
# )

# def log_metrics(self, metrics, step=None) -> None:
#     assert rank_zero_only.rank == 0, "experiment tried to log from global_rank != 0"

#     metrics = _add_prefix(metrics, self._prefix, self.LOGGER_JOIN_CHAR)
#     if step is not None:
#         self.experiment.log(
#             dict(metrics, **{"trainer/global_step": step}), commit=False, step=step
#         )
#     else:
#         self.experiment.log(metrics)


# WandbLogger.log_metrics = log_metrics
### END PATCH WANDB LOGGER TO LOG GLOBAL STEP


def configure_optimizer(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
):
    """Set up AdamW optimizer for model"""
    # start with all of the candidate parameters
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}

    # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
    # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    num_decay_params = sum(p.numel() for p in decay_params)
    num_nodecay_params = sum(p.numel() for p in nodecay_params)
    log_rank_0.info(
        f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters"
    )
    log_rank_0.info(
        f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters"
    )

    # Create AdamW optimizer and use the fused version if it is available
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and torch.cuda.is_available()
    extra_args = {"fused": True} if use_fused else {}
    optimizer = torch.optim.AdamW(optim_groups, lr=lr, betas=betas, **extra_args)
    log_rank_0.info(f"using fused AdamW: {use_fused}")

    return optimizer


class LinearWarmupCosineDecayLRScheduler(LRScheduler):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        lr_max: float = 5e-4,
        warmup_steps: int = 1000,
        lr_decay_steps: int = 100_000,
        lr_min: float = 1e-8,
    ):
        self.lr_max = lr_max
        self.warmup_steps = warmup_steps
        self.lr_decay_steps = lr_decay_steps
        self.lr_min = lr_min
        self.optimizer = optimizer
        super().__init__(optimizer)

    @staticmethod
    def _get_lr(
        step: int, lr_max: float, warmup_steps: int, lr_decay_steps: int, lr_min: float
    ):
        """Cosine learning rate scheduler with linear warmup"""
        # 1) linear warmup for warmup_iters steps
        if step < warmup_steps:
            return lr_max * (step + 1) / (warmup_steps + 1)
        # 2) if it > lr_decay_iters, return min learning rate
        if step > lr_decay_steps:
            return lr_min
        # 3) in between, use cosine decay down to min learning rate
        decay_ratio = (step - warmup_steps) / (lr_decay_steps - warmup_steps)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff ranges 0..1
        return lr_min + coeff * (lr_max - lr_min)

    def get_lr(self):
        lr = self._get_lr(
            step=self._step_count,
            lr_max=self.lr_max,
            warmup_steps=self.warmup_steps,
            lr_decay_steps=self.lr_decay_steps,
            lr_min=self.lr_min,
        )
        # Return a list with one learning rate for each parameter group
        return [lr for _ in self.optimizer.param_groups]


class ConstantLRScheduler(torch.optim.lr_scheduler.LambdaLR):
    """A constant learning rate scheduler that does not change the learning rate."""

    def __init__(self, optimizer):
        super().__init__(optimizer, lambda x: 1.0)
        self.optimizer = optimizer


@dataclass
class CheckpointConfig:
    path: Path
    reset_optimizer: bool = False


@dataclass
class StepOutput:
    loss: torch.Tensor
    outputs: dict[str, Any]
    loss_dict: dict[str, torch.Tensor]


class FabricTrainer(ABC):
    def __init__(
        self,
        *,
        accelerator: str | Accelerator = "auto",
        strategy: str | Strategy = "auto",
        devices_per_node: list[int] | int | str = "auto",
        num_nodes: int = 1,
        precision: str | int = "32-true",
        callbacks: BaseCallback | list[BaseCallback] | None = None,
        loggers: Logger | list[Logger] | None = None,
        max_epochs: int | None = 1000,
        max_steps: int | None = None,
        grad_accum_steps: int = 1,
        validate_every_n_epochs: int = 1,
        n_examples_per_epoch: int = 24_000,
        output_dir: Path | str | None = None,
        checkpoint_every_n_epochs: int = 1,
        clip_grad_max_norm: float | None = None,
        limit_train_batches: int | float = float("inf"),
        limit_val_batches: int | float = float("inf"),
        prevalidate: bool = False,
        nccl_timeout: int = 3200,
        find_unused_parameters: bool = False,
        max_step_nan_grad_tolerance: int = 1,
    ) -> None:
        """Base Trainer class built around Lightning Fabric.

        Args:
            accelerator: The hardware to run on. See (1) for details. Possible choices are:
                ``"cpu"``, ``"cuda"``, ``"mps"``, ``"gpu"``, ``"tpu"``, ``"auto"``.
            strategy: Strategy for how to run across multiple devices. See (1) for details. Possible choices are:
                ``"dp"``, ``"ddp"``, ``"ddp_spawn"``, ``"deepspeed"``, ``"fsdp"``.
            devices_per_node: Number of devices to train on per machine (``int``), which GPUs to train on (``list`` or ``str``), or ``"auto"``.
                See (1) for details.
                EXAMPLE: If you run on 2 nodes with 8 GPUs each, you would set ``devices_per_node=8``, not ``16``.
            num_nodes: Number of machines (nodes) for distributed training (default: 1). See (1) for details.
            precision: Double precision (``"64"``), full precision (``"32"``), half precision AMP (``"16-mixed"``),
                or bfloat16 precision AMP (``"bf16-mixed"``). See (2) for details.
            callbacks: A single callback or a list of callbacks, each inheriting the BaseCallback Abstract Base Class.
            loggers:  A single logger or a list of loggers. See (3) for details.
            max_epochs: Maximum number of epochs to train for (default: 1000).
            grad_accum_steps: Number of batches to process before calling optimizer.step() (default: 1). See (4) for details on gradient accumulation in Fabric.
            validate_every_n_epochs: Number of epochs between validation runs (default: 1).
            n_examples_per_epoch: Number of examples to sample per epoch, across all GPUs. E.g., number of distinct examples that will
                be "seen" by the model in a single epoch. If smaller than the the number implied by the dataloader, we will
                alert a warning and use the smaller number.
            output_dir: Directory to save checkpoints, metrics, intermediate validation strructures, etc. (default: None).
            checkpoint_every_n_epochs: Number of epochs between saving checkpoints (default: 1).
            clip_grad_max_norm: Maximum gradient norm to clip to (default: None). If None, no gradient clipping is performed.
            limit_train_batches: Limit on the number of training batches per epoch (default: float("inf")).
                Helpful for debugging; should NOT be used when training production models.
            limit_val_batches: Limit on the number of validation batches per epoch (default: float("inf")).
                Helpful for debugging; should NOT be used when training production models.
            prevalidate: Whether to run validation before training starts (default: False).
            nccl_timeout: Timeout for NCCL operations (default: 3200). Only used with DDP strategy.
            find_unused_parameters: Whether to let DDP find and skip gradient synchronization for unused parameters in the model (default: False). NOTE: Setting to True will incur a performance penalty,
                but allow for training for bespoke use cases where parts of the model are frozen.

        References:
            (1) Fabric Arguments (https://lightning.ai/docs/fabric/stable/api/fabric_args.html)
            (2) Fabric Precision Documentation (https://lightning.ai/docs/fabric/stable/fundamentals/precision.html)
            (3) Fabric Loggers (https://lightning.ai/docs/fabric/2.4.0/api/loggers.html)
            (4) Efficient Gradient Accumulation (https://lightning.ai/docs/fabric/2.4.0/advanced/gradient_accumulation.html)
        """
        # DDP strategy requires a manual timeout higher than the default
        if strategy == "ddp":
            strategy = DDPStrategy(
                timeout=timedelta(seconds=nccl_timeout),
                find_unused_parameters=find_unused_parameters,
            )

        # Ensure callbacks and loggers are lists or None (avoids issues e.g. where they are given as ListConfigs from hydra)
        callbacks = list(callbacks) if callbacks else None
        loggers = list(loggers) if loggers else None

        # See (1) for initialization arguments for Fabric()
        self.fabric = L.Fabric(
            accelerator=accelerator,
            strategy=strategy,
            devices=devices_per_node,
            num_nodes=num_nodes,
            precision=precision,
            callbacks=list(callbacks),
            loggers=loggers,
        )

        # Training
        self.clip_grad_max_norm = clip_grad_max_norm
        self.grad_accum_steps = grad_accum_steps
        self.max_step_nan_grad_tolerance = default(max_step_nan_grad_tolerance, 0)

        # Stopping
        self.max_epochs = max_epochs
        self.max_steps = max_steps
        self.should_stop = False
        self.n_examples_per_epoch = n_examples_per_epoch
        self.limit_train_batches = limit_train_batches
        self.limit_val_batches = limit_val_batches

        # Validation
        self.validate_every_n_epochs = validate_every_n_epochs
        self.prevalidate = prevalidate

        # Checkpoints
        self.output_dir = Path(output_dir) if output_dir else None
        self.checkpoint_every_n_epochs = checkpoint_every_n_epochs

    def initialize_or_update_trainer_state(
        self,
        updates: dict,
    ):
        """Initialize or update the state dictionary for the trainer.

        State keys:
            model: The model to train.
            optimizer: The optimizer to use with the model. May be None for validation/inference.
            scheduler: Learning rate scheduler configuration (e.g., a LRScheduler with intervals/frequency). May be None for validation/inference or if no scheduler is used.
            global_step: Global optimizer step; used by W&B logger, learning rate schedulers, etc. Default is 0.
            current_epoch: Global epoch counter; used for validation, learning rate schedulers, checkpointing, etc. Default is 0.
            cfg: The training configuration dictionary. Used for reinitializing the trainer with the same configuration
                (for training or for inference). Default is an empty dictionary.
        """
        # Default values for the state
        default_state = {
            "model": None,  # dtype: _FabricModule | None
            "optimizer": None,  # dtype: _FabricOptimizer | None
            "scheduler": None,  # dtype: _FabricLRScheduler | None
            "global_step": 0,  # dtype: int
            "current_epoch": 0,  # dtype: int
            "cfg": {},  # dtype: DictConfig | dict,
            "samples_seen": Counter(),  # dtype: Counter
        }

        # Initialize self.state with default values if it doesn't exist
        if not hasattr(self, "state"):
            self.state = default_state.copy()
        else:
            # Ensure existing state has all default keys
            for key, value in default_state.items():
                self.state.setdefault(key, value)

        # Merge the updates into the existing state
        self.state.update(updates)

    def setup(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        cfg: DictConfig | dict = {},
    ) -> None:
        """Setup the model, optimizer(s), and scheduler(s) with Fabric.

        Note that we must call this method after constructing (instantiating) the model, optimizer(s), and scheduler(s).
        For details on multi-model and multi-optimizer setups, see: https://lightning.ai/docs/fabric/2.2.3/advanced/multiple_setup.html
        """
        # ... setup the model and optimizer
        if optimizer:
            model, optimizer = self.fabric.setup(model, optimizer)
        else:
            model = self.fabric.setup(model)

        # ... update the state dictionary (we avoid updating the state dictionary in-place, which is an anti-pattern)
        self.initialize_or_update_trainer_state(
            {
                "model": model,
                "optimizer": optimizer,
                "scheduler": scheduler,
                "cfg": cfg,
            }
        )

    def fit(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loaders: dict[str, torch.utils.data.DataLoader] | None = None,
    ) -> None:
        """Main entry point for training a model.

        Args:
            train_loader: Dataloader for training. Must have an iterable returning batches.
            val_loaders: Dictionary of dataloaders for validation. The keys are the names of the loaders, and the values are the loaders themselves.
            ckpt_config: Configuration for loading a checkpoint. May contain:
                - ckpt_path: Path to either:
                    (a) A previous checkpoint directory from which to resume training from. In this case, we will automatically load
                        the latest checkpoint using `self.get_latest_checkpoint()`.
                    (b) A specific checkpoint file to load. In this case, we will load the checkpoint from the specified file.
                    If None, no checkpoint is loaded, and the model will be trained from scratch.
                - reset_optimizer: Whether to reset the optimizer state when loading a checkpoint. If True, the optimizer will not be loaded from the checkpoint.
        """
        if not hasattr(self, "state"):
            raise ValueError(
                "State dictionary not found! You must call `setup()` before running fit()."
            )
        if "model" not in self.state:
            raise ValueError(
                "Model not found in state dictionary! You must call `setup()` before running fit()."
            )
        if "optimizer" not in self.state:
            raise ValueError(
                "Optimizer not found in state dictionary! You must call `setup()` before running fit()."
            )
        if "scheduler" not in self.state:
            raise ValueError(
                "Scheduler not found in state dictionary! You must call `setup()` before running fit()."
            )

        # (If we don't have enough examples to sample, we will log a warning and use the smaller number)
        print_rank_0("... setting up dataloaders")
        if len(train_loader) * self.fabric.world_size < self.n_examples_per_epoch:
            log_rank_0.warning(
                f"Number of examples per epoch ({self.n_examples_per_epoch}) exceeds the number of examples in the loader: "
                f"({len(train_loader) * self.fabric.world_size}). Using the latter."
            )
            self.n_examples_per_epoch = len(train_loader) * self.fabric.world_size
        self.n_batches_per_epoch = math.ceil(
            self.n_examples_per_epoch / self.fabric.world_size
        )

        # ... log hyperparameters
        cfg_to_log = self.state["cfg"]
        if isinstance(cfg_to_log, DictConfig):
            cfg_to_log = OmegaConf.to_container(cfg_to_log, resolve=True)
        for logger in self.fabric.loggers:
            if logger.__class__.__name__ in ["WandbLogger", "TensorBoardLogger"]:
                logger.log_hyperparams(cfg_to_log)

        # ... setup training and validation dataloaders with Fabric
        train_loader = self.fabric.setup_dataloaders(
            # Our sampler is already distributed, so we don't need to wrap with a DistributedSampler
            train_loader,
            use_distributed_sampler=False,
        )

        if val_loaders is not None:
            for key, loader in val_loaders.items():
                val_loaders[key] = self.fabric.setup_dataloaders(
                    loader, use_distributed_sampler=False
                )

        self.fabric.call("on_fit_start", trainer=self, model=self.state["model"])

        # Prevalidate
        if self.prevalidate and val_loaders:
            print_rank_0("... prevalidating")
            # Temporarily decrement the current epoch, since we haven't done any training this epoch
            self.state["current_epoch"] -= 1  # (Will be -1 if training from scratch)
            log_rank_0.info(
                f"Prevalidating with epoch {self.state['current_epoch']} before training; to avoid this behavior, set `prevalidate=False` in the Trainer config."
            )
            self.validation_loop(
                val_loaders=val_loaders,
                limit_batches=self.limit_val_batches,
            )
            self.state["current_epoch"] += 1  # (Restore the current epoch)

        print_rank_0("... starting training")
        while not self.should_stop:
            # ... train for one epoch
            log_rank_0.info(
                f"\n+ Starting epoch {self.state['current_epoch']}/{self.max_epochs - 1}\n"
                f"+ Total examples per epoch (across all GPU): {self.n_examples_per_epoch}\n"
                f"+ Examples per GPU (batches per epoch): {self.n_batches_per_epoch}\n"
                f"+ Gradient accumulation steps: {self.grad_accum_steps}\n"
                f"+ Expected optimizer steps per epoch: {self.n_batches_per_epoch // self.grad_accum_steps}\n"
            )

            self.train_loop(
                train_loader=train_loader,
                limit_batches=self.limit_train_batches,
            )

            log_rank_0.info(f"Finished epoch {self.state['current_epoch']}!")

            # ... validate, if we're at the validation interval
            if self.should_validate and val_loaders:
                log_rank_0.info(
                    f"Starting validation for epoch {self.state['current_epoch']}!"
                )
                self.validation_loop(
                    val_loaders=val_loaders,
                    limit_batches=self.limit_val_batches,
                )

            # ... save checkpoint, if we've reached the checkpoint interval
            if self.state["current_epoch"] % self.checkpoint_every_n_epochs == 0:
                self.save_checkpoint()

            # ... increment the epoch
            self.state["current_epoch"] += 1

            # Stopping conditions
            if self.state["current_epoch"] >= default(self.max_epochs, float("inf")):
                log_rank_0.info(
                    f"Stopping condition: max_epochs={self.state['current_epoch']} >= {self.max_epochs}"
                )
                self.should_stop = True
            if self.state["global_step"] >= default(self.max_steps, float("inf")):
                log_rank_0.info(
                    f"Stopping condition: max_steps={self.state['global_step']} >= {self.max_steps}"
                )
                self.should_stop = True

        # Reset for next `fit()` call
        self.should_stop = False

        self.fabric.call("on_fit_end", trainer=self)

    def train_loop(
        self,
        *,
        train_loader: _FabricDataLoader,
        limit_batches: int | float = float("inf"),
    ):
        """Train model for a single epoch.

        Args:
            train_loader: Dataloader for training.
            limit_batches: Limit on the batches during this training epoch. If greater than the number of batches in the
                `train_loader`, this argument has no effect. Helpful for debugging; should NOT be used when training production models.
        """
        # -- alias table -----------------------------
        model = self.state["model"]
        optimizer = self.state["optimizer"]
        scheduler = self.state.get("scheduler", None)
        fabric = self.fabric
        call = fabric.call
        # --------------------------------------------

        assert model.training

        call("on_train_epoch_start", trainer=self)
        n_batches = len(train_loader)
        train_iter = iter(train_loader)
        call("on_after_train_loader_iter", trainer=self)

        n_steps_nan_grad_tolerance = self.max_step_nan_grad_tolerance
        for batch_idx in range(n_batches):
            # (End epoch if stopping training completely or maximum desired batches for this epoch reached)
            if self.should_stop or batch_idx >= limit_batches:
                break

            call("on_train_batch_start", batch_idx=batch_idx, trainer=self)

            batch = next(train_iter)

            call(
                "on_after_train_loader_next",
                batch=batch,
                batch_idx=batch_idx,
                trainer=self,
            )

            # Train step
            should_optimizer_step = (batch_idx + 1) % self.grad_accum_steps == 0
            with self.fabric.no_backward_sync(model, enabled=not should_optimizer_step):
                train_step_output = self.training_step(
                    batch=batch,
                    batch_idx=batch_idx,
                )
                loss = train_step_output["loss"] / self.grad_accum_steps
                self.fabric.backward(loss)

            # ... update the samples seen counter
            self.state["samples_seen"] += Counter(
                np.asarray(batch["meta"].get("var", [])).flatten()
            )

            fabric.call(
                "on_after_train_step",
                outputs=train_step_output,
                batch=batch,
                batch_idx=batch_idx,
                trainer=self,
            )

            grad_norm = None
            if should_optimizer_step:
                fabric.call(
                    "on_before_optimizer_step",
                    optimizer=optimizer,
                    trainer=self,
                )

                # ... get grad norm and clip gradients, if applicable
                if self.clip_grad_max_norm is not None:
                    grad_norm = fabric.clip_gradients(
                        module=model,
                        optimizer=optimizer,
                        max_norm=self.clip_grad_max_norm,
                        error_if_nonfinite=(self.max_step_nan_grad_tolerance == 0),
                    ).item()
                else:
                    # ... get grad norm
                    grad_norm = compute_grad_norm(model).item()

                # ... step the optimizer
                # NOTE: This automatically calls `on_after_optimizer_step`, so we do not manually call it here
                if torch.isfinite(torch.tensor(grad_norm)):
                    optimizer.step()
                    # ... reset the nan grad tolerance counter
                    n_steps_nan_grad_tolerance = self.max_step_nan_grad_tolerance
                elif n_steps_nan_grad_tolerance > 0:
                    log_rank_0.warning(
                        f"Non-finite grad norm detected ({grad_norm=}); skipping optimizer step. ({n_steps_nan_grad_tolerance=})"
                    )
                    # ... decrement the nan grad tolerance counter
                    n_steps_nan_grad_tolerance -= 1
                    # FIXME: Manually call the `on_after_optimizer_step` hook, since we're not calling `optimizer.step()`,
                    #  which would otherwise call it.
                    call("on_after_optimizer_step", trainer=self, optimizer=optimizer)
                else:
                    raise RuntimeError(
                        f"Non-finite grad norm detected ({grad_norm=}) for {n_steps_nan_grad_tolerance + 1} consecutive steps. Aborting training."
                    )

                # ... zero gradients
                optimizer.zero_grad()

                # ... update EMA parameters, if applicable
                if hasattr(model, "update"):
                    model.update()

                # ... step the LR scheduler
                if scheduler:
                    scheduler.step()
            fabric.call(
                "on_train_batch_end",
                outputs=train_step_output,
                loss=loss,
                grad_norm=grad_norm,
                batch=batch,
                batch_idx=batch_idx,
                trainer=self,
            )
            # ... increment the global step, if optimizer stepped
            # NOTE: Each node maintains its own global step
            self.state["global_step"] += int(should_optimizer_step)

        fabric.call("on_train_epoch_end", trainer=self)

    def validation_loop(
        self,
        *,
        val_loaders: dict[str, _FabricDataLoader],
        limit_batches: int | float = float("inf"),
    ):
        """Run validation loop for a single validation epoch.

        Args:
            val_loader: Dictionary of Dataloaders (more precisely, _FabricDataLoader) for validation.
            limit_batches: Limit on the batches during this validation epoch. If greater than the number of batches in the
                `val_loader`, this argument has no effect. Helpful for debugging; should NOT be used for production.
        """
        # ... set model to evaluation mode
        self.state["model"].eval()
        self.fabric.call("on_validation_loop_start", trainer=self)

        with torch.no_grad():
            # ... assert we're in evaluation mode
            assert not self.state["model"].training

            # ... iterate over all validation loaders
            for val_loader_name, val_loader in val_loaders.items():
                self.fabric.call(
                    "on_validation_epoch_start",
                    trainer=self,
                    dataset_name=val_loader_name,
                )

                log_rank_0.info(
                    f"Running validation on dataset: {val_loader_name}, with {len(val_loader)} batches, with world_size={self.fabric.world_size}."
                )

                for batch_idx, batch in enumerate(val_loader):
                    # ... end validation epoch if stopping training completely or maximum desired batches for this epoch reached
                    if self.should_stop or batch_idx >= limit_batches:
                        break

                    self.fabric.call(
                        "on_validation_batch_start",
                        batch=batch,
                        batch_idx=batch_idx,
                        num_batches=len(val_loader),
                        trainer=self,
                        dataset_name=val_loader_name,
                    )

                    validation_result = self.validation_step(
                        batch=batch,
                        batch_idx=batch_idx,
                    )

                    self.fabric.call(
                        "on_validation_batch_end",
                        outputs=validation_result,
                        batch=batch,
                        batch_idx=batch_idx,
                        num_batches=len(val_loader),
                        trainer=self,
                        dataset_name=val_loader_name,
                    )

                self.fabric.call(
                    "on_validation_epoch_end",
                    trainer=self,
                    dataset_name=val_loader_name,
                )

        # ... reset the model to training mode
        self.state["model"].train()
        self.fabric.call("on_validation_loop_end", trainer=self)

    def validate(
        self,
        val_loaders: dict,
        ckpt_path: Path | str,
    ) -> None:
        """Validate a model using the given dataloaders and checkpoint.

        Args:
            model: The PyTorch model to validate.
            val_loaders: A dictionary of dataloaders for validation, where keys are names and values are dataloaders.
            ckpt_path: Path to a specific checkpoint file to load. If None, the model will be validated as is.
        """
        assert hasattr(self, "state") and "model" in self.state, (
            "Model not found in state dictionary! You must call `instantiate_model()` before running validate()."
        )

        self.setup()

        self.load_checkpoint(ckpt_path)

        # Setup validation dataloaders with Fabric
        for key, loader in val_loaders.items():
            val_loaders[key] = self.fabric.setup_dataloaders(
                loader, use_distributed_sampler=False
            )

        # Run the validation loop
        self.validation_loop(
            val_loaders=val_loaders, limit_batches=self.limit_val_batches
        )

    def save_checkpoint(self) -> None:
        """Saves a checkpoint with current state to `self.output_dir/ckpt`.

        If no output directory is specified, then no checkpoint is saved.
        """
        # No checkpoint directory; skip saving
        if not self.output_dir:
            if not hasattr(self, "_warned_no_output_dir"):
                log_rank_0.warning(
                    "No output directory specified; skipping model checkpointing of state dictionary."
                )
                self._warned_no_output_dir = True
            return

        # (Provide a hook to modify the state before saving)
        self.fabric.call("on_save_checkpoint", state=self.state, trainer=self)

        # ... construct the checkpoint file path using Path
        checkpoint_file = (
            self.output_dir / "ckpt" / f"epoch-{self.state['current_epoch']:04d}.ckpt"
        )

        # NOTE: Fabric's `save()` will call the `state_dict()` method on the model, optimizer, and scheduler
        self.fabric.save(checkpoint_file, self.state)
        log_rank_0.info(f"Saved checkpoint to: {checkpoint_file}")

    @property
    def should_validate(self) -> bool:
        """Whether to currently run validation."""
        return self.state["current_epoch"] % self.validate_every_n_epochs == 0

    # --- METHODS TO IMPLEMENT ---

    @abstractmethod
    def training_step(
        self,
        batch: Any,
        batch_idx: int,
    ) -> dict[str, Any]:
        """Training step, running forward and backward passes.

        Args:
            batch: The current batch; can be of any form.
            batch_idx: The index of the current batch.
            is_accumulating: Whether we are accumulating gradients (i.e., not yet calling optimizer.step()).
                If this is the case, we should skip the synchronization during the backward pass.

        Returns:
            Tensor | Mapping[str, Any]: The loss tensor or a dictionary containing the loss tensor.
        """
        pass

    @abstractmethod
    def validation_step(
        self,
        batch: Any,
        batch_idx: int,
        val_loader_name: str | None = None,
    ) -> dict:
        """Validation step, running forward pass.

        Args:
            batch: The current batch; can be of any form.
            batch_idx: The index of the current batch (within that validation loader).
            val_loader_name: The name of the validation loader, if applicable.

        Returns:
            dict: A dictionary containing the output of the designated validation metrics.
        """
        pass
