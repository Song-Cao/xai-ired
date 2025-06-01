# %% Imports
import inspect
import math
import os
from collections import defaultdict

import lovely_tensors as lt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from loguru import logger
from omegaconf import open_dict
from tqdm.auto import tqdm

# Lightning Fabric imports
from lightning.fabric import Fabric
from lightning.fabric.loggers import TensorBoardLogger
from lightning.fabric.strategies import DDPStrategy
from wandb.integration.lightning.fabric import WandbLogger

from xai.constants import DATA_PATH, SRIRED_WT_SEQ
from xai.dataloading.base import PairDatasetWrapper, PairSampler, PandasDataset
from xai.model.explore import LinearBaseline, SimpleTransformer, SimpleTransformerConfig
from xai.tool import clean, mutation
from xai.tool import nested_dict as nd
from xai.tool.h5 import H5EmbeddingStore
from xai.tool.hydra_utils import build_hydra_config, git_commit_resolver
from xai.tool.torch_utils import Timers, get_device
from omegaconf import OmegaConf, open_dict
import hydra
import wandb

lt.monkey_patch()
clean.clean()

# %% Jupyter setup
%load_ext autoreload
%autoreload 2

# %% Settings
compile = False
debug = True
cfg = build_hydra_config(
    overrides=[
        "experiment=02_transformer",
        "task=extrapolate_from_doubles",
        "model=transformer",
        f"+debug={debug}",
        f"+compile={compile}",
    ]
)

# ... to edit the config
with open_dict(cfg):
    if debug:
        cfg.loader.train.num_workers = 0
        cfg.loader.train.prefetch_factor = None
        cfg.loader.train.persistent_workers = False

logger.info(f"... using config: \n{'-'*60}\n{OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True)}\n{'-'*60}")

if debug:
    logger.warning("Running in debug mode.")

# %% Lightning Fabric Setup
def setup_fabric(cfg, debug=False, callbacks=None):
    """Setup Lightning Fabric with loggers and best practices"""
    
    # Configure loggers
    loggers = []
    
    # WandB Logger
    if not debug:  # Skip wandb in debug mode
        wandb_logger = WandbLogger(
            log_model=True,
            save_dir="./logs",
            **cfg.logger.wandb
        )
        loggers.append(wandb_logger)
    
    # TensorBoard Logger
    tb_logger = TensorBoardLogger(
        root_dir="./logs",
        name="transformer_experiment"
    )
    loggers.append(tb_logger)
    
    # Setup strategy for multi-GPU if available
    strategy = "auto"
    if torch.cuda.device_count() > 1 and not debug:
        strategy = DDPStrategy(find_unused_parameters=False)
    
    # Initialize Fabric
    fabric = Fabric(
        accelerator="auto",
        devices="auto" if not debug else 1,
        strategy=strategy,
        precision="16-mixed" if not debug else "32-true",
        loggers=loggers,
        callbacks=callbacks or [],  # Include callbacks
    )
    
    return fabric

# %% Enhanced optimizer configuration with Fabric
def configure_optimizers_fabric(
    model: nn.Module,
    weight_decay: float,
    learning_rate: float,
    betas: tuple[float, float],
):
    """Set up AdamW optimizer for model with Fabric"""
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
    print(
        f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters"
    )
    print(
        f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters"
    )

    # Create AdamW optimizer and use the fused version if it is available
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and torch.cuda.is_available()
    extra_args = dict(fused=True) if use_fused else dict()
    optimizer = torch.optim.AdamW(
        optim_groups, lr=learning_rate, betas=betas, **extra_args
    )
    print(f"using fused AdamW: {use_fused}")

    return optimizer

def get_lr(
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

# %% Keep existing utility functions (EmbedderWithCache, pair_collate, etc.)
# ... (include all your existing utility functions here)
# TODO: Remove this patch once we store sequence in embedding instead of variant headers

def seq_to_variant(seq: str) -> mutation.Variant:
    return mutation.Variant.from_mutated_seq(seq, wildtype=SRIRED_WT_SEQ)


class EmbedderWithCache(nn.Module):
    def __init__(
        self,
        model: nn.Module = None,
        cache: H5EmbeddingStore = None,
        device: torch.device = get_device(),
    ):
        super().__init__()
        self.cache = cache
        self.device = device
        if model is not None:
            self.model = model.to(device)
        else:
            self.model = None

    def _from_cache(
        self, seqs: list[str]
    ) -> tuple[list[int], list[int], list[torch.Tensor]]:
        cache_hits, cache_misses, cache_values = [], [], []
        for i, seq in enumerate(seqs):
            variant = seq_to_variant(seq)  # TODO: Remove this patch
            if variant in self.cache:
                cache_hits.append(i)
                cache_values.append(
                    torch.as_tensor(
                        self.cache[variant], dtype=torch.float32, device=self.device
                    )
                )
            else:
                cache_misses.append(i)
        return cache_hits, cache_misses, cache_values

    def embed(self, seqs: list[str]) -> torch.Tensor:
        # ... first check cache
        cache_hits, cache_misses, cache_values = self._from_cache(seqs)

        # ... embed cache misses
        computed_values = (
            self.model.embed([seqs[i] for i in cache_misses]) if cache_misses else []
        )

        # ... stack cache hits and computed values
        embeddings = torch.stack(cache_values + computed_values)

        # ... re-order embeddings to original order
        current_order = torch.tensor(
            cache_hits + cache_misses, dtype=torch.long, device=self.device
        )
        original_order = torch.argsort(current_order)
        embeddings = embeddings[original_order]

        return embeddings


def pair_collate(
    batch: list[tuple[pd.Series, pd.Series]],
    embedder: EmbedderWithCache,
    pin_memory: bool = True,
) -> dict[str, dict]:
    """
    Collate function optimized for multiprocessing DataLoader.
    Creates tensors on CPU with pinned memory for async GPU transfer.
    """
    data: dict[str, list] = defaultdict(list)
    meta: dict[str, list] = defaultdict(list)

    # Process batch data
    for pair in batch:
        meta["var"].append((pair[0].aa_variant, pair[1].aa_variant))
        meta["seq"].extend([pair[0].aa_seq, pair[1].aa_seq])
        meta["idx"].append((pair[0].name, pair[1].name))
        meta["fitness"].extend([pair[1].fitness_combined, pair[0].fitness_combined])
        meta["std"].extend([pair[0].std_combined, pair[1].std_combined])
        data["fitness"].append(float(pair[1].fitness_combined - pair[0].fitness_combined))
        data["std"].append(
            float(np.sqrt(pair[0].std_combined ** 2 + pair[1].std_combined ** 2))
        )

    # Get embeddings
    embeddings = embedder.embed(meta["seq"])
    N, L, C = embeddings.shape
    embeddings = embeddings.view(N // 2, 2, L, C).diff(dim=1).squeeze(1)

    # Tensors
    if embedder.device.type == "cpu":
        data_tensors = {
            "embedding": embeddings.pin_memory() if pin_memory else embeddings,
            "fitness": torch.tensor(data["fitness"], dtype=torch.float32, pin_memory=pin_memory),
            "std": torch.tensor(data["std"], dtype=torch.float32, pin_memory=pin_memory),
        }
    else:
        data_tensors = {
            "embedding": embeddings,
            "fitness": torch.tensor(data["fitness"], dtype=torch.float32, device=embedder.device),
            "std": torch.tensor(data["std"], dtype=torch.float32, device=embedder.device),
        }

    # Metadata
    meta_arrays = {
        "idx": np.asarray(meta["idx"]),
        "fitness": np.asarray(meta["fitness"]),
        "std": np.asarray(meta["std"]),
        "var": np.asarray(meta["var"]),
    }

    return {"data": data_tensors, "meta": meta_arrays}

# %% Helper functions for module filtering
def create_module_filters():
    """Create common module filter functions for the GradientTrackingCallback."""
    
    def transformer_layers_only(name: str, module: nn.Module) -> bool:
        """Track only transformer/attention layers."""
        return any(keyword in name.lower() for keyword in ['transformer', 'attention', 'attn']) and \
               isinstance(module, (nn.Linear, nn.MultiheadAttention))
    
    def linear_layers_only(name: str, module: nn.Module) -> bool:
        """Track only linear layers."""
        return isinstance(module, nn.Linear)
    
    def backbone_parameters_only(name: str, param: torch.Tensor) -> bool:
        """Track only backbone parameters (exclude heads, classifiers, etc.)."""
        exclude_keywords = ['head', 'classifier', 'fc', 'final']
        return not any(keyword in name.lower() for keyword in exclude_keywords)
    
    def large_parameters_only(name: str, param: torch.Tensor, min_numel: int = 1000) -> bool:
        """Track only parameters with more than min_numel elements."""
        return param.numel() >= min_numel
    
    def embedding_and_output_layers(name: str, module: nn.Module) -> bool:
        """Track embedding and output layers."""
        return any(keyword in name.lower() for keyword in ['embed', 'output', 'head']) and \
               isinstance(module, (nn.Linear, nn.Embedding))
    
    return {
        'transformer_layers_only': transformer_layers_only,
        'linear_layers_only': linear_layers_only,
        'backbone_parameters_only': backbone_parameters_only,
        'large_parameters_only': large_parameters_only,
        'embedding_and_output_layers': embedding_and_output_layers,
    }

# %% Gradient and activation tracking utilities
from dataclasses import dataclass, field
from collections import defaultdict
from toolz import keymap

@dataclass
class TrackerCache:
    """Cache for tracking gradients, weights, and activations."""
    cache: dict[str, float | list[float]] = field(default_factory=lambda: {})

    def __repr__(self):
        n_grads = len(filter(lambda x: x.startswith("grads/"), self.cache.keys()))
        n_weights = len(filter(lambda x: x.startswith("weights/"), self.cache.keys()))
        n_activations = len(filter(lambda x: x.startswith("activations/"), self.cache.keys()))
        return f"{self.__class__.__name__}(n_grads={n_grads}, n_weights={n_weights}, n_activations={n_activations})"

    def _add(self, key: str, value: float | list[float]):
        if key not in self.cache:
            self.cache[key] = []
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
        """Update the cache with another cache."""
        from toolz import merge_with
        merge_with(lambda x, y: x.extend(y) or x, self.cache, other.cache)

t = TrackerCache()



class GradientTrackingCallback:
    """Fabric callback to track gradients, activations, and weights during training.
    
    This callback logs gradient, weight, and activation statistics at specified intervals.
    Call fabric.call() at appropriate points in your training loop to trigger logging.
    
    Args:
        log_freq (int): Frequency of logging (every N steps). Defaults to 100.
        log_gradient_stats (bool): Whether to log gradient statistics. Defaults to True.
        log_weight_stats (bool): Whether to log weight statistics. Defaults to True.
        log_activation_stats (bool): Whether to log activation statistics. Defaults to True.
        keep_cache (bool): Whether to keep a local cache of all logged stats. Defaults to False.
        gradient_modules (callable): Function (name, param) -> bool to filter gradient tracking. None means all.
        weight_modules (callable): Function (name, param) -> bool to filter weight tracking. None means all.
        activation_modules (callable): Function (name, module) -> bool to filter activation tracking. 
                                     None means default types (Linear, Conv1d, Conv2d, MultiheadAttention).
        
    Example:
        # Track only transformer layers for activations
        def transformer_modules(name, module):
            return 'transformer' in name and isinstance(module, nn.Linear)
            
        callback = GradientTrackingCallback(
            log_freq=50,
            log_activation_stats=True,
            activation_modules=transformer_modules,
            keep_cache=True
        )
        fabric = Fabric(callbacks=[callback])
        
        # In your training loop:
        fabric.call("on_before_optimizer_step", model=model, step=global_step)
        fabric.call("on_train_step_end", model=model, step=global_step)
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
        self.log_freq = log_freq
        self.log_grads = log_grads
        self.log_weights = log_weights
        self.log_activations = log_activations
        self.keep_cache = keep_cache
        self.filter_grads = filter_grads
        self.filter_weights = filter_weights
        self.filter_activations = filter_activations
        
        self._fabric = None
        self._hooks = []  # Store activation hooks for cleanup
        self._activation_cache = {}  # Temporary cache for current step activations
        self._cache = TrackerCache()
        
    def setup(self, fabric, model):
        """Called during fabric setup to initialize the callback."""
        self._fabric = fabric
        if self.log_activations:
            self._register_activation_hooks(model)
    
    def on_before_optimizer_step(self, model, step: int):
        """Log gradients before optimizer step."""
        if step % self.log_freq == 0:
            stats_to_log = {}
            
            # Collect both gradient and weight stats in a single parameter iteration
            if self.log_grads or self.log_weights:
                param_stats = self._collect_parameter_stats(model, step)
                stats_to_log.update(param_stats)
            
            # Process accumulated activation stats
            if self.log_activations and self._activation_cache:
                activation_stats = self._process_activation_cache(step)
                stats_to_log.update(activation_stats)
                self._clear_activation_cache()
            
            # Log all collected stats at once
            if stats_to_log and self._fabric is not None:
                self._fabric.log_dict(stats_to_log, step=step)
                
                # Store in historical cache if enabled
                if self.keep_cache:
                    self._update_cache(stats_to_log, step)
    
    def on_train_step_end(self, model, step: int):
        """Called at the end of a training step (after optimizer step)."""
        # This can be used for post-step logging if needed
        pass
    
    def _collect_parameter_stats(self, model, step: int) -> dict:
        """Collect gradient and weight statistics in a single parameter iteration."""
        stats = {}
        
        for name, param in model.named_parameters():

            # Gradient stats
            if (self.log_grads and 
                param.grad is not None and 
                self._should_track_grad(name, param)):
                
                grad = param.grad
                self._cache["grad/" + name + "/mean"].append(grad.mean().item())
                self._cache["grad/" + name + "/std"].append(grad.std().item())
                self._cache["grad/" + name + "/norm"].append(grad.norm().item())
                self._cache["grad/" + name + "/max"].append(grad.max().item())
                self._cache["grad/" + name + "/min"].append(grad.min().item())
                self._cache["grad/" + name + "/step"].append(self._current_step)
            
            # Weight stats
            if (self.log_weights and 
                self._should_track_weight(name, param)):
                
                weight_stats = {
                    f"weights/{name}/mean": param.data.mean().item(),
                    f"weights/{name}/std": param.data.std().item(),
                    f"weights/{name}/norm": param.data.norm().item(),
                    f"weights/{name}/max": param.data.max().item(),
                    f"weights/{name}/min": param.data.min().item(),
                }
                stats.update(weight_stats)
        
        return stats
    
    def _should_track_grad(self, name: str, param: torch.Tensor) -> bool:
        """Check if we should track gradients for this parameter."""
        if self.filter_grads is None:
            return True # ... default to all parameters
        return self.filter_grads(name, param)
    
    def _should_track_weight(self, name: str, param: torch.Tensor) -> bool:
        """Check if we should track weights for this parameter."""
        if self.filter_weights is None:
            return True # ... default to all parameters
        return self.filter_weights(name, param)
    
    def _should_track_activation(self, name: str, module: nn.Module) -> bool:
        """Check if we should track activations for this module."""
        if self.filter_activations is None:
           return True # ... default to all modules
        return self.filter_activations(name, module)
    
    def _register_activation_hooks(self, model):
        """Register forward hooks to accumulate activations."""

        def create_activation_hook(name):
            def hook(module, input, output):
                if isinstance(output, torch.Tensor):
                    # Add to temporary cache instead of logging immediately
                    self._cache.activations[name + "/mean"].append(output.mean().item())
                    self._cache.activations[name + "/std"].append(output.std().item())
                    self._cache.activations[name + "/norm"].append(output.norm().item())
                    self._cache.activations[name + "/max"].append(output.max().item())
                    self._cache.activations[name + "/min"].append(output.min().item())
                    self._cache.activations[name + "/hist"].append(output.detach().abs().histc(bins=40, min=0.0, max=1.0))
                    self._cache.activations[name + "/step"].append(self._current_step)
            return hook
        
        # Register hooks for filtered modules
        for name, module in model.named_modules():
            if self._should_track_activation(name, module):
                hook = module.register_forward_hook(create_activation_hook(name))
                self._hooks.append(hook)
    
    def _update_cache(self, stats: dict, step: int):
        """Update the historical cache with new stats."""
        # TODO
        ...
    
    def on_before_forward(self, step: int):
        """Update current step for activation logging."""
        self._current_step = step

    def _remove_activation_hooks(self):
        """Remove activation hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def _clear_cache(self):
        """Clear the cache."""
        del self._cache
        gc.collect()

    def __del__(self):
        self._remove_activation_hooks()
        self._clear_cache()

# %% Training function with Fabric
def train_with_fabric(cfg, debug=False):
    """Main training function using Lightning Fabric"""
    
    # Create callbacks
    filters = create_module_filters()
    gradient_callback = GradientTrackingCallback(
        log_freq=50,
        log_grads=True,
        log_weights=True, 
        log_activations=True,
        keep_cache=debug,  # Keep cache in debug mode for analysis
        # Example: Only track large parameters for gradients/weights to reduce noise
        filter_grads=filters['large_parameters_only'],
        filter_weights=filters['backbone_parameters_only'],
        # Track all default activation modules (Linear, Conv, etc.)
        filter_activations=None,
    )
    callbacks = [gradient_callback]
    
    # Setup Fabric
    fabric = setup_fabric(cfg, debug, callbacks=callbacks)
    fabric.launch()
    
    # Data loading
    if cfg.get("embedder"):
        if cfg.embedder.get("cache"):
            embeddings_cache = H5EmbeddingStore(
                os.path.join(DATA_PATH, cfg.embedder.cache.path),
                cache_size=cfg.embedder.cache.cache_size,
            )
        else:
            embeddings_cache = None

        if cfg.get("model"):
            model = cfg.embedder.model
        else:
            model = None

        embedder = EmbedderWithCache(
            model=model, cache=embeddings_cache, device=fabric.device
        )

    data = pd.read_csv(os.path.join(DATA_PATH, cfg.task.paths.data))
    data["aa_seq"] = data["aa_variant"].apply(
        lambda x: mutation.Variant.from_str(x).get_sequence(wildtype=SRIRED_WT_SEQ)
    )
    train = data.query(" & ".join(map(lambda x: f"({x})", cfg.task.split.train))).copy()
    val = data.query(" & ".join(map(lambda x: f"({x})", cfg.task.split.val))).copy()

    # Create dataset
    if debug:
        logger.info("... creating sub-dataset for debugging")
        def create_sub_dataset(n: int = 64, random_state: int = 28) -> np.ndarray:
            idxs = train.aa_seq.sample(n, random_state=random_state).index.values
            for i, v in enumerate(["WT", "T241A", "S68P", "S68P,T241A"]):
                v_idx = train[train.aa_variant == v].index[0]
                if v_idx not in idxs:
                    idxs[i] = v_idx
            return idxs
        idxs = create_sub_dataset(n=16, random_state=28)
    else:
        idxs = train.index.values
        
    train_dataset = PandasDataset(train)
    train_pairs_dataset = PairDatasetWrapper(train_dataset)
    pair_sampler = PairSampler(idxs, shuffle=True)
    pair_loader = torch.utils.data.DataLoader(
        train_pairs_dataset,
        batch_size=cfg.loader.train.batch_size,
        sampler=pair_sampler,
        num_workers=cfg.loader.train.num_workers,
        collate_fn=lambda x: pair_collate(x, embedder),
        prefetch_factor=cfg.loader.train.prefetch_factor,
        persistent_workers=cfg.loader.train.persistent_workers,
    )
    # ... attempt getting a test batch
    # %%
    test_batch = next(iter(pair_loader))
    # %%
    # Setup model
    model = hydra.utils.instantiate(cfg.model)
    
    # Setup optimizer
    optimizer = configure_optimizers_fabric(
        model,
        weight_decay=0.1,
        learning_rate=6e-4,
        betas=(0.9, 0.999),
    )
    
    # Setup model, optimizer, and dataloader with Fabric
    model, optimizer = fabric.setup(model, optimizer)
    pair_loader = fabric.setup_dataloaders(pair_loader)
    
    # Initialize callback with fabric and model
    fabric.call("setup", fabric=fabric, model=model)
    
    # Training configuration
    loss_fn = nn.MSELoss()
    n_epochs = 1000
    max_grad_norm = 1.0
    
    # Log hyperparameters
    fabric.log_dict({
        "hyperparameters/learning_rate": 6e-4,
        "hyperparameters/weight_decay": 0.1,
        "hyperparameters/batch_size": cfg.loader.train.batch_size,
        "hyperparameters/max_grad_norm": max_grad_norm,
        "hyperparameters/n_epochs": n_epochs,
    })
    
    # Training loop
    model.train()
    global_step = 0
    
    fabric.barrier()
    fabric.print(f"Starting training for {n_epochs} epochs...")
    
    for epoch in range(n_epochs):
        epoch_losses = []
        epoch_grad_norms = []
            
        for batch_idx, batch in enumerate(pair_loader):
            optimizer.zero_grad()
            
            # Move data to device (Fabric handles this automatically)
            data = batch["data"]
            
            # Notify callbacks before forward pass (for activation logging)
            fabric.call("on_before_forward", step=global_step)
            
            # Forward pass
            if cfg.trainer.get("symmetrize"):
                symmetric, antisymmetric = model.forward_symm_antisymm(data["embedding"])
                loss = loss_fn(antisymmetric, data["fitness"])
                loss += loss_fn(symmetric, torch.zeros_like(data["fitness"]))
            else:
                output = model(data["embedding"])
                loss = loss_fn(output, data["fitness"])
            
            # Backward pass
            fabric.backward(loss)
            
            # Learning rate scheduling
            lr = get_lr(
                global_step,
                lr_max=1e-2,
                lr_min=1e-2,
                warmup_steps=10,
                lr_decay_steps=2_000_000,
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            
            # Gradient clipping
            grad_norm = fabric.clip_gradients(model, optimizer, max_norm=max_grad_norm)
            
            # Log gradients before optimizer step
            fabric.call("on_before_optimizer_step", model=model, step=global_step)
            
            # Optimizer step
            optimizer.step()
            
            # Log weights and other metrics after step
            fabric.call("on_train_step_end", model=model, step=global_step)
            
            # Log metrics
            fabric.log_dict({
                "train/loss": loss.item(),
                "train/grad_norm": grad_norm.item() if grad_norm is not None else 0.0,
                "train/learning_rate": lr,
                "train/epoch": epoch,
            }, step=global_step)
            
            epoch_losses.append(loss.item())
            if grad_norm is not None:
                epoch_grad_norms.append(grad_norm.item())
            
            # Update progress bar
            if global_step % 100 == 0:
                fabric.print(f"Step {global_step} | Epoch {epoch} | loss: {loss.item():.4f}, grad_norm: {grad_norm.item() if grad_norm is not None else 0:.4f}, lr: {lr:.2e}")
            
            global_step += 1
        
        # Log epoch statistics
        epoch_loss = np.mean(epoch_losses)
        epoch_grad_norm = np.mean(epoch_grad_norms) if epoch_grad_norms else 0.0
        
        fabric.log_dict({
            "epoch/loss": epoch_loss,
            "epoch/grad_norm": epoch_grad_norm,
        }, step=epoch)
        
        fabric.print(f"Epoch {epoch+1} - Loss: {epoch_loss:.4f}, Grad Norm: {epoch_grad_norm:.4f}")
        
        # Save checkpoint periodically
        if (epoch + 1) % 100 == 0:
            checkpoint = {
                "model": model,
                "optimizer": optimizer,
                "epoch": epoch,
                "global_step": global_step,
                "config": cfg,
            }
            fabric.save(f"checkpoint_epoch_{epoch+1}.ckpt", checkpoint)
    
    # Clean up callbacks
    fabric.call("teardown")
    
    fabric.print("Training completed!")
    
    # Save final model
    final_checkpoint = {
        "model": model,
        "optimizer": optimizer,
        "epoch": n_epochs,
        "global_step": global_step,
        "config": cfg,
    }
    fabric.save("final_model.ckpt", final_checkpoint)
    
    return model, optimizer, fabric



# %% Run training
if __name__ == "__main__":
    model, optimizer, fabric = train_with_fabric(cfg, debug=debug)
