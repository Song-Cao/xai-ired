# %% Imports
import os

import hydra
import lovely_tensors as lt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from loguru import logger
from omegaconf import OmegaConf, open_dict

from xai.callbacks import (
    ModelSummaryCallback,
    PrintCallback,
    TimingCallback,
    TrainingHealthTracker,
)

# Lightning Fabric imports
from xai.constants import DATA_PATH, SRIRED_WT_SEQ
from xai.dataloading.base import (
    PairDatasetWrapper,
    PairSampler,
    PandasDataset,
    pair_collate,
)
from xai.embedding.base import EmbedderWithCache
from xai.fabric import (
    FabricTrainer,
)
from xai.tool import clean, mutation
from xai.tool.h5 import H5EmbeddingStore
from xai.tool.hydra_utils import build_hydra_config
from xai.tool.torch_utils import assert_same_shape, get_device

lt.monkey_patch()
clean.clean()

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
        cfg.train = dict(print_every=1, overfit=False)
        if clean.is_ipython():
            cfg.tags += ["notebook"]
            logger.warning("Running in notebook mode.")

logger.info(
    f"... using config: \n{'-' * 60}\n{OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True)}\n{'-' * 60}"
)

if debug:
    logger.warning("Running in debug mode.")

# %% Set up data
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
        model=model, cache=embeddings_cache, device=get_device(["cpu"])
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
pair_sampler = PairSampler(idxs, shuffle=True, symmetric=cfg.task.symmetric)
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
test_batch = next(iter(pair_loader))
x = test_batch["data"]["embedding"]
x.plt


# %% Set up training
class MyTrainer(FabricTrainer):
    def loss_fn(self, pred, target):
        assert_same_shape(pred, target)
        per_sample_loss = nn.functional.mse_loss(pred, target, reduction="none")
        per_sample_error = torch.abs(pred - target)  # MAE per sample
        return {
            "loss_per_sample": per_sample_loss,
            "loss": per_sample_loss.mean(),
            "error_per_sample": per_sample_error,
            "error": per_sample_error.mean(),
        }

    def training_step(self, batch, batch_idx, is_accumulating: bool = False):
        model = self.state["model"]
        cfg = self.state["cfg"]

        x = batch["data"]["embedding"]
        B, L, D = x.shape
        y = batch["data"]["fitness"]

        # pred = model(batch["data"]["embedding"])
        if cfg.trainer.get("symmetric", False):
            symm, pred = model.forward_symm_antisymm(x)
            pred = pred.squeeze()
            loss_dict = self.loss_fn(pred, y)
            loss = loss_dict["loss"]
            loss += self.loss_fn(symm, torch.zeros_like(symm))["loss"]
        else:
            pred = model(x)
            pred = pred.squeeze()
            loss_dict = self.loss_fn(pred, y)
            loss = loss_dict["loss"]

        loss.backward()

        return {
            "loss": loss,
            "outputs": {"pred": pred, "true": y},
            "loss_dict": loss_dict,
        }

    def validation_step(self, batch, batch_idx):
        pass


callbacks = [
    TrainingHealthTracker(
        log_freq=10,
        keep_cache=True,
        filter_grads=lambda x: "_forward_module" in x,
        filter_weights=lambda x: "_forward_module" in x,
        filter_activations=lambda x, m: ("_forward_module" in x)
        and (
            m.__name__ in ("Linear", "TransformerEncoderLayer", "Embedding", "Conv1d")
        ),
    ),
    PrintCallback(log_freq=1),
    # TimingCallback(log_freq=10),
    # ModelSummaryCallback(),
]
# loggers = list(hydra.utils.instantiate(cfg.logger).values())
loggers = []
model = hydra.utils.instantiate(cfg.model)
optimizer = hydra.utils.call(cfg.trainer.optimizer, model)
scheduler = hydra.utils.call(cfg.trainer.scheduler, optimizer)
trainer = MyTrainer(
    accelerator="mps", callbacks=callbacks, loggers=loggers, clip_grad_max_norm=1.0
)
print("... setting up trainer ...")
trainer.setup(model, optimizer, scheduler, cfg)
print("... fitting ...")
trainer.fit(train_loader=pair_loader)

# %%
import matplotlib.pyplot as plt
import toolz

import xai.tool.nn_analysis as nna

c = callbacks[0]._cache
c = map_to(toolz.valmap(torch.stack, c), device="cpu")

for param, values in toolz.keyfilter(
    lambda x: x.startswith("grad") and x.endswith("hist"), c
).items():
    import numpy as np

    steps = np.array(c["step"])
    norms = np.array(c[param.replace("hist", "norm")])
    hist_values = np.array(c[param])
    nna.plot_tensor_hist(hist_values, name=param, norms=norms, steps=steps)
    plt.show()


# %%
import toolz

c = callbacks[0]._cache
c = map_to(toolz.valmap(torch.stack, c), device="cpu")

i = 0
for param, values in toolz.keyfilter(
    lambda x: x.startswith("weights") and x.endswith("mean"), c
).items():
    steps = np.array(c["step"])
    mean = np.array(values)
    std = np.array(c[param.replace("mean", "std")])
    min_val = np.array(c[param.replace("mean", "min")])
    max_val = np.array(c[param.replace("mean", "max")])
    norm = np.array(c[param.replace("mean", "norm")])
    nna.plot_tensor_stats(
        steps=steps,
        mean=mean,
        std=std,
        min_val=min_val,
        max_val=max_val,
        norm=norm,
        name=param,
    )
    plt.show()
    break

# %%
import torch


class BasicBlock1D(nn.Module):
    """Basic residual block for 1D ResNet"""

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock1D, self).__init__()

        # First convolution
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)

        # Second convolution
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        # First conv block
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # Second conv block
        out = self.conv2(out)
        out = self.bn2(out)

        # Skip connection
        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet1D(nn.Module):
    """1D ResNet architecture adapted for protein sequence embeddings"""

    def __init__(self, block, layers, input_channels=960, num_classes=1):
        super(ResNet1D, self).__init__()

        self.in_channels = 64

        # Initial convolution layer
        self.conv1 = nn.Conv1d(
            input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # Residual layers
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # Global average pooling and final classifier
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512 * block.expansion, num_classes, bias=False)

        # Initialize weights
        self._initialize_weights()

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(
                    self.in_channels,
                    out_channels * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion

        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Input shape: (B, L=292, C=960)
        # Transpose to (B, C=960, L=292) for Conv1d
        x = x.transpose(1, 2)

        # Initial layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Residual blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Global average pooling
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        # Final prediction
        x = self.fc(x)

        return x


def resnet18_1d(input_channels=960, num_classes=1):
    """
    Create ResNet18 for 1D convolutions

    Args:
        input_channels (int): Number of input channels (960 for your embeddings)
        num_classes (int): Number of output classes (1 for regression)

    Returns:
        ResNet1D model
    """
    return ResNet1D(BasicBlock1D, [2, 2, 2, 2], input_channels, num_classes)


# Training setup as mentioned in the paper
from xai.model.modules.mixin import SymmetricAntisymmetricMixin


class DyAbModel(nn.Module, SymmetricAntisymmetricMixin):
    """Complete model for property difference prediction"""

    def __init__(self, input_channels=960):
        super(DyAbModel, self).__init__()
        self.resnet = resnet18_1d(input_channels=input_channels, num_classes=1)

    def forward(self, x):
        # x should be relative embeddings with shape (B, L=292, C=960)
        return self.resnet(x)


callbacks = [
    TrainingHealthTracker(log_freq=1, keep_cache=True),
    TimingCallback(log_freq=10),
    ModelSummaryCallback(),
]
loggers = list(hydra.utils.instantiate(cfg.logger).values())
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda x: 1.0)
model = DyAbModel()
trainer = MyTrainer(
    accelerator="mps", callbacks=callbacks, loggers=loggers, clip_grad_max_norm=1.0
)
print("... setting up trainer ...")
trainer.setup(model, optimizer, scheduler)
print("... fitting ...")
trainer.fit(train_loader=pair_loader)

# %%
# Initialize the trainer

# # %% Lightning Fabric Setup
# def setup_fabric(cfg, debug=False, callbacks=None):
#     """Setup Lightning Fabric with loggers and best practices"""

#     # Configure loggers
#     loggers = []

#     # WandB Logger
#     if not debug:  # Skip wandb in debug mode
#         wandb_logger = WandbLogger(
#             log_model=True,
#             save_dir="./logs",
#             **cfg.logger.wandb
#         )
#         loggers.append(wandb_logger)

#     # TensorBoard Logger
#     tb_logger = TensorBoardLogger(
#         root_dir="./logs",
#         name="transformer_experiment"
#     )
#     loggers.append(tb_logger)

#     # Setup strategy for multi-GPU if available
#     strategy = "auto"
#     if torch.cuda.device_count() > 1 and not debug:
#         strategy = DDPStrategy(find_unused_parameters=False)

#     # Initialize Fabric
#     fabric = Fabric(
#         accelerator="auto",
#         devices="auto" if not debug else 1,
#         strategy=strategy,
#         precision="16-mixed" if not debug else "32-true",
#         loggers=loggers,
#         callbacks=callbacks or [],  # Include callbacks
#     )

#     return fabric

# # %% Enhanced optimizer configuration with Fabric
# def configure_optimizers_fabric(
#     model: nn.Module,
#     weight_decay: float,
#     learning_rate: float,
#     betas: tuple[float, float],
# ):
#     """Set up AdamW optimizer for model with Fabric"""
#     # start with all of the candidate parameters
#     param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}

#     # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
#     # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
#     decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
#     nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
#     optim_groups = [
#         {"params": decay_params, "weight_decay": weight_decay},
#         {"params": nodecay_params, "weight_decay": 0.0},
#     ]
#     num_decay_params = sum(p.numel() for p in decay_params)
#     num_nodecay_params = sum(p.numel() for p in nodecay_params)
#     print(
#         f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters"
#     )
#     print(
#         f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters"
#     )

#     # Create AdamW optimizer and use the fused version if it is available
#     fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
#     use_fused = fused_available and torch.cuda.is_available()
#     extra_args = dict(fused=True) if use_fused else dict()
#     optimizer = torch.optim.AdamW(
#         optim_groups, lr=learning_rate, betas=betas, **extra_args
#     )
#     print(f"using fused AdamW: {use_fused}")

#     return optimizer

# def get_lr(
#     step: int, lr_max: float, warmup_steps: int, lr_decay_steps: int, lr_min: float
# ):
#     """Cosine learning rate scheduler with linear warmup"""
#     # 1) linear warmup for warmup_iters steps
#     if step < warmup_steps:
#         return lr_max * (step + 1) / (warmup_steps + 1)
#     # 2) if it > lr_decay_iters, return min learning rate
#     if step > lr_decay_steps:
#         return lr_min
#     # 3) in between, use cosine decay down to min learning rate
#     decay_ratio = (step - warmup_steps) / (lr_decay_steps - warmup_steps)
#     assert 0 <= decay_ratio <= 1
#     coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff ranges 0..1
#     return lr_min + coeff * (lr_max - lr_min)

# # %% Keep existing utility functions (EmbedderWithCache, pair_collate, etc.)
# # ... (include all your existing utility functions here)
# # TODO: Remove this patch once we store sequence in embedding instead of variant headers


# # %% Helper functions for module filtering
# def create_module_filters():
#     """Create common module filter functions for the GradientTrackingCallback."""

#     def transformer_layers_only(name: str, module: nn.Module) -> bool:
#         """Track only transformer/attention layers."""
#         return any(keyword in name.lower() for keyword in ['transformer', 'attention', 'attn']) and \
#                isinstance(module, (nn.Linear, nn.MultiheadAttention))

#     def linear_layers_only(name: str, module: nn.Module) -> bool:
#         """Track only linear layers."""
#         return isinstance(module, nn.Linear)

#     def backbone_parameters_only(name: str, param: torch.Tensor) -> bool:
#         """Track only backbone parameters (exclude heads, classifiers, etc.)."""
#         exclude_keywords = ['head', 'classifier', 'fc', 'final']
#         return not any(keyword in name.lower() for keyword in exclude_keywords)

#     def large_parameters_only(name: str, param: torch.Tensor, min_numel: int = 1000) -> bool:
#         """Track only parameters with more than min_numel elements."""
#         return param.numel() >= min_numel

#     def embedding_and_output_layers(name: str, module: nn.Module) -> bool:
#         """Track embedding and output layers."""
#         return any(keyword in name.lower() for keyword in ['embed', 'output', 'head']) and \
#                isinstance(module, (nn.Linear, nn.Embedding))

#     return {
#         'transformer_layers_only': transformer_layers_only,
#         'linear_layers_only': linear_layers_only,
#         'backbone_parameters_only': backbone_parameters_only,
#         'large_parameters_only': large_parameters_only,
#         'embedding_and_output_layers': embedding_and_output_layers,
#     }

# # %% Gradient and activation tracking utilities
# from dataclasses import dataclass, field
# from collections import defaultdict
# from toolz import keymap
# import gc

# @dataclass
# class TrackerCache:
#     """Cache for tracking gradients, weights, and activations."""
#     cache: dict[str, float | list[float]] = field(default_factory=lambda: {})

#     def is_empty(self):
#         return len(self.cache) == 0

#     def __repr__(self):
#         return f"{self.__class__.__name__}(n_entries={len(self.cache)})"

#     def _to_item_or_list(self, value: float | list[float]) -> float | list[float]:
#         if isinstance(value, (float, int, np.number, list)):
#             return value
#         elif isinstance(value, (np.ndarray, torch.Tensor)):
#             if isinstance(value, torch.Tensor):
#                 value = value.detach().cpu()
#             if value.size == 1:
#                 return value.item()
#             return value.tolist()
#         else:
#             raise ValueError(f"Unsupported type: {type(value)}. Cannot convert to item or list.")

#     def _add(self, key: str, value: float | list[float]):
#         value = self._to_item_or_list(value)
#         if key not in self.cache:
#             self.cache[key] = []
#             self.cache[key].append(value)
#             return

#         # Validate type and length consistency
#         existing = self.cache[key][0]
#         if not isinstance(value, type(existing)):
#             raise ValueError(f"Type mismatch for {key}: expected {type(existing)}, got {type(value)}")

#         if isinstance(value, list) and len(value) != len(existing):
#             raise ValueError(f"Length mismatch for {key}: expected {len(existing)}, got {len(value)}")

#         self.cache[key].append(value)

#     def add_grad(self, name: str, value: float | list[float]):
#         self._add("grads/" + name, value)

#     def add_weight(self, name: str, value: float | list[float]):
#         self._add("weights/" + name, value)

#     def add_activation(self, name: str, value: float | list[float]):
#         self._add("activations/" + name, value)

#     def clear(self):
#         """Reset the cache."""
#         self.cache.clear()

#     def update(self, other: "TrackerCache"):
#         """Update the cache with another cache.

#         Args:
#             other: Another TrackerCache instance whose values will be appended to this cache.
#         """
#         for key, values in other.cache.items():
#             if key not in self.cache:
#                 self.cache[key] = []
#             self.cache[key].extend(values)

# class TrainingHealthTracker:
#     """Fabric callback to track gradients, activations, and weights during training.

#     This callback logs gradient, weight, and activation statistics at specified intervals.
#     Call fabric.call() at appropriate points in your training loop to trigger logging.

#     Args:
#         log_freq (int): Frequency of logging (every N steps). Defaults to 100.
#         log_gradient_stats (bool): Whether to log gradient statistics. Defaults to True.
#         log_weight_stats (bool): Whether to log weight statistics. Defaults to True.
#         log_activation_stats (bool): Whether to log activation statistics. Defaults to True.
#         keep_cache (bool): Whether to keep a local cache of all logged stats. Defaults to False.
#         gradient_modules (callable): Function (name, param) -> bool to filter gradient tracking. None means all.
#         weight_modules (callable): Function (name, param) -> bool to filter weight tracking. None means all.
#         activation_modules (callable): Function (name, module) -> bool to filter activation tracking.
#                                      None means default types (Linear, Conv1d, Conv2d, MultiheadAttention).

#     Example:
#         # Track only transformer layers for activations
#         def transformer_modules(name, module):
#             return 'transformer' in name and isinstance(module, nn.Linear)

#         callback = GradientTrackingCallback(
#             log_freq=50,
#             log_activation_stats=True,
#             activation_modules=transformer_modules,
#             keep_cache=True
#         )
#         fabric = Fabric(callbacks=[callback])

#         # In your training loop:
#         fabric.call("on_before_optimizer_step", model=model, step=global_step)
#         fabric.call("on_train_step_end", model=model, step=global_step)
#     """

#     def __init__(
#         self,
#         log_freq: int = 100,
#         log_grads: bool = True,
#         log_weights: bool = True,
#         log_activations: bool = True,
#         keep_cache: bool = False,
#         filter_grads: callable = None,
#         filter_weights: callable = None,
#         filter_activations: callable = None,
#     ):
#         self.log_freq = log_freq
#         self.log_grads = log_grads
#         self.log_weights = log_weights
#         self.log_activations = log_activations
#         self.keep_cache = keep_cache
#         self.filter_grads = filter_grads
#         self.filter_weights = filter_weights
#         self.filter_activations = filter_activations

#         self._fabric = None
#         self._hooks = []  # Store activation hooks for cleanup
#         self._temp_cache = TrackerCache()
#         self._cache = TrackerCache()
#         self._current_step = 0

#     def setup(self, fabric, model):
#         """Called during fabric setup to initialize the callback."""
#         self._fabric = fabric
#         if self.log_activations:
#             self._register_activation_hooks(model)

#     def on_train_step_start(self, model, step: int):
#         """Called at the start of a training step."""
#         self._current_step = step

#     def on_before_optimizer_step(self, model, step: int):
#         """Log gradients before optimizer step."""
#         if step % self.log_freq == 0:
#             # ... activations stats were already collected in the forward pass

#             # ... collect weight & gradient stats
#             if self.log_grads or self.log_weights:
#                 self._collect_parameter_stats(model, step)

#             # ... log all collected stats at once
#             if not self._temp_cache.is_empty() and self._fabric is not None:
#                 self._fabric.log_dict(self._temp_cache.cache, step=step)

#             if self.keep_cache:
#                 self._cache.update(self._temp_cache)

#     def on_train_step_end(self, model, step: int):
#         """Called at the end of a training step (after optimizer step)."""
#         self._temp_cache.clear()

#     def _collect_parameter_stats(self, model, step: int) -> dict:
#         """Collect gradient and weight statistics in a single parameter iteration."""
#         _C = self._temp_cache # ... alias

#         for name, param in model.named_parameters():
#             # Gradient stats
#             if (self.log_grads and
#                 self._should_track_grad(name, param)):
#                 grad = param.grad
#                 _C.add_grad(name + "/mean", grad.mean().item())
#                 _C.add_grad(name + "/std", grad.std().item())
#                 _C.add_grad(name + "/norm", grad.norm().item())
#                 _C.add_grad(name + "/max", grad.max().item())
#                 _C.add_grad(name + "/min", grad.min().item())
#                 _C.add_grad(name + "/hist", grad.detach().abs().histc(bins=40, min=0.0, max=1.0))
#                 _C.add_grad(name + "/step", self._current_step)

#             # Weight stats
#             if (self.log_weights and
#                 self._should_track_weight(name, param)):
#                 _C.add_weight(name + "/mean", param.data.mean().item())
#                 _C.add_weight(name + "/std", param.data.std().item())
#                 _C.add_weight(name + "/norm", param.data.norm().item())
#                 _C.add_weight(name + "/max", param.data.max().item())
#                 _C.add_weight(name + "/min", param.data.min().item())
#                 _C.add_weight(name + "/hist", param.data.detach().abs().histc(bins=40, min=0.0, max=1.0))
#                 _C.add_weight(name + "/step", self._current_step)

#     def _should_track_grad(self, name: str, param: torch.Tensor) -> bool:
#         """Check if we should track gradients for this parameter."""
#         has_grad = param.grad is not None
#         if self.filter_grads is None:
#             return has_grad # ... default to all parameters
#         return self.filter_grads(name, param) and has_grad

#     def _should_track_weight(self, name: str, param: torch.Tensor) -> bool:
#         """Check if we should track weights for this parameter."""
#         if self.filter_weights is None:
#             return True # ... default to all parameters
#         return self.filter_weights(name, param)

#     def _should_track_activation(self, name: str, module: nn.Module) -> bool:
#         """Check if we should track activations for this module."""
#         if self.filter_activations is None:
#            return True # ... default to all modules
#         return self.filter_activations(name, module)


#     def _register_activation_hooks(self, model):
#         """Register forward hooks to accumulate activations."""
#         _C = self._temp_cache # ... alias

#         # ... build hook factory
#         def create_activation_hook(name):
#             def hook(module, input, output):
#                 if isinstance(output, torch.Tensor) and (self._current_step % self.log_freq == 0):
#                     # Add to temporary cache instead of logging immediately
#                     _C.add_activation(name + "/mean", output.mean().item())
#                     _C.add_activation(name + "/std", output.std().item())
#                     _C.add_activation(name + "/norm", output.norm().item())
#                     _C.add_activation(name + "/max", output.max().item())
#                     _C.add_activation(name + "/min", output.min().item())
#                     _C.add_activation(name + "/hist", output.detach().abs().histc(bins=40, min=0.0, max=10.0))
#                     _C.add_activation(name + "/step", self._current_step)
#             return hook

#         # ... register hooks for filtered modules
#         for name, module in model.named_modules():
#             if self._should_track_activation(name, module):
#                 hook = module.register_forward_hook(create_activation_hook(name))
#                 self._hooks.append(hook)

#     def _remove_activation_hooks(self):
#         """Remove activation hooks."""
#         for hook in self._hooks:
#             hook.remove()
#         self._hooks.clear()

#     def __del__(self):
#         self._remove_activation_hooks()
#         del self._temp_cache
#         del self._cache
#         gc.collect()

# callback = TrainingHealthTracker(log_freq=1, log_grads=True, log_weights=True, log_activations=True, keep_cache=True)

# # Create a simple model
# model = nn.Sequential(
#     nn.Linear(100, 100),
#     nn.ReLU(),
#     nn.LayerNorm(100),
#     nn.Linear(100, 100),
#     nn.ReLU(),
#     nn.LayerNorm(100),
#     nn.Linear(100, 100),
#     nn.ReLU(),
#     nn.LayerNorm(100),
#     nn.Linear(100, 1)
# )
# callback._register_activation_hooks(model)
# loss_fn = nn.MSELoss()
# optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
# for i in range(10):
#     print(i)
#     callback.on_train_step_start(model, i)
#     loss = loss_fn(model(torch.randn(100)), torch.randn(1))
#     loss.backward()
#     callback.on_before_optimizer_step(model, i)
#     optimizer.step()
#     optimizer.zero_grad()
#     callback.on_train_step_end(model, i)

# # callback._short_term_cache.cache
# callback._cache.cache
# import matplotlib.pyplot as plt
# plt.matshow(np.array(callback._cache.cache["activations/0/hist"]))

# # %% Training function with Fabric
# def train_with_fabric(cfg, debug=False):
#     """Main training function using Lightning Fabric"""

#     # Create callbacks
#     filters = create_module_filters()
#     gradient_callback = TrainingHealthTracker(
#         log_freq=50,
#         log_grads=True,
#         log_weights=True,
#         log_activations=True,
#         keep_cache=debug,  # Keep cache in debug mode for analysis
#         # Example: Only track large parameters for gradients/weights to reduce noise
#         filter_grads=filters['large_parameters_only'],
#         filter_weights=filters['backbone_parameters_only'],
#         # Track all default activation modules (Linear, Conv, etc.)
#         filter_activations=None,
#     )
#     callbacks = [gradient_callback]

#     # Setup Fabric
#     fabric = setup_fabric(cfg, debug, callbacks=callbacks)
#     fabric.launch()

#     # Data loading
#     if cfg.get("embedder"):
#         if cfg.embedder.get("cache"):
#             embeddings_cache = H5EmbeddingStore(
#                 os.path.join(DATA_PATH, cfg.embedder.cache.path),
#                 cache_size=cfg.embedder.cache.cache_size,
#             )
#         else:
#             embeddings_cache = None

#         if cfg.get("model"):
#             model = cfg.embedder.model
#         else:
#             model = None

#         embedder = EmbedderWithCache(
#             model=model, cache=embeddings_cache, device=fabric.device
#         )

#     data = pd.read_csv(os.path.join(DATA_PATH, cfg.task.paths.data))
#     data["aa_seq"] = data["aa_variant"].apply(
#         lambda x: mutation.Variant.from_str(x).get_sequence(wildtype=SRIRED_WT_SEQ)
#     )
#     train = data.query(" & ".join(map(lambda x: f"({x})", cfg.task.split.train))).copy()
#     val = data.query(" & ".join(map(lambda x: f"({x})", cfg.task.split.val))).copy()

#     # Create dataset
#     if debug:
#         logger.info("... creating sub-dataset for debugging")
#         def create_sub_dataset(n: int = 64, random_state: int = 28) -> np.ndarray:
#             idxs = train.aa_seq.sample(n, random_state=random_state).index.values
#             for i, v in enumerate(["WT", "T241A", "S68P", "S68P,T241A"]):
#                 v_idx = train[train.aa_variant == v].index[0]
#                 if v_idx not in idxs:
#                     idxs[i] = v_idx
#             return idxs
#         idxs = create_sub_dataset(n=16, random_state=28)
#     else:
#         idxs = train.index.values

#     train_dataset = PandasDataset(train)
#     train_pairs_dataset = PairDatasetWrapper(train_dataset)
#     pair_sampler = PairSampler(idxs, shuffle=True)
#     pair_loader = torch.utils.data.DataLoader(
#         train_pairs_dataset,
#         batch_size=cfg.loader.train.batch_size,
#         sampler=pair_sampler,
#         num_workers=cfg.loader.train.num_workers,
#         collate_fn=lambda x: pair_collate(x, embedder),
#         prefetch_factor=cfg.loader.train.prefetch_factor,
#         persistent_workers=cfg.loader.train.persistent_workers,
#     )
#     # ... attempt getting a test batch
#     # %%
#     test_batch = next(iter(pair_loader))
#     # %%
#     # Setup model
#     model = hydra.utils.instantiate(cfg.model)

#     # Setup optimizer
#     optimizer = configure_optimizers_fabric(
#         model,
#         weight_decay=0.1,
#         learning_rate=6e-4,
#         betas=(0.9, 0.999),
#     )

#     # Setup model, optimizer, and dataloader with Fabric
#     model, optimizer = fabric.setup(model, optimizer)
#     pair_loader = fabric.setup_dataloaders(pair_loader)

#     # Initialize callback with fabric and model
#     fabric.call("setup", fabric=fabric, model=model)

#     # Training configuration
#     loss_fn = nn.MSELoss()
#     n_epochs = 1000
#     max_grad_norm = 1.0

#     # Log hyperparameters
#     fabric.log_dict({
#         "hyperparameters/learning_rate": 6e-4,
#         "hyperparameters/weight_decay": 0.1,
#         "hyperparameters/batch_size": cfg.loader.train.batch_size,
#         "hyperparameters/max_grad_norm": max_grad_norm,
#         "hyperparameters/n_epochs": n_epochs,
#     })

#     # Training loop
#     model.train()
#     global_step = 0

#     fabric.barrier()
#     fabric.print(f"Starting training for {n_epochs} epochs...")

#     for epoch in range(n_epochs):
#         epoch_losses = []
#         epoch_grad_norms = []

#         for batch_idx, batch in enumerate(pair_loader):
#             optimizer.zero_grad()

#             # Move data to device (Fabric handles this automatically)
#             data = batch["data"]

#             # Notify callbacks before forward pass (for activation logging)
#             fabric.call("on_before_forward", step=global_step)

#             # Forward pass
#             if cfg.trainer.get("symmetrize"):
#                 symmetric, antisymmetric = model.forward_symm_antisymm(data["embedding"])
#                 loss = loss_fn(antisymmetric, data["fitness"])
#                 loss += loss_fn(symmetric, torch.zeros_like(data["fitness"]))
#             else:
#                 output = model(data["embedding"])
#                 loss = loss_fn(output, data["fitness"])

#             # Backward pass
#             fabric.backward(loss)

#             # Learning rate scheduling
#             lr = get_lr(
#                 global_step,
#                 lr_max=1e-2,
#                 lr_min=1e-2,
#                 warmup_steps=10,
#                 lr_decay_steps=2_000_000,
#             )
#             for param_group in optimizer.param_groups:
#                 param_group["lr"] = lr

#             # Gradient clipping
#             grad_norm = fabric.clip_gradients(model, optimizer, max_norm=max_grad_norm)

#             # Log gradients before optimizer step
#             fabric.call("on_before_optimizer_step", model=model, step=global_step)

#             # Optimizer step
#             optimizer.step()

#             # Log weights and other metrics after step
#             fabric.call("on_train_step_end", model=model, step=global_step)

#             # Log metrics
#             fabric.log_dict({
#                 "train/loss": loss.item(),
#                 "train/grad_norm": grad_norm.item() if grad_norm is not None else 0.0,
#                 "train/learning_rate": lr,
#                 "train/epoch": epoch,
#             }, step=global_step)

#             epoch_losses.append(loss.item())
#             if grad_norm is not None:
#                 epoch_grad_norms.append(grad_norm.item())

#             # Update progress bar
#             if global_step % 100 == 0:
#                 fabric.print(f"Step {global_step} | Epoch {epoch} | loss: {loss.item():.4f}, grad_norm: {grad_norm.item() if grad_norm is not None else 0:.4f}, lr: {lr:.2e}")

#             global_step += 1

#         # Log epoch statistics
#         epoch_loss = np.mean(epoch_losses)
#         epoch_grad_norm = np.mean(epoch_grad_norms) if epoch_grad_norms else 0.0

#         fabric.log_dict({
#             "epoch/loss": epoch_loss,
#             "epoch/grad_norm": epoch_grad_norm,
#         }, step=epoch)

#         fabric.print(f"Epoch {epoch+1} - Loss: {epoch_loss:.4f}, Grad Norm: {epoch_grad_norm:.4f}")

#         # Save checkpoint periodically
#         if (epoch + 1) % 100 == 0:
#             checkpoint = {
#                 "model": model,
#                 "optimizer": optimizer,
#                 "epoch": epoch,
#                 "global_step": global_step,
#                 "config": cfg,
#             }
#             fabric.save(f"checkpoint_epoch_{epoch+1}.ckpt", checkpoint)

#     # Clean up callbacks
#     fabric.call("teardown")

#     fabric.print("Training completed!")

#     # Save final model
#     final_checkpoint = {
#         "model": model,
#         "optimizer": optimizer,
#         "epoch": n_epochs,
#         "global_step": global_step,
#         "config": cfg,
#     }
#     fabric.save("final_model.ckpt", final_checkpoint)

#     return model, optimizer, fabric


# # %% Run training
# if __name__ == "__main__":
#     model, optimizer, fabric = train_with_fabric(cfg, debug=debug)

# %%
