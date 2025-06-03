# %% Imports
import copy
import os
import time

import hydra
import lovely_tensors as lt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from loguru import logger
from omegaconf import OmegaConf, open_dict

from xai.callbacks import SUMMARY_STATISTICS, TrainingHealthTracker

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
    LinearWarmupCosineDecayLRScheduler,
)
from xai.tool import clean, mutation
from xai.tool.h5 import H5EmbeddingStore
from xai.tool.hydra_utils import build_hydra_config
from xai.tool.torch_utils import assert_same_shape, get_device, get_memory_usage, map_to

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
pair_sampler = PairSampler(idxs, shuffle=True, symmetric=True)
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


# %%
def loss_fn(pred, target):
    assert_same_shape(pred, target)
    per_sample_loss = nn.functional.mse_loss(pred, target, reduction="none")
    per_sample_error = torch.abs(pred - target)  # MAE per sample
    return {
        "loss_per_sample": per_sample_loss,
        "loss": per_sample_loss.mean(),
        "error_per_sample": per_sample_error,
        "error": per_sample_error.mean(),
    }


class Trainer(FabricTrainer):
    def training_step(self, **kwargs):
        pass

    def validation_step(self, **kwargs):
        pass


callbacks = [
    TrainingHealthTracker(
        keep_cache=True,
        log_freq=10,
        log_grads=SUMMARY_STATISTICS,
        log_weights=SUMMARY_STATISTICS,
        # log_activations=SUMMARY_STATISTICS,
        filter_activations=lambda name, module_type: module_type.__name__
        == "TransformerEncoderLayer",
    )
]
model = hydra.utils.instantiate(cfg.model)
optimizer = hydra.utils.call(cfg.trainer.optimizer, model)
trainer = Trainer(accelerator="mps", callbacks=callbacks, loggers=[])
trainer.setup(model, optimizer)
# model = trainer.state["model"]
optimizer = trainer.state["optimizer"]
# scheduler = trainer.state["scheduler"]
device = trainer.fabric.device
train_loader = pair_loader
fabric = trainer.fabric
get_lr = LinearWarmupCosineDecayLRScheduler._get_lr

# ... at training start
start_time = time.time()


# # ... make folder for training logs & checkpoints
# run_dir = make_logdir(cfg)
# print(f"... logging to {run_dir}")
# health_logger = CSVLogger(os.path.join(run_dir, "health_log.csv"), flush_every=50)
# train_logger = CSVLogger(os.path.join(run_dir, "train_log.csv"), flush_every=100)
# valid_logger = CSVLogger(os.path.join(run_dir, "valid_log.csv"), flush_every=128)

# ... set up training state
fabric.call("on_fit_start", trainer=trainer, model=model)

fabric.call("on_train_epoch_start", trainer=trainer)
epoch = trainer.state["current_epoch"]
model.train()
optimizer.zero_grad(set_to_none=True)
train_iter = iter(train_loader)

if cfg.train.overfit:
    print("WARNING: Overfitting on an artificial batch")
    artificial_batch = next(train_iter)

    def overfit_iter():
        while True:
            yield copy.deepcopy(artificial_batch)

    train_iter = overfit_iter()

# ... run training loop
while True:
    # ... for each step
    fabric.call("on_train_batch_start", trainer=trainer)
    t_start_step_ckpt = time.time()
    step = trainer.state["global_step"]

    #     sample data
    try:
        batch = map_to(next(train_iter), device=device)
        t_loader_ckpt = time.time()
    except StopIteration:
        # ... at epoch end
        fabric.call("on_train_epoch_end", trainer=trainer)
        trainer.state["current_epoch"] += 1

        # ... at fit end
        if (epoch >= cfg.trainer.get("max_epochs", float("inf"))) or (
            step >= cfg.trainer.get("max_steps", float("inf"))
        ):
            # ... termination condition
            fabric.call("on_fit_end", trainer=trainer)
            break

        # ... at epoch start
        fabric.call("on_train_epoch_start", trainer=trainer)
        epoch = trainer.state["current_epoch"]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_iter = iter(train_loader)
        continue

    # ... forward pass
    x = batch["data"]["embedding"]
    y = batch["data"]["fitness"]
    B, L, *D = x.shape
    # pred = model(x)
    symm, pred = model.forward_symm_antisymm(x)
    t_forward_ckpt = time.time()

    # ... compute loss
    loss_dict = loss_fn(pred.squeeze(), batch["data"]["fitness"])
    loss = loss_dict["loss"]
    loss += loss_fn(symm.squeeze(), torch.zeros_like(symm.squeeze()))["loss"]

    # ... backward pass
    loss.backward()
    t_backward_ckpt = time.time()

    # ... clip gradients
    if cfg.trainer.get("clip_grad_max_norm") is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=cfg.trainer.clip_grad_max_norm,
            error_if_nonfinite=True,
            foreach=device.type in ("cpu", "cuda"),
        )

    # ... update parameters
    #     get learning rate
    lr = (
        get_lr(
            step,
            lr_max=cfg.trainer.scheduler.get("lr_max", 2e-4),
            lr_min=cfg.trainer.scheduler.get("lr_min", 1e-5),
            warmup_steps=cfg.trainer.scheduler.get("warmup_steps", 1_000),
            lr_decay_steps=cfg.trainer.scheduler.get("lr_decay_steps", 1_000_000),
        )
        if cfg.trainer.get("scheduler")
        else cfg.trainer.get("lr", 2e-4)
    )
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    # ... perform optimizer step
    fabric.call("on_before_optimizer_step", trainer=trainer, optimizer=optimizer)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    t_optimizer_ckpt = time.time()
    fabric.call("on_after_optimizer_step", trainer=trainer, optimizer=optimizer)

    # ... log training health
    health_metrics = {
        "epoch": epoch,
        "loss": loss.item(),
        "grad_norm": grad_norm.item(),
        "lr": lr,
        "batch_size": B,
        "mem": get_memory_usage(device),
        "seq_len": L,
        "delta_t_step": time.time() - t_start_step_ckpt,
        "delta_t_loader": t_loader_ckpt - t_start_step_ckpt,
        "delta_t_forward": t_forward_ckpt - t_loader_ckpt,
        "delta_t_backward": t_backward_ckpt - t_forward_ckpt,
        "delta_t_optimizer": t_optimizer_ckpt - t_backward_ckpt,
    }
    # health_logger.log(health_metrics, step=step + 1)

    train_metrics = {
        "step": step,
        "epoch": epoch,
        "error": loss_dict["error_per_sample"].detach().cpu().numpy(),
        "loss": loss_dict["loss_per_sample"].detach().cpu().numpy(),
    }
    train_metrics_df = pd.DataFrame(train_metrics)
    # train_logger.log(train_metrics_df.to_dict(orient="records"), step=step + 1)

    # ... log to console
    if step == 0 or (step + 1) % cfg.train.print_every == 0:
        # TODO: refactor into function
        elapsed = time.time() - start_time
        steps_per_second = cfg.train.print_every / elapsed
        print(
            f"|epoch {epoch:3d} | step {step:6d} | {elapsed * 1000 / cfg.train.print_every:5.1f} ms/step | loss {loss.item():8.3f} | grad_norm {grad_norm:8.3f} | lr {lr:8.5f} | {steps_per_second:5.2f} steps/s | seq_len {L:3d} | batch_size {B:3d} | mem: {get_memory_usage(device):8.3f}GB"
        )
        start_time = time.time()

    fabric.call(
        "on_train_batch_end",
        trainer=trainer,
        outputs=loss_dict,
        batch=batch,
        batch_idx=step,
    )
    trainer.state["global_step"] += 1

fabric.call("on_fit_end", trainer)
# %% Validate

sample = pair_collate(
    [
        (train_dataset[0], train_dataset[1]),
        (train_dataset[1], train_dataset[0]),
    ],
    embedder=embedder,
)
sample = map_to(sample, device=device)
model.eval()
with torch.inference_mode():
    x = sample["data"]["embedding"]
    true = sample["data"]["fitness"]
    y = model(x)
    symm, antisymm = model.forward_symm_antisymm(x, single_forward=False)
    symm2, antisymm2 = model.forward_symm_antisymm(x, single_forward=True)
    assert torch.allclose(symm, symm2)
    assert torch.allclose(antisymm, antisymm2)
model.train()
# %%
import matplotlib.pyplot as plt
import toolz

c = callbacks[0]._cache
c = map_to(toolz.valmap(torch.stack, c), device="cpu")

for param, values in toolz.keyfilter(
    lambda x: x.startswith("activations") and x.endswith("hist"), c
).items():
    plt.matshow(np.log1p(values).T)
    plt.colorbar()
    plt.title(param)
    plt.show()

# %%
import matplotlib.pyplot as plt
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

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 7), gridspec_kw={"height_ratios": [5, 1]}, sharex=True
    )

    ax1.plot(steps, mean, label="mean", color="C0")
    ax1.fill_between(
        steps, mean - std, mean + std, alpha=0.2, color="C0", label="±1 std"
    )
    ax1.plot(steps, min_val, "--", color="gray", alpha=0.7, label="min/max")
    ax1.plot(steps, max_val, "--", color="gray", alpha=0.7)
    ax1.ticklabel_format(style="plain", useOffset=False)
    ax1.set_ylabel("Stats", labelpad=0)
    ax1.set_title(param, pad=5)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", bbox_to_anchor=(1, 1), ncol=2)

    ax2.plot(steps, norm, label="norm", color="C1")
    ax2.set_ylabel("Norm", labelpad=0)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", bbox_to_anchor=(1, 1))
    ax2.ticklabel_format(style="plain", useOffset=False)

    plt.tight_layout(pad=0.5, h_pad=0.5, w_pad=0.5)
    plt.show()

    i += 1
    if i > 10:
        break


# %%
