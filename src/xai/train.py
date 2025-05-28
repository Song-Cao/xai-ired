# %% Imports
import inspect
import itertools
import math
import os
from collections import defaultdict

import lovely_tensors as lt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from jaxtyping import Float
from loguru import logger
from tqdm.auto import tqdm

from xai.constants import DATA_PATH, SRIRED_WT_SEQ
from xai.model.baseline import SimpleTransformer, SimpleTransformerConfig
from xai.tool import clean, mutation, nested_dict
from xai.tool.h5 import H5EmbeddingStore
from xai.tool.torch_utils import Timers, get_device

lt.monkey_patch()

compile = False
debug = True
if debug:
    logger.warning("Running in debug mode.")

device = get_device()
logger.info(f"... using device: {device}")

if device.type == "cuda":
    print("... applying CUDA settings ")
    torch.set_float32_matmul_precision("high")
    compile = True

# %% Jupyter setup
%load_ext autoreload
%autoreload 2

clean.clean()


# %%
def configure_optimizers(
    model: nn.Module,
    weight_decay: float,
    learning_rate: float,
    betas: tuple[float, float],
    device: torch.device,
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
    print(
        f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters"
    )
    print(
        f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters"
    )

    # Create AdamW optimizer and use the fused version if it is available
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and device.type in ("cuda", "mps")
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


class PairSampler:
    def __init__(
        self,
        idxs: np.ndarray,
        random_state: int | None = None,
        buffer_size: int = 1_000_000,
        shuffle: bool = True,
    ):
        self.idxs = idxs
        self.buffer_size = buffer_size
        self.rng = np.random.default_rng(random_state)
        self.shuffle = shuffle

        # If buffer size is smaller than 10% of the number of pairs, warn
        if self.buffer_size < 0.1 * len(self):
            logger.warning(
                "Buffer size is less than 10% of the number of pairs. This will restrict randomness."
            )

    def __len__(self):
        return len(self.idxs) * (len(self.idxs) - 1) // 2

    def __iter__(self):
        if self.shuffle:
            idxs = self.idxs[self.rng.permutation(len(self.idxs))]
        else:
            idxs = self.idxs

        buffer = []
        for pair in itertools.combinations(idxs.tolist(), 2):
            buffer.append(pair)
            if len(buffer) >= self.buffer_size:
                if self.shuffle:
                    self.rng.shuffle(buffer)
                for p in buffer:
                    yield p
                buffer = []

        # Handle remaining pairs in buffer
        if buffer:
            if self.shuffle:
                self.rng.shuffle(buffer)
            for p in buffer:
                yield p


class PandasDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        if self.transform:
            row = self.transform(row)

        return row


class PairDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset: torch.utils.data.Dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        # (n choose 2)
        n = len(self.dataset)
        return n * (n - 1) // 2

    def __iter__(self):
        for i, j in itertools.combinations(range(len(self.dataset)), 2):
            yield self[(i, j)]

    def __getitem__(self, idx: tuple[int, int]):
        data = (self.dataset[idx[0]], self.dataset[idx[1]])
        if self.transform:
            data = self.transform(data)
        return data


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
    pin_memory = pin_memory and embedder.device != "cpu"

    # Process batch data
    for pair in batch:
        meta["var"].append((pair[0].aa_variant, pair[1].aa_variant))
        meta["seq"].extend([pair[0].aa_seq, pair[1].aa_seq])
        meta["idx"].append((pair[0].name, pair[1].name))
        meta["fitness"].extend([pair[1].fitness_combined, pair[0].fitness_combined])
        meta["std"].extend([pair[0].std_combined, pair[1].std_combined])
        data["fitness"].append(pair[1].fitness_combined - pair[0].fitness_combined)
        data["std"].append(
            np.sqrt(pair[0].std_combined ** 2 + pair[1].std_combined ** 2)
        )

    # Get embeddings
    embeddings = embedder.embed(meta["seq"])
    N, L, C = embeddings.shape
    embeddings = embeddings.view(N // 2, 2, L, C).diff(dim=1).squeeze(1)

    # Tensors
    data_tensors = {
        "embedding": embeddings.pin_memory() if pin_memory else embeddings,
        "fitness": torch.tensor(
            np.stack(data["fitness"], dtype=np.float32), pin_memory=pin_memory
        ),
        "std": torch.tensor(
            np.stack(data["std"], dtype=np.float32), pin_memory=pin_memory
        ),
    }

    # Metadata
    meta_arrays = {
        "idx": np.asarray(meta["idx"]),
        "fitness": np.asarray(meta["fitness"]),
        "std": np.asarray(meta["std"]),
    }

    return {"data": data_tensors, "meta": meta_arrays}


def prob_greater_than_by_delta(
    vals: Float[torch.Tensor, "N 2"],
    stds: Float[torch.Tensor, "N 2"],
    delta: float = 0.0,
) -> Float[torch.Tensor, "N"]:
    val_diff = vals.diff(dim=1).squeeze(1)  # fitness_1 - fitness_0
    std_combined = torch.sqrt(stds[:, 0] ** 2 + stds[:, 1] ** 2)  # SE of difference
    delta = torch.atleast_1d(torch.as_tensor(delta))
    z_scores = (val_diff - delta.unsqueeze(-1)) / (
        std_combined + 1e-8
    )  # small epsilon to avoid division by zero
    return 0.5 * (1 + torch.erf(z_scores))


# %%  Load all data related stuff
esmc_h5_path = os.path.join(
    DATA_PATH, "processed", "embeddings_srired_chx_cpa_esmc_300m.h5"
)
embeddings = H5EmbeddingStore(esmc_h5_path)
data = pd.read_csv(
    os.path.join(
        DATA_PATH, "processed", "srired_chx_cpa_ngs_fitness_merged_v2025-05-28.csv"
    )
)
data["aa_seq"] = data["aa_variant"].apply(
    lambda x: mutation.Variant.from_str(x).get_sequence(wildtype=SRIRED_WT_SEQ)
)
train = data[data.aa_nham <= 2]
val = data[data.aa_nham > 2]


# ... create a sub-dataset for testing
def create_sub_dataset(n: int = 64, random_state: int = 28) -> np.ndarray:
    idxs = train.aa_seq.sample(n, random_state=random_state).index.values
    for i, v in enumerate(["WT", "T241A", "S68P", "S68P,T241A"]):
        v_idx = train[train.aa_variant == v].index[0]
        if v_idx not in idxs:
            idxs[i] = v_idx
    return idxs


# %%
if debug:
    logger.info("... creating sub-dataset for debugging")
    idxs = create_sub_dataset(n=16, random_state=28)
else:
    idxs = train.index.values
train_dataset = PandasDataset(train)
train_pairs_dataset = PairDatasetWrapper(train_dataset)
pair_sampler = PairSampler(idxs, shuffle=True)
embedder = EmbedderWithCache(model=None, cache=embeddings, device="cpu")
pair_loader = torch.utils.data.DataLoader(
    train_pairs_dataset,
    batch_size=32,
    sampler=pair_sampler,
    num_workers=0 if debug else 6,
    collate_fn=lambda x: pair_collate(x, embedder),
    prefetch_factor=None if debug else 4,
    persistent_workers=True if not debug else False,
)
logger.info(f"... loaded {len(idxs)} sequences, {len(pair_sampler)} pairs")

# TESTING STUFF
# pair_iter = iter(pair_sampler)
# print([next(pair_iter) for _ in range(10)])
# wt_embedding = embedder.embed([SRIRED_WT_SEQ])
# t241a_embedding = embedder.embed([mutation.Variant.from_str("T241A").get_sequence(wildtype=SRIRED_WT_SEQ)])
# (t241a_embedding - wt_embedding).plt
batch = next(iter(pair_loader))
batch = nested_dict.map_values(
    batch, lambda x: x.to(device) if isinstance(x, torch.Tensor) else x
)


# %%
# Sample a set of pairs of sequences and embed them


# # ... min-max normalize embeddings to [-1,1]
# #     (actually not needed b.c. min is usually -0.95ish, max usually 0.7ish)
# emb_min = emb.amin(dim=(1,2))
# emb_max = emb.amax(dim=(1,2))
# # emb = 2 * (emb - emb_min) / (emb_max - emb_min) - 1


# ... use a simple BottleNeckTransformer to predict the target
import torch
from jaxtyping import Float

cfg = SimpleTransformerConfig(
    d_in=960,
    d_embed=64,
    d_ff=256,
    d_out=1,
    n_layers=4,
    n_heads=8,
    max_seq_len=292,
    pos_embedding="sinusoidal",
)
model = SimpleTransformer(cfg)
model.to(device)
model.summary()

loss_fn = nn.MSELoss()
initial_loss = loss_fn(model(batch["data"]["embedding"]), batch["data"]["fitness"])
print(f"Initial loss: {initial_loss.item():.4f}")

# %%
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
n_epochs = 1000
max_grad_norm = 1.0  # For gradient clipping
timers = Timers()

losses = []  # To store loss values for plotting
grad_norms = []  # To store gradient norms

import matplotlib.pyplot as plt
from IPython.display import clear_output


def plot_loss(losses):
    clear_output(wait=True)
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.yscale("log")  # Use log scale for y-axis
    plt.grid(True)
    plt.show()


losses = []
grad_norms = []
epoch_bar = tqdm(range(n_epochs), desc="Training")
global_step = 0
epoch_loss = initial_loss.item()
timers("train").start()
for epoch in epoch_bar:
    timers("epoch").start()
    epoch_start_step = global_step
    epoch_bar.set_postfix({"loss": f"{epoch_loss:.4f}"})

    batch_iter = iter(pair_loader)
    batch_bar = tqdm(range(len(pair_loader)), desc="Step in epoch", leave=False)
    for batch_idx in batch_bar:
        timers("step").start()
        optimizer.zero_grad()

        timers("loader").start()
        batch = next(batch_iter)
        data = nested_dict.map_values(batch["data"], lambda x: x.to(device))
        timers("loader").stop()

        timers("forward").start()
        output = model(data["embedding"])
        timers("forward").stop()

        batch_loss = loss_fn(output, data["fitness"])

        timers("backward").start()
        batch_loss.backward()
        timers("backward").stop()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        grad_norms.append(grad_norm.item())

        timers("optimizer").start()
        optimizer.step()
        timers("optimizer").stop()

        losses.append(batch_loss.item())
        batch_bar.set_postfix(
            {"loss": f"{batch_loss.item():.4f}", "grad_norm": f"{grad_norm:.4f}"}
        )
        global_step += 1

        timers("step").stop()
        timers.log(["step", "loader", "forward", "backward", "optimizer"], reset=True)
        if (global_step) % 100 == 0:  # Plot every 100 epochs
            plot_loss(losses)

    epoch_loss = np.mean(losses[epoch_start_step:global_step])
    timers("epoch").stop()

timers("train").stop()

# Get a random batch for final loss calculation
final_batch = next(iter(pair_loader))
print(
    f"Final loss: {loss_fn(model(final_batch['data']['embedding']), final_batch['data']['fitness']).item():.4f}"
)

# Final plot
plot_loss(losses)

# Print some statistics about gradient norms
print(f"Mean grad norm: {np.mean(grad_norms):.4f}")
print(f"Max grad norm: {np.max(grad_norms):.4f}")
print(f"Min grad norm: {np.min(grad_norms):.4f}")


# %% Plotting and analysis tools
def show_mat(x: torch.Tensor, add: float = 0.001, log: bool = True) -> None:
    if log:
        mat = x.abs().add(add).log()
        plt.matshow(mat)
        plt.colorbar(format=lambda x, _: f"{np.exp(x):.3f}")
    else:
        plt.matshow(x.abs().add(add))
        plt.colorbar()


def plot_channel_wise_stats(x: torch.Tensor) -> None:
    mean = x.mean(0)
    std = x.std(0)
    median = x.median(0)
    p5 = x.quantile(0.05, dim=0)
    p25 = x.quantile(0.25, dim=0)
    p75 = x.quantile(0.75, dim=0)
    p95 = x.quantile(0.95, dim=0)
    fig, axs = plt.subplots(4, 1, figsize=(15, 10))
    hists = [x[:, i].abs().histc(bins=40, min=0, max=0.01) for i in range(x.shape[1])]
    hists = torch.stack(hists).T
    axs[0].imshow(hists, aspect="auto")  # Smaller aspect ratio makes plot taller
    # axs[1].imshow(hists.log1p(), aspect="auto")  # Smaller aspect ratio makes plot taller
    # Option 2: Use explained variance ratio (like PCA)
    # This shows what fraction each channel contributes to total variance
    channel_vars = x.var(0)
    channel_acts = x.abs().mean(0)
    sorted_indices = torch.argsort(channel_vars, descending=True)
    var_ratios = channel_vars / channel_vars.sum()
    act_ratios = channel_acts / channel_acts.sum()
    cumulative_var_ratio = torch.cumsum(
        var_ratios[torch.argsort(var_ratios, descending=True)], dim=0
    )
    cumulative_act_ratio = torch.cumsum(
        act_ratios[torch.argsort(act_ratios, descending=True)], dim=0
    )
    # Plot percentage of total variability explained vs number of channels
    axs[1].plot(
        torch.arange(x.shape[1]),
        cumulative_var_ratio * 100,
        label="Variance",
        color="C0",
    )
    axs[1].plot(
        torch.arange(x.shape[1]),
        cumulative_act_ratio * 100,
        label="Activity",
        color="C1",
    )
    axs[1].legend()
    axs[1].set_ylabel("% of total variance explained")
    axs[1].grid(True)
    axs[1].set_xlim(0, x.shape[1])
    axs[1].set_ylim(0, 100)
    # plt.colorbar(orientation='horizontal')
    axs[2].plot(median, color="black", linestyle="--")
    axs[2].plot(p5, color="black", linestyle="--", alpha=0.2)
    axs[2].plot(p25, color="black", linestyle="--", alpha=0.5)
    axs[2].plot(p75, color="black", linestyle="--", alpha=0.5)
    axs[2].plot(p95, color="black", linestyle="--", alpha=0.2)
    axs[2].set_ylim(-0.05, 0.05)
    axs[2].set_xlim(0, x.shape[1])

    axs[3].plot(mean, color="C0")
    axs[3].fill_between(
        range(x.shape[1]), mean - std, mean + std, color="C0", alpha=0.2
    )
    axs[3].set_xlim(0, x.shape[1])

    # Weight each bin by its index (position) and number of elements
    bin_weights = (
        torch.arange(hists.shape[0]).unsqueeze(1) * hists
    )  # multiply each bin by its index
    weighted_sums = bin_weights.sum(dim=0)  # sum across bins for each channel

    text = (
        f"Most variable channels:\n{torch.argsort(std, descending=True)[:18].numpy()}\n\n"
        f"Most active channels:\n{torch.argsort(mean, descending=True)[:18].numpy()}\n\n"
        f"Most variable channels (percentiles):\n{torch.argsort(p95 - p5, descending=True)[:18].numpy()}\n\n"
        f"Most variable channels (hist):\n{torch.argsort(weighted_sums, descending=True)[:18].numpy()}"
    )
    fig.text(0.1, 0.9, text, fontsize=6, family="monospace")

    print(f"Most variable channels: {torch.argsort(std, descending=True)[:18].numpy()}")
    print(f"Most active channels: {torch.argsort(mean, descending=True)[:18].numpy()}")
    print(
        f"Most variable channels (percentiles): {torch.argsort(p95 - p5, descending=True)[:18].numpy()}"
    )
    print(
        f"Most variable channels (hist): {torch.argsort(weighted_sums, descending=True)[:18].numpy()}"
    )

    return fig, axs


for i in range(N_PAIRS):
    show_mat(emb_diff[i], add=0.005, log=True)
    plt.suptitle(
        f"Embedding diff - pair: {train.aa_variant.iloc[idxs[i * 2]]} vs {train.aa_variant.iloc[idxs[i * 2 + 1]]}"
    )
    # plt.show()
    fig, axs = plot_channel_wise_stats(emb_diff[i])
    plt.suptitle(
        f"Embedding diff - pair: {train.aa_variant.iloc[idxs[i * 2]]} vs {train.aa_variant.iloc[idxs[i * 2 + 1]]}"
    )
    # plt.show()

# --> What do I learn from this for my embeddings?
#  I originally thought that min-max normalizing of the embeddings might not be a good idea because of
emb

# ... reshape to comparing
# %%


nn.BatchNorm2d()
# %%
