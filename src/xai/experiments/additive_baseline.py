# %% Imports
import os
from collections import defaultdict

import lovely_tensors as lt
import numpy as np
import pandas as pd
import torch
from loguru import logger
from omegaconf import OmegaConf

from xai.constants import DATA_PATH, SRIRED_WT_SEQ
from xai.dataloading.base import PairDatasetWrapper, PairSampler, PandasDataset
from xai.model.baseline import AdditiveBaseline
from xai.tool import clean, mutation
from xai.tool import nested_dict as nd
from xai.tool.hydra_utils import build_hydra_config

lt.monkey_patch()
clean.clean()

# %% Settings
cfg = build_hydra_config(
    overrides=[
        "experiment=01_additive_baseline",
        "task=extrapolate_from_singles",
    ]
)
logger.info(f"... using config: \n{'-' * 60}\n{OmegaConf.to_yaml(cfg)}\n{'-' * 60}")


def pair_collate(
    batch: list[tuple[pd.Series, pd.Series]],
    embedder: "EmbedderWithCache",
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
        data["fitness"].append(pair[1].fitness_combined - pair[0].fitness_combined)
        data["std"].append(
            np.sqrt(pair[0].std_combined ** 2 + pair[1].std_combined ** 2)
        )

    # Tensors
    data_tensors = {
        "fitness": torch.tensor(np.stack(data["fitness"]), dtype=torch.float32),
        "std": torch.tensor(np.stack(data["std"]), dtype=torch.float32),
    }
    # ... get embeddings
    if embedder is not None:
        embeddings = embedder.embed(meta["seq"])
        N, L, C = embeddings.shape
        embeddings = embeddings.view(N // 2, 2, L, C).diff(dim=1).squeeze(1)
        data_tensors["embedding"] = embeddings

    # Metadata
    meta = nd.map_values(meta, lambda x: np.asarray(x))

    return {"data": data_tensors, "meta": meta}


# %% Load data for training and eval (TODO: Wrap into a 'load_problem' function)
data = pd.read_csv(os.path.join(DATA_PATH, cfg.task.paths.data))
data["aa_seq"] = data["aa_variant"].apply(
    lambda x: mutation.Variant.from_str(x).get_sequence(wildtype=SRIRED_WT_SEQ)
)
train = data.query(" & ".join(map(lambda x: f"({x})", cfg.task.split.train))).copy()
val = data.query(" & ".join(map(lambda x: f"({x})", cfg.task.split.val))).copy()

# %%
idxs = train.index.values
train_dataset = PandasDataset(train)
train_pairs_dataset = PairDatasetWrapper(train_dataset)
pair_sampler = PairSampler(idxs, shuffle=True)
pair_loader = torch.utils.data.DataLoader(
    train_pairs_dataset,
    batch_size=cfg.loader.train.batch_size,
    sampler=pair_sampler,
    num_workers=cfg.loader.train.num_workers,
    collate_fn=lambda x: pair_collate(x, None),
    prefetch_factor=cfg.loader.train.prefetch_factor,
    persistent_workers=cfg.loader.train.persistent_workers,
)
logger.info(f"... loaded {len(idxs)} sequences, {len(pair_sampler)} pairs")


# %% Additive Baseline exploration
model = AdditiveBaseline(train)
print(
    "Predicted fitness for WT, S68P, P203Q, T241A, H244Y: ",
    model.forward_pair("WT", "S68P,P203Q,T241A,H244Y"),
)

# ... evaluate validation:
pred_fitness = []
pred_std = []
true_fitness = []
for idx, row in val.iterrows():
    var0 = "WT"
    var1 = row.aa_variant
    score, std = model.forward_pair(var0, var1)
    pred_fitness.append(score)
    pred_std.append(std)
    true_fitness.append(row.fitness_combined)
pred_fitness = np.array(pred_fitness)
pred_std = np.array(pred_std)
true_fitness = np.array(true_fitness)
is_nan = np.isnan(pred_std)

import matplotlib.pyplot as plt

# Plot true vs predicted fitness, colored by std (color 'nan' std as the highest available color)
plt.figure(figsize=(10, 6))
plt.scatter(true_fitness[is_nan], pred_fitness[is_nan], color="gray", alpha=0.1)
plt.scatter(
    true_fitness[~is_nan], pred_fitness[~is_nan], c=pred_std[~is_nan], cmap="viridis"
)
plt.colorbar(label="Standard Deviation")
plt.xlabel("True Fitness")
plt.ylabel("Predicted Fitness")
plt.title("True vs Predicted Fitness")
plt.xlim(-3, 4)
plt.ylim(-3, 4)
plt.show()
plt.figure(figsize=(10, 6))
plt.scatter(true_fitness[is_nan], pred_fitness[is_nan], color="gray", alpha=0.1)
plt.scatter(
    true_fitness[~is_nan], pred_fitness[~is_nan], c=pred_std[~is_nan], cmap="viridis"
)
plt.colorbar(label="Standard Deviation")
plt.xlabel("True Fitness")
plt.ylabel("Predicted Fitness")
plt.title("True vs Predicted Fitness")
plt.show()
# Create dataframe of top X mutations with true, predicted and std values
top_mutations = np.argsort(pred_fitness)[::-1][:20]
top_df = pd.DataFrame(
    {
        "mutation": [val.iloc[idx].aa_variant for idx in top_mutations],
        "true_fitness": [true_fitness[idx] for idx in top_mutations],
        "predicted_fitness": [pred_fitness[idx] for idx in top_mutations],
        "std": [pred_std[idx] for idx in top_mutations],
    }
).round(2)
print("Top X predicted mutations:")
print(top_df)

# ... same for the top X true mutations
top_mutations = np.argsort(true_fitness)[::-1][:20]
top_df = pd.DataFrame(
    {
        "mutation": [val.iloc[idx].aa_variant for idx in top_mutations],
        "true_fitness": [true_fitness[idx] for idx in top_mutations],
        "predicted_fitness": [pred_fitness[idx] for idx in top_mutations],
        "std": [pred_std[idx] for idx in top_mutations],
    }
).round(2)
print("Top X true mutations:")
print(top_df)

# %%
