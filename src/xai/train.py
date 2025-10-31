import os, sys

import hydra
import lovely_tensors as lt
import numpy as np
import pandas as pd
import torch
from lightning import fabric
from omegaconf import DictConfig, OmegaConf, open_dict

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from xai.callbacks import (
    LossLoggingCallback,
    ModelSummaryCallback,
    PrintCallback,
    RankValidationViaTournament,
    TimingCallback,
    TrainingHealthTracker,
)

# Lightning Fabric imports
from xai.constants import DATA_PATH, PROJECT_PATH, SRIRED_WT_SEQ
from xai.dataloading.base import (
    PairDatasetWrapper,
    PairSampler,
    PandasDataset,
    pair_collate,
    single_collate,
)
from xai.embedding.base import EmbedderWithCache
from xai.tool import clean, mutation
from xai.tool.h5 import H5EmbeddingStore
from xai.tool.hydra_utils import auto_adjust_config
from xai.tool.torch_utils import RankedLogger, get_device

log_rank_0 = RankedLogger(__name__, rank_zero_only=True)
lt.monkey_patch()


@hydra.main(
    config_path=os.path.join(PROJECT_PATH, "config"),
    config_name="train",
    version_base="1.3",
)
def main(cfg: DictConfig):
    auto_adjust_config(cfg)

    # Setting random seed
    fabric.seed_everything(cfg.get("seed", np.random.randint(0, int(1e12))))

    log_rank_0.info(
        f"... using config: \n{'-' * 60}\n{OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True)}\n{'-' * 60}"
    )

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
            model = hydra.utils.instantiate(cfg.embedder.model)
        else:
            model = None

        embedder = EmbedderWithCache(
            model=model, cache=embeddings_cache, device=get_device(["cpu"])
        )

    data = pd.read_csv(os.path.join(DATA_PATH, cfg.task.paths.data))
    data["aa_seq"] = data["aa_variant"].apply(
        lambda x: mutation.Variant.from_str(x).get_sequence(wildtype=SRIRED_WT_SEQ)
    )
    if cfg.task.get("remove_inactives", False):
        with open_dict(cfg):
            cfg.tags += ["no_inactives"]
        is_inactive = data.fitness_combined < -5
        log_rank_0.info(
            f"... removing {is_inactive.sum()} inactive sequences. {is_inactive.sum() / len(data):.2%}. Left: {len(data) - is_inactive.sum()}"
        )
        data = data[~is_inactive].reset_index(drop=True)

    train = data.query(cfg.task.train.query).copy()
    is_contrastive = cfg.task.get("contrastive", True)

    # Create dataset
    if cfg.debug:
        log_rank_0.warning("... creating sub-dataset for debugging")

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

    # ... set up training datasets
    if is_contrastive:
        train_data = PairDatasetWrapper(PandasDataset(train))
        train_sampler = PairSampler(idxs, shuffle=True, symmetric=cfg.task.symmetric)
        train_loader = torch.utils.data.DataLoader(
            train_data,
            batch_size=cfg.loader.train.batch_size,
            sampler=train_sampler,
            num_workers=cfg.loader.train.num_workers,
            collate_fn=lambda x: pair_collate(x, embedder),
            prefetch_factor=cfg.loader.train.prefetch_factor,
            persistent_workers=cfg.loader.train.persistent_workers,
        )
    else:
        train_data = PandasDataset(train)
        train_loader = torch.utils.data.DataLoader(
            train_data,
            batch_size=cfg.loader.train.batch_size,
            num_workers=cfg.loader.train.num_workers,
            collate_fn=lambda x: single_collate(x, embedder),
            shuffle=True,
        )
    log_rank_0.info(
        f"{'Train':16}|{len(train_loader):>2} batches, {train_loader.batch_size:>4} samples/batch | {is_contrastive=}"
    )

    # ... set up validation tasks
    val_idx, val_data, val_sampler, val_loaders = {}, {}, {}, {}
    for name, idx_fn in cfg.task.get("val", {}).items():
        if idx_fn is None:
            log_rank_0.warning(
                f"... skipping {name=} since index generating function is None."
            )
            continue
        val_idx[name] = hydra.utils.instantiate(idx_fn, data=data)
        val_subset = data.iloc[val_idx[name]]
        val_idx_subset = np.arange(len(val_subset))
        val_subset.reset_index(drop=False, inplace=True)

        if is_contrastive:
            val_data[name] = PairDatasetWrapper(PandasDataset(val_subset))
            val_sampler[name] = PairSampler(
                val_idx_subset, shuffle=False, symmetric=True
            )
            collate_fn = lambda x: pair_collate(x, embedder)
        else:
            val_data[name] = PandasDataset(val_subset)
            val_sampler[name] = None
            collate_fn = lambda x: single_collate(x, embedder)

        val_loaders[name] = torch.utils.data.DataLoader(
            val_data[name],
            batch_size=cfg.loader.val.batch_size,
            sampler=val_sampler[name],
            num_workers=cfg.loader.val.num_workers,
            collate_fn=collate_fn,
        )
        log_rank_0.info(
            f" {name:15}|{len(val_subset):>4} samples | {len(val_loaders[name]):>2} batches, {val_loaders[name].batch_size:>4} samples/batch | {is_contrastive=}"
        )

    # ... attempt getting a test batch of each loader for a quick check
    if cfg.get("debug", False):
        train_batch = next(iter(train_loader))
        log_rank_0.info("... successfully loaded a train batch")
        for name, loader in val_loaders.items():
            val_batch = next(iter(loader))
            log_rank_0.info(f"... successfully loaded a val batch for {name=}")

    # %% Set up training
    loggers = list(hydra.utils.instantiate(cfg.logger).values())

    callbacks = [
        PrintCallback(log_freq=1 if cfg.debug else 20),
        TimingCallback(log_freq=10 if cfg.debug else 500),
        ModelSummaryCallback(),
        LossLoggingCallback(),
        RankValidationViaTournament(
            val_loader_names=None,  # Process all validation datasets
            save_results=True,
        ),
    ]
    if cfg.get("debug", False):
        callbacks += [
            TrainingHealthTracker(
                log_freq=100,
                keep_cache=not loggers,
                filter_grads=lambda x: "_forward_module" in x,
                filter_weights=lambda x: "_forward_module" in x,
                filter_activations=lambda x, m: ("_forward_module" in x)
                and (
                    m.__name__
                    in ("Linear", "TransformerEncoderLayer", "Embedding", "Conv1d")
                ),
            )
        ]

    model = hydra.utils.instantiate(cfg.model)
    if cfg.get("compile", False):
        model = torch.compile(model)
    try:
        optimizer = hydra.utils.call(cfg.optimizer, model.parameters())
    except Exception:
        optimizer = hydra.utils.call(cfg.optimizer, model)
    scheduler = hydra.utils.call(cfg.scheduler, optimizer)
    log_rank_0.info(f"Using trainer: {cfg.trainer._target_}")
    trainer = hydra.utils.instantiate(
        cfg.trainer,
        accelerator="auto",
        callbacks=callbacks,
        loggers=loggers,
        _convert_="object",
    )
    log_rank_0.info("... setting up trainer ...")
    trainer.setup(model, optimizer, scheduler, cfg)

    # %% Fit
    log_rank_0.info("... fitting ...")
    trainer.fit(train_loader=train_loader, val_loaders=val_loaders)


# %% Main loop
if __name__ == "__main__":
    if clean.is_ipython():
        # For debugging in an interactive session
        clean.clean()
        from xai.tool.hydra_utils import build_hydra_config

        cfg = build_hydra_config(
            overrides=[
                "experiment=05_linear_baseline",
                "task=extrapolate_from_doubles",
            ]
        )
        auto_adjust_config(cfg, debug=True)
    else:
        main()
