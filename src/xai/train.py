import os

import hydra
import lovely_tensors as lt
import numpy as np
import pandas as pd
import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf, open_dict

from xai.callbacks import (
    LossLoggingCallback,
    ModelSummaryCallback,
    PrintCallback,
    TimingCallback,
    TrainingHealthTracker,
)

# Lightning Fabric imports
from xai.constants import DATA_PATH, PROJECT_PATH, SRIRED_WT_SEQ
from xai.dataloading.base import (
    DeterministicPairSampler,
    PairDatasetWrapper,
    PairSampler,
    PandasDataset,
    pair_collate,
)
from xai.embedding.base import EmbedderWithCache
from xai.tool import clean, mutation
from xai.tool.h5 import H5EmbeddingStore
from xai.tool.hydra_utils import auto_adjust_config
from xai.tool.torch_utils import get_device

lt.monkey_patch()

if clean.is_ipython():
    # For debugging in an interactive session
    clean.clean()
    from xai.tool.hydra_utils import build_hydra_config

    cfg = build_hydra_config(
        overrides=[
            "experiment=03_dyab_style_baseline",
            "task=extrapolate_from_doubles",
            "model=dyab",
        ]
    )
    auto_adjust_config(cfg, debug=True)


@hydra.main(
    config_path=os.path.join(PROJECT_PATH, "config"),
    config_name="train",
    version_base="1.3",
)
def main(cfg: DictConfig):
    auto_adjust_config(cfg)

    logger.info(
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
    if cfg.task.get("remove_inactives", False):
        with open_dict(cfg):
            cfg.tags += ["no_inactives"]
        is_inactive = data.fitness_combined < -5
        logger.info(
            f"... removing {is_inactive.sum()} inactive sequences. {is_inactive.sum() / len(data):.2%}. Left: {len(data) - is_inactive.sum()}"
        )
        data = data[~is_inactive].reset_index(drop=True)
    train = data.query(" & ".join(map(lambda x: f"({x})", cfg.task.split.train))).copy()
    val = data.query(" & ".join(map(lambda x: f"({x})", cfg.task.split.val))).copy()

    # Create dataset
    if cfg.debug:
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
    val_dataset = PandasDataset(data)
    train_pairs_dataset = PairDatasetWrapper(train_dataset)
    val_pairs_dataset = PairDatasetWrapper(val_dataset)

    pair_sampler = PairSampler(idxs, shuffle=True, symmetric=cfg.task.symmetric)
    _WT_IDX = train.query("aa_variant == 'WT'").index[0]
    _T241A_IDX = train.query("aa_variant == 'T241A'").index[0]
    val_sampler = DeterministicPairSampler(
        np.array([[si, i] for i in val.index.values for si in [_WT_IDX, _T241A_IDX]])
    )

    pair_loader = torch.utils.data.DataLoader(
        train_pairs_dataset,
        batch_size=cfg.loader.train.batch_size,
        sampler=pair_sampler,
        num_workers=cfg.loader.train.num_workers,
        collate_fn=lambda x: pair_collate(x, embedder),
        prefetch_factor=cfg.loader.train.prefetch_factor,
        persistent_workers=cfg.loader.train.persistent_workers,
    )
    val_loader = torch.utils.data.DataLoader(
        val_pairs_dataset,
        batch_size=cfg.loader.val.batch_size,
        sampler=val_sampler,
        num_workers=cfg.loader.val.num_workers,
        collate_fn=lambda x: pair_collate(x, embedder),
    )
    # ... attempt getting a test batch of each loader for a quick check
    train_batch = next(iter(pair_loader))
    val_batch = next(iter(val_loader))

    # %% Set up training
    loggers = list(hydra.utils.instantiate(cfg.logger).values())

    callbacks = [
        PrintCallback(log_freq=1 if cfg.debug else 20),
        TimingCallback(log_freq=5 if cfg.debug else 500),
        ModelSummaryCallback(),
        LossLoggingCallback(),
    ]
    if cfg.get("debug", False):
        callbacks += [
            TrainingHealthTracker(
                log_freq=50,
                keep_cache=True if cfg.get("debug", False) or not loggers else False,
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
    trainer = hydra.utils.instantiate(
        cfg.trainer,
        accelerator="auto",
        callbacks=callbacks,
        loggers=loggers,
        _convert_="object",
    )
    print("... setting up trainer ...")
    trainer.setup(model, optimizer, scheduler, cfg)
    print("... fitting ...")
    trainer.fit(train_loader=pair_loader, val_loaders={"WT_T241A": val_loader})


if __name__ == "__main__":
    main()

# %%
