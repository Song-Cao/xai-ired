import os
import subprocess
import sys
from collections.abc import Sequence

import torch
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import OmegaConf, open_dict

from xai.constants import PROJECT_PATH
from xai.tool.clean import is_ipython


def build_hydra_config(
    config_dir_path: str = os.path.join(PROJECT_PATH, "config"),
    config_name: str = "train",
    overrides: Sequence[str] = None,
):
    """
    Build Hydra config using absolute paths with optional overrides

    Args:
        config_dir_path: Path to config directory (will be converted to absolute)
        config_name: Name of the config file (without .yaml extension)
        overrides: List of override strings (e.g., ["model.lr=0.001", "data.batch_size=32"])

    Returns:
        OmegaConf config object
    """
    if overrides is None:
        overrides = []

    # Convert to absolute path
    config_dir = os.path.realpath(config_dir_path)
    assert os.path.exists(config_dir), f"Config directory does not exist: {config_dir}"
    assert os.path.isdir(config_dir), (
        f"Config directory is not a directory: {config_dir}"
    )

    # Use latest stable version_base
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(config_name=config_name, overrides=overrides)
        return cfg


def git_commit_resolver():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError:
        return "unknown"


# Register the resolvers
OmegaConf.register_new_resolver("git_commit", git_commit_resolver)


# ... to edit the config
def auto_adjust_config(cfg, debug: bool = False):
    with open_dict(cfg):
        if cfg.get("debug", debug):
            logger.warning("Running in debug mode.")
            for loader in cfg.loader.values():
                loader.num_workers = 0
                loader.prefetch_factor = None
                loader.persistent_workers = False
            cfg.debug = True

        # ... handle overfitting case with a tag
        if cfg.trainer.get("limit_train_batches", None) not in (None, float("inf")):
            logger.info("Running in overfit mode.")
            if "overfit" not in cfg.tags:
                cfg.tags += ["overfit"]
        else:
            cfg.trainer.limit_train_batches = float("inf")

        # ... handling notebook mode
        if is_ipython():
            logger.info("Running in notebook mode.")
            cfg.compile = False
            if "notebook" not in cfg.tags:
                cfg.tags += ["notebook"]

        # ... handling training on mac OS
        if sys.platform == "darwin":
            logger.info("Training on mac OS.")
            # Check current start method
            try:
                current_method = torch.multiprocessing.get_start_method()
                if current_method != "fork":
                    torch.multiprocessing.set_start_method("fork", force=True)
                    logger.info(
                        f"Changed multiprocessing start method from '{current_method}' to 'fork'"
                    )
                else:
                    logger.info("Multiprocessing start method already set to 'fork'")
            except RuntimeError as e:
                logger.warning(f"Could not set multiprocessing start method: {e}")

            for loader in cfg.loader.values():
                loader.num_workers = 0
                loader.pin_memory = False
                loader.prefetch_factor = None
                loader.persistent_workers = False
