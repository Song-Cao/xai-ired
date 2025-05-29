import os
import subprocess
from collections.abc import Sequence

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from xai.constants import PROJECT_PATH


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
