"""Shared utilities for config loading, path resolution, and reproducibility."""

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def get_project_root() -> Path:
    """Resolve the repository root containing configs/config.yaml."""
    cwd = Path.cwd().resolve()
    for candidate in [cwd, *cwd.parents]:
        if (candidate / "configs" / "config.yaml").exists():
            return candidate
    return Path(__file__).resolve().parent.parent


def load_config(project_root: Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from configs/config.yaml."""
    root = project_root or get_project_root()
    with open(root / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_global_seed(seed: int = 42) -> None:
    """Set Python, NumPy, and TensorFlow random seeds deterministically."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
