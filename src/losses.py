"""Loss functions for binary semantic foreground segmentation.

Supports:
- bce        : Standard Binary Cross-Entropy
- dice       : Soft Dice Loss (1 - soft_dice_coef)
- bce_dice   : 0.5 * BCE + 0.5 * Soft Dice Loss
- focal_dice : 0.5 * Binary Focal Cross-Entropy (gamma=2.0) + 0.5 * Soft Dice Loss
"""

import sys
from pathlib import Path
from typing import Callable

import keras
import tensorflow as tf

# Allow running both as `python -m src.losses` and `python src/losses.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import soft_dice_coef

_BCE = keras.losses.BinaryCrossentropy(from_logits=False)
_FOCAL = keras.losses.BinaryFocalCrossentropy(gamma=2.0, from_logits=False)


@keras.saving.register_keras_serializable(package="dsb2018")
def bce_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Standard pixel-wise Binary Cross-Entropy loss."""
    return tf.reduce_mean(_BCE(tf.cast(y_true, tf.float32), tf.cast(y_pred, tf.float32)))


@keras.saving.register_keras_serializable(package="dsb2018")
def dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Differentiable Soft Dice loss."""
    return 1.0 - soft_dice_coef(y_true, y_pred)


@keras.saving.register_keras_serializable(package="dsb2018")
def bce_dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Balanced combination of Binary Cross-Entropy and Soft Dice loss."""
    return 0.5 * bce_loss(y_true, y_pred) + 0.5 * dice_loss(y_true, y_pred)


@keras.saving.register_keras_serializable(package="dsb2018")
def focal_dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Combination of Binary Focal Cross-Entropy (gamma=2.0) and Soft Dice loss."""
    focal = tf.reduce_mean(_FOCAL(tf.cast(y_true, tf.float32), tf.cast(y_pred, tf.float32)))
    return 0.5 * focal + 0.5 * dice_loss(y_true, y_pred)


LOSS_REGISTRY: dict[str, Callable[[tf.Tensor, tf.Tensor], tf.Tensor]] = {
    "bce": bce_loss,
    "dice": dice_loss,
    "bce_dice": bce_dice_loss,
    "focal_dice": focal_dice_loss,
}


def get_loss(name: str) -> Callable[[tf.Tensor, tf.Tensor], tf.Tensor]:
    """Retrieve a registered segmentation loss function by name."""
    key = name.strip().lower()
    if key not in LOSS_REGISTRY:
        raise ValueError(f"Unknown loss '{name}'. Available: {list(LOSS_REGISTRY.keys())}")
    return LOSS_REGISTRY[key]


def _run_unit_tests() -> None:
    """Verify all loss functions return finite scalar values with expected ordering."""
    y_true = tf.constant([[[[1.0], [1.0]], [[0.0], [0.0]]]], dtype=tf.float32)
    y_good = tf.constant([[[[0.95], [0.90]], [[0.05], [0.05]]]], dtype=tf.float32)
    y_bad = tf.constant([[[[0.10], [0.10]], [[0.90], [0.90]]]], dtype=tf.float32)

    for name in LOSS_REGISTRY:
        fn = get_loss(name)
        l_good = float(fn(y_true, y_good).numpy())
        l_bad = float(fn(y_true, y_bad).numpy())
        assert l_good < l_bad, f"{name}: expected good < bad, got {l_good} vs {l_bad}"
        print(f"  {name:<12} -> good={l_good:.4f}, bad={l_bad:.4f}")
    print("losses.py unit tests passed!")


if __name__ == "__main__":
    _run_unit_tests()
