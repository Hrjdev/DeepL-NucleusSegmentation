"""Segmentation metrics for binary cell nucleus foreground segmentation.

All custom metrics are Keras-serializable so saved .keras checkpoints load
without extra custom_objects arguments.
"""

import keras
import tensorflow as tf

EPSILON = 1e-7


@keras.saving.register_keras_serializable(package="dsb2018")
def soft_dice_coef(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Compute differentiable per-image mean Dice coefficient on probabilities."""
    y_true_f = tf.cast(y_true, tf.float32)
    y_pred_f = tf.cast(y_pred, tf.float32)

    intersection = tf.reduce_sum(y_true_f * y_pred_f, axis=(1, 2, 3))
    denom = tf.reduce_sum(y_true_f, axis=(1, 2, 3)) + tf.reduce_sum(y_pred_f, axis=(1, 2, 3))
    dice_per_image = (2.0 * intersection + EPSILON) / (denom + EPSILON)
    return tf.reduce_mean(dice_per_image)


@keras.saving.register_keras_serializable(package="dsb2018")
def dice_metric(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Compute thresholded (0.5) per-image mean Dice score."""
    y_true_b = tf.cast(tf.cast(y_true, tf.float32) >= 0.5, tf.float32)
    y_pred_b = tf.cast(tf.cast(y_pred, tf.float32) >= 0.5, tf.float32)

    intersection = tf.reduce_sum(y_true_b * y_pred_b, axis=(1, 2, 3))
    denom = tf.reduce_sum(y_true_b, axis=(1, 2, 3)) + tf.reduce_sum(y_pred_b, axis=(1, 2, 3))
    dice_per_image = (2.0 * intersection + EPSILON) / (denom + EPSILON)
    return tf.reduce_mean(dice_per_image)


@keras.saving.register_keras_serializable(package="dsb2018")
def iou_metric(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Compute thresholded (0.5) per-image mean Intersection over Union (IoU)."""
    y_true_b = tf.cast(tf.cast(y_true, tf.float32) >= 0.5, tf.float32)
    y_pred_b = tf.cast(tf.cast(y_pred, tf.float32) >= 0.5, tf.float32)

    intersection = tf.reduce_sum(y_true_b * y_pred_b, axis=(1, 2, 3))
    union = (
        tf.reduce_sum(y_true_b, axis=(1, 2, 3))
        + tf.reduce_sum(y_pred_b, axis=(1, 2, 3))
        - intersection
    )
    iou_per_image = (intersection + EPSILON) / (union + EPSILON)
    return tf.reduce_mean(iou_per_image)


def _run_unit_tests() -> None:
    """Sanity-check Dice and IoU on identical and disjoint synthetic masks."""
    y_a = tf.constant(
        [[[[1.0], [1.0]], [[0.0], [0.0]]]],
        dtype=tf.float32,
    )
    y_disjoint = tf.constant(
        [[[[0.0], [0.0]], [[1.0], [1.0]]]],
        dtype=tf.float32,
    )

    d_same = float(dice_metric(y_a, y_a).numpy())
    i_same = float(iou_metric(y_a, y_a).numpy())
    d_diff = float(dice_metric(y_a, y_disjoint).numpy())
    i_diff = float(iou_metric(y_a, y_disjoint).numpy())

    assert abs(d_same - 1.0) < 1e-5, f"Expected Dice=1.0, got {d_same}"
    assert abs(i_same - 1.0) < 1e-5, f"Expected IoU=1.0, got {i_same}"
    assert d_diff < 1e-5, f"Expected Dice~0.0, got {d_diff}"
    assert i_diff < 1e-5, f"Expected IoU~0.0, got {i_diff}"

    print(f"metrics.py unit tests passed! Identical=(Dice={d_same:.4f}, IoU={i_same:.4f}), "
          f"Disjoint=(Dice={d_diff:.6f}, IoU={i_diff:.6f})")


if __name__ == "__main__":
    _run_unit_tests()
