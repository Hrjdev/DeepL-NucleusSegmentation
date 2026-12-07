"""Verify skip-connection layer names and preprocess_input behavior for pretrained encoders.

Run this script on Colab Pro (or locally with internet on first run) to confirm
exact layer names and output shapes in TF 2.21 / Keras 3.13 before building
src/models_pretrained.py.
"""

import keras
import numpy as np
import tensorflow as tf


BACKBONE_SPECS = {
    "ResNet50": {
        "builder": keras.applications.ResNet50,
        "preprocess": keras.applications.resnet50.preprocess_input,
        "expected_skips": [
            "conv1_relu",        # 128x128
            "conv2_block3_out",  # 64x64
            "conv3_block4_out",  # 32x32
            "conv4_block6_out",  # 16x16
            "conv5_block3_out",  # 8x8 (bottleneck)
        ],
    },
    "MobileNetV2": {
        "builder": keras.applications.MobileNetV2,
        "preprocess": keras.applications.mobilenet_v2.preprocess_input,
        "expected_skips": [
            "block_1_expand_relu",   # 128x128
            "block_3_expand_relu",   # 64x64
            "block_6_expand_relu",   # 32x32
            "block_13_expand_relu",  # 16x16
            "out_relu",              # 8x8 (final encoder bottleneck, 1280 ch)
        ],
    },
    "DenseNet121": {
        "builder": keras.applications.DenseNet121,
        "preprocess": keras.applications.densenet.preprocess_input,
        "expected_skips": [
            "conv1_relu",  # 128x128 (or conv1/relu depending on Keras version)
            "pool2_relu",  # 64x64
            "pool3_relu",  # 32x32
            "pool4_relu",  # 16x16
            "relu",        # 8x8 (bottleneck)
        ],
    },
}


def inspect_backbone(name: str, input_shape: tuple[int, int, int] = (256, 256, 3)) -> None:
    """Instantiate a backbone, verify skip layers, and inspect preprocess_input range."""
    spec = BACKBONE_SPECS[name]
    print("\n" + "=" * 60)
    print(f"Backbone: {name} | TF={tf.__version__} | Keras={keras.__version__}")
    print("=" * 60)

    # Check preprocess_input on raw [0, 255] float32 input
    dummy_raw = np.array([[[[0.0, 0.0, 0.0], [127.5, 127.5, 127.5], [255.0, 255.0, 255.0]]]], dtype=np.float32)
    preprocessed = spec["preprocess"](dummy_raw.copy())
    print(f"preprocess_input([0..255]) range: min={preprocessed.min():.3f}, max={preprocessed.max():.3f}")

    encoder = spec["builder"](include_top=False, weights="imagenet", input_shape=input_shape)
    print(f"Total params: {encoder.count_params():,}")

    # Verify expected skip names
    layer_names = {layer.name for layer in encoder.layers}
    print("Expected skip layers check:")
    for lname in spec["expected_skips"]:
        if lname in layer_names:
            out_shape = encoder.get_layer(lname).output.shape
            print(f"  [OK] {lname:<22} -> {out_shape}")
        else:
            print(f"  [MISSING] {lname:<22} -> searching candidates...")

    # Also auto-list last layer at each spatial scale (128, 64, 32, 16, 8)
    last_at_scale: dict[int, tuple[str, tuple]] = {}
    for layer in encoder.layers:
        shape = layer.output.shape
        if len(shape) == 4 and shape[1] in (128, 64, 32, 16, 8):
            last_at_scale[shape[1]] = (layer.name, tuple(shape))

    print("Last layer observed at each spatial scale:")
    for scale in (128, 64, 32, 16, 8):
        if scale in last_at_scale:
            lname, shape = last_at_scale[scale]
            print(f"  scale {scale:>3}: {lname:<25} {shape}")


def main() -> None:
    for name in BACKBONE_SPECS:
        inspect_backbone(name)


if __name__ == "__main__":
    main()
