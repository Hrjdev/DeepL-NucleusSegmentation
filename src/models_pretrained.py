"""Pretrained CNN encoders within a shared U-Net segmentation framework.

Supports three ImageNet-pretrained encoders (encoder-only pretrained, decoder
randomly initialized from scratch):
- ResNet50
- MobileNetV2 (uses final 'out_relu' 8x8x1280 bottleneck)
- DenseNet121

Provides:
- build_pretrained_unet(backbone_name, encoder_trainable=False, ...)
- unfreeze_top_encoder_blocks(model, backbone_name, unfreeze_ratio=0.3, keep_bn_frozen=True)
"""

import sys
from pathlib import Path
from typing import Any

import keras
import numpy as np
from keras import layers

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models_scratch import conv_block

PRETRAINED_BACKBONES: dict[str, dict[str, Any]] = {
    "ResNet50": {
        "builder": keras.applications.ResNet50,
        "skips": [
            "conv1_relu",        # 128x128
            "conv2_block3_out",  # 64x64
            "conv3_block4_out",  # 32x32
            "conv4_block6_out",  # 16x16
        ],
        "bottleneck": "conv5_block3_out",  # 8x8
    },
    "MobileNetV2": {
        "builder": keras.applications.MobileNetV2,
        "skips": [
            "block_1_expand_relu",   # 128x128
            "block_3_expand_relu",   # 64x64
            "block_6_expand_relu",   # 32x32
            "block_13_expand_relu",  # 16x16
        ],
        "bottleneck": "out_relu",  # 8x8 (final 1280-ch encoder output)
    },
    "DenseNet121": {
        "builder": keras.applications.DenseNet121,
        "skips": [
            "conv1_relu",  # 128x128
            "pool2_relu",  # 64x64
            "pool3_relu",  # 32x32
            "pool4_relu",  # 16x16
        ],
        "bottleneck": "relu",  # 8x8
    },
}


def get_encoder_layer_name(backbone_name: str) -> str:
    """Return canonical sub-model name for the pretrained encoder."""
    return f"{backbone_name.lower()}_encoder"


def build_pretrained_unet(
    backbone_name: str,
    input_shape: tuple[int, int, int] = (256, 256, 3),
    weights: str | None = "imagenet",
    encoder_trainable: bool = False,
    decoder_filters: tuple[int, int, int, int] = (256, 128, 64, 32),
    bottleneck_channels: int = 512,
    dropout_rate: float = 0.1,
) -> keras.Model:
    """Build a U-Net with an ImageNet-pretrained encoder and shared scratch decoder."""
    if backbone_name not in PRETRAINED_BACKBONES:
        raise ValueError(
            f"Unsupported backbone '{backbone_name}'. Choose from {list(PRETRAINED_BACKBONES.keys())}."
        )

    spec = PRETRAINED_BACKBONES[backbone_name]
    base = spec["builder"](include_top=False, weights=weights, input_shape=input_shape)

    skip_outputs = [base.get_layer(name).output for name in spec["skips"]]
    bottleneck_output = base.get_layer(spec["bottleneck"]).output

    encoder = keras.Model(
        inputs=base.input,
        outputs=[*skip_outputs, bottleneck_output],
        name=get_encoder_layer_name(backbone_name),
    )
    encoder.trainable = encoder_trainable

    inputs = keras.Input(shape=input_shape, name="image_input")
    features = encoder(inputs)
    s1, s2, s3, s4, x = features  # 128, 64, 32, 16, 8

    # Common bottleneck projection so all 3 backbones feed an identical decoder
    x = layers.Conv2D(
        bottleneck_channels,
        kernel_size=1,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name="bridge_conv",
    )(x)
    x = layers.BatchNormalization(momentum=0.9, name="bridge_bn")(x)
    x = layers.ReLU(name="bridge_relu")(x)
    if dropout_rate > 0.0:
        x = layers.SpatialDropout2D(dropout_rate, name="bridge_dropout")(x)

    # Decoder stages: 8->16->32->64->128 with encoder skip connections
    skips_top_down = [s4, s3, s2, s1]
    for idx, (filters, skip) in enumerate(zip(decoder_filters, skips_top_down), start=1):
        x = layers.Conv2DTranspose(
            filters,
            kernel_size=2,
            strides=2,
            padding="same",
            name=f"dec{idx}_up",
        )(x)
        x = layers.Concatenate(name=f"dec{idx}_concat")([x, skip])
        x = conv_block(x, filters, name_prefix=f"dec{idx}")

    # Final upsample stage: 128->256
    final_filters = decoder_filters[-1]
    x = layers.Conv2DTranspose(
        final_filters,
        kernel_size=2,
        strides=2,
        padding="same",
        name="dec_final_up",
    )(x)
    x = conv_block(x, final_filters, name_prefix="dec_final")

    outputs = layers.Conv2D(
        1,
        kernel_size=1,
        activation="sigmoid",
        name="mask_output",
    )(x)

    return keras.Model(
        inputs=inputs,
        outputs=outputs,
        name=f"{backbone_name.lower()}_unet",
    )


def unfreeze_top_encoder_blocks(
    model: keras.Model,
    backbone_name: str,
    unfreeze_ratio: float = 0.30,
    keep_bn_frozen: bool = True,
) -> dict[str, int]:
    """Selectively unfreeze the top portion of the pretrained encoder for Stage 2 fine-tuning.

    Keeps all BatchNormalization layers frozen when keep_bn_frozen=True to preserve
    pretrained running statistics on small batch sizes and small datasets.
    """
    encoder = model.get_layer(get_encoder_layer_name(backbone_name))
    # Setting encoder.trainable=True propagates recursively in Keras 3; re-freeze early/BN layers after.
    encoder.trainable = True

    total_layers = len(encoder.layers)
    cutoff = int(total_layers * (1.0 - unfreeze_ratio))

    unfrozen_layers = 0
    frozen_bn_layers = 0
    for idx, layer in enumerate(encoder.layers):
        if idx < cutoff:
            layer.trainable = False
        elif keep_bn_frozen and isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
            frozen_bn_layers += 1
        else:
            layer.trainable = True
            unfrozen_layers += 1

    trainable_params = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    non_trainable_params = int(sum(int(np.prod(w.shape)) for w in model.non_trainable_weights))

    return {
        "total_encoder_layers": total_layers,
        "cutoff_index": cutoff,
        "unfrozen_encoder_layers": unfrozen_layers,
        "frozen_bn_in_top": frozen_bn_layers,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
    }


def _run_smoke_test() -> None:
    """Verify forward/backward pass, Stage 1->Stage 2 unfreeze, and .keras reload."""
    import tempfile
    import tensorflow as tf
    from src.dataset import build_tf_dataset
    from src.losses import get_loss
    from src.metrics import dice_metric, iou_metric

    print("=== Pretrained U-Net Smoke Test (Forward + Backward + Unfreeze) ===")
    for backbone in PRETRAINED_BACKBONES:
        ds = build_tf_dataset(
            split="train",
            backbone_or_mode=backbone,
            aug_mode="geometric",
            batch_size=4,
            limit=4,
        )
        x_batch, y_batch = next(iter(ds))

        # Stage 1: Frozen encoder
        model = build_pretrained_unet(backbone, encoder_trainable=False)
        trainable_s1 = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
        non_trainable_s1 = int(sum(int(np.prod(w.shape)) for w in model.non_trainable_weights))

        model.compile(
            optimizer=keras.optimizers.Adam(1e-3),
            loss=get_loss("bce_dice"),
            metrics=[dice_metric, iou_metric],
        )
        hist_s1 = model.fit(x_batch, y_batch, batch_size=4, epochs=1, verbose=0)
        loss_s1 = float(hist_s1.history["loss"][0])
        assert np.isfinite(loss_s1), f"{backbone} Stage 1 produced non-finite loss!"

        # Test saving Stage 1 checkpoint and reloading for Stage 2 fine-tuning
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / f"{backbone}_s1.keras"
            model.save(ckpt_path)
            reloaded = keras.models.load_model(ckpt_path)

            uf_stats = unfreeze_top_encoder_blocks(
                reloaded, backbone_name=backbone, unfreeze_ratio=0.30, keep_bn_frozen=True
            )
            reloaded.compile(
                optimizer=keras.optimizers.Adam(1e-4),
                loss=get_loss("bce_dice"),
                metrics=[dice_metric, iou_metric],
            )
            hist_s2 = reloaded.fit(x_batch, y_batch, batch_size=4, epochs=1, verbose=0)
            loss_s2 = float(hist_s2.history["loss"][0])
            assert np.isfinite(loss_s2), f"{backbone} Stage 2 produced non-finite loss!"

        print(
            f"  {model.name:<18} | total={model.count_params():>10,} | "
            f"S1 trainable={trainable_s1:>9,} (non_tr={non_trainable_s1:>10,}) loss={loss_s1:.4f} | "
            f"S2 trainable={uf_stats['trainable_params']:>10,} (unfrozen={uf_stats['unfrozen_encoder_layers']}, "
            f"frozen_BN={uf_stats['frozen_bn_in_top']}) loss={loss_s2:.4f}"
        )


if __name__ == "__main__":
    _run_smoke_test()
