"""From-scratch CNN segmentation baselines for Topic #12 comparison.

Implements two architectures with identical depth and filter schedules
([32, 64, 128, 256] + 512 bottleneck) to isolate the impact of skip connections:
1. Simple Convolutional Encoder-Decoder (no skip connections)
2. Basic U-Net (with encoder-to-decoder skip connections)
"""

import keras
from keras import layers


def conv_block(x: keras.KerasTensor, filters: int, name_prefix: str) -> keras.KerasTensor:
    """Two 3x3 Conv-BatchNorm-ReLU layers with 'same' padding."""
    for i in (1, 2):
        x = layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
            name=f"{name_prefix}_conv{i}",
        )(x)
        x = layers.BatchNormalization(momentum=0.9, name=f"{name_prefix}_bn{i}")(x)
        x = layers.ReLU(name=f"{name_prefix}_relu{i}")(x)
    return x


_conv_block = conv_block


def _build_segmentation_cnn(
    input_shape: tuple[int, int, int] = (256, 256, 3),
    base_filters: int = 32,
    use_skip_connections: bool = True,
    dropout_rate: float = 0.1,
    model_name: str = "basic_unet",
) -> keras.Model:
    """Build either a Simple Encoder-Decoder or a Basic U-Net from scratch."""
    inputs = keras.Input(shape=input_shape, name="image_input")
    filter_schedule = [base_filters * (2**i) for i in range(4)]  # [32, 64, 128, 256]

    # Encoder
    x = inputs
    skips: list[keras.KerasTensor] = []
    for idx, filters in enumerate(filter_schedule, start=1):
        x = _conv_block(x, filters, name_prefix=f"enc{idx}")
        skips.append(x)
        x = layers.MaxPooling2D(pool_size=2, name=f"enc{idx}_pool")(x)

    # Bottleneck
    x = _conv_block(x, base_filters * 16, name_prefix="bottleneck")
    if dropout_rate > 0.0:
        x = layers.SpatialDropout2D(dropout_rate, name="bottleneck_dropout")(x)

    # Decoder
    for idx, (filters, skip) in enumerate(
        zip(reversed(filter_schedule), reversed(skips)), start=1
    ):
        x = layers.Conv2DTranspose(
            filters,
            kernel_size=2,
            strides=2,
            padding="same",
            name=f"dec{idx}_up",
        )(x)
        if use_skip_connections:
            x = layers.Concatenate(name=f"dec{idx}_concat")([x, skip])
        x = _conv_block(x, filters, name_prefix=f"dec{idx}")

    outputs = layers.Conv2D(
        1,
        kernel_size=1,
        activation="sigmoid",
        name="mask_output",
    )(x)

    return keras.Model(inputs=inputs, outputs=outputs, name=model_name)


def build_simple_encoder_decoder(
    input_shape: tuple[int, int, int] = (256, 256, 3),
    base_filters: int = 32,
    dropout_rate: float = 0.1,
) -> keras.Model:
    """Build a Simple Convolutional Encoder-Decoder without skip connections."""
    return _build_segmentation_cnn(
        input_shape=input_shape,
        base_filters=base_filters,
        use_skip_connections=False,
        dropout_rate=dropout_rate,
        model_name="simple_encoder_decoder",
    )


def build_basic_unet(
    input_shape: tuple[int, int, int] = (256, 256, 3),
    base_filters: int = 32,
    dropout_rate: float = 0.1,
) -> keras.Model:
    """Build a Basic U-Net with encoder-decoder skip connections."""
    return _build_segmentation_cnn(
        input_shape=input_shape,
        base_filters=base_filters,
        use_skip_connections=True,
        dropout_rate=dropout_rate,
        model_name="basic_unet",
    )


def _run_shape_check() -> None:
    """Verify output shapes, probability bounds, and parameter counts."""
    import numpy as np

    dummy = np.random.rand(2, 256, 256, 3).astype(np.float32)
    for builder in (build_simple_encoder_decoder, build_basic_unet):
        model = builder()
        pred = model(dummy, training=False).numpy()
        assert pred.shape == (2, 256, 256, 1), f"Unexpected shape: {pred.shape}"
        assert 0.0 <= pred.min() and pred.max() <= 1.0, "Output outside [0, 1]"
        print(
            f"{model.name:<24} | params={model.count_params():,} | "
            f"out_shape={pred.shape} | range=[{pred.min():.4f}, {pred.max():.4f}]"
        )


if __name__ == "__main__":
    _run_shape_check()
