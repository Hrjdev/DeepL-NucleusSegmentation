"""Synchronized image-mask transforms and augmentations (Albumentations 2.x).

Strictly enforces:
- Bilinear interpolation for RGB images
- Nearest-neighbor interpolation for binary masks (preserving {0, 255})
- Augmentations applied only during training ('none', 'geometric', 'contrast')
"""

import albumentations as A
import cv2

VALID_AUG_MODES = ("none", "geometric", "contrast")


def get_val_transforms(img_size: int = 256) -> A.Compose:
    """Deterministic resize transform for validation and test partitions."""
    return A.Compose(
        [
            A.Resize(
                height=img_size,
                width=img_size,
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
            )
        ]
    )


def get_train_transforms(img_size: int = 256, aug_mode: str = "geometric") -> A.Compose:
    """Build synchronized training transform pipeline for a given augmentation regime.

    Args:
        img_size: Target square spatial resolution.
        aug_mode: One of 'none', 'geometric', or 'contrast'.
    """
    mode = aug_mode.strip().lower()
    if mode not in VALID_AUG_MODES:
        raise ValueError(f"Unknown aug_mode '{aug_mode}'. Choose from {VALID_AUG_MODES}.")

    transforms: list[A.BasicTransform] = [
        A.Resize(
            height=img_size,
            width=img_size,
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST,
        )
    ]

    if mode in ("geometric", "contrast"):
        transforms.extend(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    scale=(0.9, 1.1),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-15, 15),
                    interpolation=cv2.INTER_LINEAR,
                    mask_interpolation=cv2.INTER_NEAREST,
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=0.5,
                ),
            ]
        )

    if mode == "contrast":
        transforms.extend(
            [
                A.RandomBrightnessContrast(
                    brightness_limit=0.25,
                    contrast_limit=0.25,
                    p=0.6,
                ),
                A.RandomGamma(gamma_limit=(75, 130), p=0.4),
                A.CLAHE(clip_limit=2.5, tile_grid_size=(8, 8), p=0.35),
            ]
        )

    return A.Compose(transforms)
