"""Live Gradio 6.x demonstration app for Cell Nucleus Foreground Segmentation.

Supports:
- Uploading any microscopy image (RGB, RGBA, or Grayscale) or picking from demo_samples/
- Auto-discovering trained .keras checkpoints in weights/ (with an Otsu fallback when empty)
- Interactive threshold and overlay opacity sliders
- Returning binary foreground mask, contoured RGB overlay, and summary statistics
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import gradio as gr
import keras
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import VALID_NORM_MODES, load_train_stats, normalize_image
from src.utils import load_config

_MODEL_CACHE: dict[str, keras.Model] = {}
OTSU_FALLBACK_LABEL = "Otsu Thresholding Fallback (No .keras Model)"


def discover_checkpoints(weights_dir: Path) -> list[str]:
    """List available .keras checkpoints in weights/ (prioritizing trained Stage 2 models)."""
    if not weights_dir.exists():
        return [OTSU_FALLBACK_LABEL]
    ckpts = sorted(
        weights_dir.glob("*.keras"),
        key=lambda p: (
            "sanity" in p.stem.lower(),
            "stage2" not in p.stem.lower(),
            "focal_dice_none" not in p.stem.lower(),
            p.name,
        ),
    )
    choices = [p.name for p in ckpts]
    choices.append(OTSU_FALLBACK_LABEL)
    return choices


def infer_norm_mode(ckpt_name: str, selected_mode: str) -> str:
    """Resolve normalization mode either from explicit selection or checkpoint filename."""
    if selected_mode in VALID_NORM_MODES:
        return selected_mode
    low = ckpt_name.lower()
    if "resnet50" in low:
        return "ResNet50"
    if "mobilenetv2" in low:
        return "MobileNetV2"
    if "densenet121" in low:
        return "DenseNet121"
    return "scratch"


def get_cached_model(ckpt_path: Path) -> keras.Model:
    """Load and cache a .keras model with compile=False for standalone inference."""
    key = str(ckpt_path.resolve())
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = keras.models.load_model(ckpt_path, compile=False)
    return _MODEL_CACHE[key]


def ensure_rgb_uint8(img: np.ndarray) -> np.ndarray:
    """Convert Grayscale, RGB, or RGBA NumPy image into 3-channel uint8 RGB."""
    if img.ndim == 2:
        return np.stack([img, img, img], axis=-1).astype(np.uint8)
    if img.shape[2] == 4:
        return np.asarray(Image.fromarray(img.astype(np.uint8)).convert("RGB"), dtype=np.uint8)
    return img[:, :, :3].astype(np.uint8)


def create_contoured_overlay(
    rgb: np.ndarray,
    mask_bin: np.ndarray,
    alpha: float = 0.40,
) -> np.ndarray:
    """Render semi-transparent green foreground overlay with crisp contour outlines."""
    overlay = rgb.astype(np.float32).copy()
    fg = mask_bin > 0
    green = np.array([0.0, 235.0, 90.0], dtype=np.float32)
    overlay[fg] = (1.0 - alpha) * overlay[fg] + alpha * green
    out = np.clip(overlay, 0, 255).astype(np.uint8)

    contours, _ = cv2.findContours(mask_bin.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 230, 0), thickness=1)
    return out


def predict_segmentation(
    image: np.ndarray | None,
    ckpt_choice: str,
    norm_override: str,
    threshold: float,
    overlay_alpha: float,
) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Run nucleus foreground segmentation on an uploaded microscopy image."""
    if image is None:
        return None, None, "Please upload an image or pick one of the demo examples below."

    cfg = load_config(PROJECT_ROOT)
    img_size = int(cfg["img_size"])
    weights_dir = PROJECT_ROOT / "weights"

    rgb = ensure_rgb_uint8(image)
    h_orig, w_orig = rgb.shape[:2]

    t0 = time.perf_counter()
    if ckpt_choice == OTSU_FALLBACK_LABEL or not (weights_dir / ckpt_choice).exists():
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask_uint8 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Heuristic: if background is bright (mean > 127), invert mask so dark nuclei become foreground
        if float(gray.mean()) > 127.0:
            mask_uint8 = 255 - mask_uint8
        used_label = "Otsu Thresholding Fallback"
        used_norm = "none"
    else:
        ckpt_path = weights_dir / ckpt_choice
        model = get_cached_model(ckpt_path)
        used_norm = infer_norm_mode(ckpt_choice, norm_override)
        train_stats = load_train_stats()

        resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        x_norm = normalize_image(resized, mode=used_norm, train_stats=train_stats)
        x_batch = np.expand_dims(x_norm, axis=0).astype(np.float32)

        prob_256 = model(x_batch, training=False).numpy()[0, ..., 0]
        prob_orig = cv2.resize(prob_256, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
        mask_uint8 = ((prob_orig >= threshold).astype(np.uint8)) * 255
        used_label = f"{ckpt_choice} (`{model.name}`)"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    overlay = create_contoured_overlay(rgb, mask_uint8, alpha=overlay_alpha)

    fg_pct = float((mask_uint8 > 0).mean() * 100.0)
    num_components, _ = cv2.connectedComponents((mask_uint8 > 0).astype(np.uint8))
    region_count = max(0, int(num_components) - 1)

    summary_md = (
        f"**Model:** {used_label}  \n"
        f"**Normalization:** `{used_norm}` | **Input Size:** `{w_orig}x{h_orig}` -> `{img_size}x{img_size}`  \n"
        f"**Foreground Coverage:** `{fg_pct:.2f}%` | **Connected Foreground Regions:** `{region_count}`  \n"
        f"**Inference Time:** `{elapsed_ms:.1f} ms`"
    )
    return mask_uint8, overlay, summary_md


def load_demo_examples() -> list[list[str]]:
    """Return paths to sample microscopy images under demo_samples/."""
    demo_dir = PROJECT_ROOT / "demo_samples"
    if not demo_dir.exists():
        return []
    return [[str(p)] for p in sorted(demo_dir.glob("*.png"))]


def build_demo() -> gr.Blocks:
    """Construct the Gradio 6 Blocks interface."""
    weights_dir = PROJECT_ROOT / "weights"
    ckpt_choices = discover_checkpoints(weights_dir)
    examples = load_demo_examples()

    with gr.Blocks(title="Cell Nucleus Foreground Segmentation (Project #12)") as demo:
        gr.Markdown(
            "# Cell Nucleus Foreground Segmentation in Microscopy Images\n"
            "Upload a fluorescence, brightfield, or H&E histology microscopy image (or select a sample below) "
            "to predict its binary nucleus foreground mask and overlay."
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(type="numpy", label="Input Microscopy Image", height=340)
                ckpt_dropdown = gr.Dropdown(
                    choices=ckpt_choices,
                    value=ckpt_choices[0],
                    label="Model Checkpoint (weights/*.keras)",
                )
                norm_dropdown = gr.Dropdown(
                    choices=["Auto", *VALID_NORM_MODES],
                    value="Auto",
                    label="Normalization Mode",
                )
                threshold_slider = gr.Slider(
                    minimum=0.1,
                    maximum=0.9,
                    value=0.5,
                    step=0.05,
                    label="Decision Threshold",
                )
                alpha_slider = gr.Slider(
                    minimum=0.1,
                    maximum=0.8,
                    value=0.40,
                    step=0.05,
                    label="Overlay Opacity",
                )
                run_btn = gr.Button("Segment Nuclei", variant="primary")

            with gr.Column(scale=2):
                with gr.Row():
                    out_mask = gr.Image(type="numpy", label="Predicted Binary Mask", height=340)
                    out_overlay = gr.Image(type="numpy", label="Overlay (Green Mask + Yellow Contours)", height=340)
                out_stats = gr.Markdown("Run segmentation to inspect metrics and timing.")

        if examples:
            gr.Examples(
                examples=examples,
                inputs=[input_img],
                label="Sample Unseen Test Microscopy Images (Fluorescence High/Low Contrast, H&E Histology, Brightfield Gray)",
            )

        inputs = [input_img, ckpt_dropdown, norm_dropdown, threshold_slider, alpha_slider]
        outputs = [out_mask, out_overlay, out_stats]

        run_btn.click(fn=predict_segmentation, inputs=inputs, outputs=outputs)
        input_img.change(fn=predict_segmentation, inputs=inputs, outputs=outputs)
        threshold_slider.release(fn=predict_segmentation, inputs=inputs, outputs=outputs)
        alpha_slider.release(fn=predict_segmentation, inputs=inputs, outputs=outputs)

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch Gradio segmentation demo.")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link (useful on Colab).")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo_app = build_demo()
    demo_app.launch(server_port=args.port, share=args.share, theme=gr.themes.Soft())
