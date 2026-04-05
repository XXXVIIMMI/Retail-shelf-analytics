"""
visualizer.py
-------------
All plotting and visualization functions.
"""

import os
import random
import glob
from typing import Dict, Any, List

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

BG      = "#0d0f1a"
SURFACE = "#161929"
MUTED   = "#8b90b8"
TEXT    = "#e8eaf6"

STATUS_COLORS = {
    "good":     "#51cf66",
    "warning":  "#ffd43b",
    "critical": "#ff6b6b",
}


def _setup_ax(ax, title: str = ""):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#2a2f4a")
    ax.grid(color="#2a2f4a", linestyle="--", alpha=0.5)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10)


def plot_dataset_samples(
    dataset_dir: str,
    cfg: Dict[str, Any],
    n: int = 6,
    save_path: str = "outputs/sample_images.png",
) -> None:
    classes    = cfg["dataset"]["classes"]
    colors_map = cfg["dataset"]["class_colors"]
    color_list = list(colors_map.values())

    train_imgs = glob.glob(os.path.join(dataset_dir, "train", "images", "*"))
    if not train_imgs:
        print("⚠️  No training images found — skipping sample plot.")
        return

    samples = random.sample(train_imgs, min(n, len(train_imgs)))
    cols = 3
    rows = (len(samples) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    fig.patch.set_facecolor(BG)

    if rows == 1:
        axes = np.array([axes])
    axes = np.array(axes).reshape(rows, cols)

    for ax, img_path in zip(axes.flat, samples):
        img  = np.array(Image.open(img_path).convert("RGB"))
        h, w = img.shape[:2]
        ax.imshow(img)
        ax.axis("off")

        lbl_path = img_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        if not os.path.exists(lbl_path):
            lbl_path = img_path.replace("\\images\\", "\\labels\\").rsplit(".", 1)[0] + ".txt"

        if os.path.exists(lbl_path):
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    cls_id = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:])
                    color = color_list[cls_id % len(color_list)]
                    label = classes[cls_id] if cls_id < len(classes) else str(cls_id)
                    x1 = (cx - bw / 2) * w
                    y1 = (cy - bh / 2) * h
                    rect = patches.Rectangle(
                        (x1, y1), bw * w, bh * h,
                        linewidth=2, edgecolor=color, facecolor="none"
                    )
                    ax.add_patch(rect)
                    ax.text(x1, y1 - 4, label, color=color, fontsize=6,
                            fontweight="bold",
                            bbox=dict(facecolor=BG, alpha=0.6, pad=1, edgecolor="none"))

    for ax in axes.flat[len(samples):]:
        ax.set_visible(False)

    plt.suptitle("Sample Training Images — Ground Truth Labels",
                 color=TEXT, fontsize=13, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", dpi=120, facecolor=BG)
    plt.close()
    print(f"✅ Saved: {save_path}")


def plot_training_curves(
    results_csv: str,
    save_path: str = "outputs/training_curves.png",
) -> None:
    import pandas as pd

    if not os.path.exists(results_csv):
        print(f"⚠️  results.csv not found: {results_csv}")
        return

    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()

    plots = [
        ("train/box_loss",      "Train Box Loss",   "#6c63ff"),
        ("train/cls_loss",      "Train Class Loss", "#00d4aa"),
        ("val/box_loss",        "Val Box Loss",     "#ff6b6b"),
        ("val/cls_loss",        "Val Class Loss",   "#ffd43b"),
        ("metrics/mAP50(B)",    "mAP@0.5",          "#51cf66"),
        ("metrics/mAP50-95(B)", "mAP@0.5:0.95",     "#f783ac"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.patch.set_facecolor(BG)

    for ax, (col, title, color) in zip(axes.flat, plots):
        _setup_ax(ax, title)
        if col in df.columns:
            ax.plot(df["epoch"], df[col], color=color, linewidth=2)
            ax.set_xlabel("Epoch", color=MUTED, fontsize=9)
        else:
            ax.text(0.5, 0.5, f"{col}\nnot found",
                    ha="center", va="center", color=MUTED,
                    transform=ax.transAxes)

    plt.suptitle("Training & Validation Curves — Retail Shelf YOLOv11n",
                 color=TEXT, fontsize=13, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", dpi=120, facecolor=BG)
    plt.close()
    print(f"✅ Saved: {save_path}")


def plot_shelf_report(
    image: np.ndarray,
    report,
    save_path: str = "outputs/shelf_report.png",
) -> None:
    """Visualize detections + shelf health score on the image."""
    from src.analytics import ShelfReport

    fig, axes = plt.subplots(1, 2, figsize=(16, 6),
                             gridspec_kw={"width_ratios": [2, 1]})
    fig.patch.set_facecolor(BG)

    # Left: annotated image
    ax_img = axes[0]
    ax_img.imshow(image)
    ax_img.axis("off")
    ax_img.set_facecolor(SURFACE)
    ax_img.set_title("Shelf Detection", color=TEXT, fontsize=11)

    h, w = image.shape[:2]
    for d in report.detections:
        color = "#51cf66" if d.label == "product" else "#ff6b6b"
        x1, y1 = d.x1 * w, d.y1 * h
        bw, bh = (d.x2 - d.x1) * w, (d.y2 - d.y1) * h
        rect = patches.Rectangle((x1, y1), bw, bh,
                                  linewidth=1.5, edgecolor=color, facecolor="none")
        ax_img.add_patch(rect)

    # Zone dividers
    for xf in [0.33, 0.67]:
        ax_img.axvline(x=xf * w, color=MUTED, linestyle="--", alpha=0.5, linewidth=1)

    # Right: health dashboard
    ax_dash = axes[1]
    ax_dash.set_facecolor(SURFACE)
    ax_dash.axis("off")
    ax_dash.set_title("Shelf Health", color=TEXT, fontsize=11)

    score_color = STATUS_COLORS.get(report.status, "#ffffff")
    ax_dash.text(0.5, 0.85, f"{report.health_score:.0f}",
                 ha="center", va="center", fontsize=52, fontweight="bold",
                 color=score_color, transform=ax_dash.transAxes)
    ax_dash.text(0.5, 0.72, "Health Score", ha="center", fontsize=10,
                 color=MUTED, transform=ax_dash.transAxes)

    info_lines = [
        f"Products    : {report.total_products}",
        f"Empty gaps  : {report.total_empty}",
        f"Fill rate   : {report.stock_fill_rate*100:.0f}%",
        f"Status      : {report.status.upper()}",
    ]
    for i, line in enumerate(info_lines):
        ax_dash.text(0.1, 0.58 - i * 0.10, line, fontsize=9, color=TEXT,
                     transform=ax_dash.transAxes, fontfamily="monospace")

    if report.alerts:
        ax_dash.text(0.1, 0.14, "\n".join(report.alerts[:2]),
                     fontsize=8, color="#ffd43b", transform=ax_dash.transAxes,
                     wrap=True)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", dpi=120, facecolor=BG)
    plt.close()
    print(f"✅ Saved: {save_path}")


def plot_predictions(
    results: List[Any],
    save_path: str = "outputs/test_predictions.png",
    n: int = 6,
) -> None:
    results = results[:n]
    if not results:
        return

    cols = 3
    rows = (len(results) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 5 * rows))
    fig.patch.set_facecolor(BG)

    if rows == 1:
        axes = np.array([axes])
    axes = np.array(axes).reshape(rows, cols)

    for ax, result in zip(axes.flat, results):
        annotated = result.plot()[..., ::-1]
        ax.imshow(annotated)
        ax.axis("off")
        n_dets = len(result.boxes) if result.boxes is not None else 0
        ax.set_title(f"{n_dets} detection(s)", color=TEXT, fontsize=9)
        ax.set_facecolor(SURFACE)

    for ax in axes.flat[len(results):]:
        ax.set_visible(False)

    plt.suptitle("YOLOv11n — Retail Shelf Test Predictions",
                 color=TEXT, fontsize=14, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", dpi=120, facecolor=BG)
    plt.close()
    print(f"✅ Saved: {save_path}")
