# Prepares dataset paths and fallback data for training.
"""
Loads and prepares the retail shelf dataset for training.
Supported workflows:
  1. Pre-converted YOLO dataset already in data/retail_shelf/ (default)
  2. COCO dataset — convert with: python backend/cli/convert_to_yolo.py
  3. Fallback: synthetic demo dataset for quick pipeline testing
"""

import os
import glob
import shutil
from pathlib import Path
from typing import Dict, Any, List, Tuple


def prepare_dataset(cfg: Dict[str, Any], data_dir: str = None) -> Tuple[str, str]:
    """
    Prepare the retail shelf dataset.

    If a local YOLO dataset is already present (data.yaml exists), uses it directly.
    Otherwise creates a synthetic demo dataset for testing.

    Returns:
        (dataset_dir, data_yaml_path)
    """
    data_dir  = Path(data_dir or cfg["dataset"]["data_dir"])
    data_yaml = data_dir / "data.yaml"

    if data_yaml.exists():
        print(f"✅ Dataset found at: {data_dir}")
        return str(data_dir), str(data_yaml)

    print("📦 No dataset found — creating demo dataset for testing...")
    print("   💡 For real results, use: python backend/cli/convert_to_yolo.py --coco_dir <path>")
    _create_demo_dataset(data_dir, cfg)
    return str(data_dir), str(data_dir / "data.yaml")


def _create_demo_dataset(data_dir: Path, cfg: Dict[str, Any]) -> None:
    """
    Create a minimal synthetic dataset so the pipeline runs end-to-end
    without any download. Images are solid-color placeholders with
    random bounding box annotations.
    """
    import random
    from PIL import Image, ImageDraw

    colors = [(80, 200, 120), (255, 100, 100)]  # green=product, red=empty
    splits = {"train": 80, "valid": 15, "test": 5}

    print("   Creating synthetic shelf images...")

    for split, n_images in splits.items():
        img_dir = data_dir / split / "images"
        lbl_dir = data_dir / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for i in range(n_images):
            img = Image.new("RGB", (640, 480), color=(200, 200, 200))
            draw = ImageDraw.Draw(img)
            labels = []

            n_items = random.randint(8, 12)
            item_w  = 640 // n_items

            for j in range(n_items):
                cls_id = 0 if random.random() > 0.25 else 1
                color  = colors[cls_id]

                x1 = j * item_w + 4
                x2 = x1 + item_w - 8
                y1 = random.randint(80, 160)
                y2 = random.randint(300, 400)

                draw.rectangle([x1, y1, x2, y2], fill=color, outline=(50, 50, 50), width=2)

                cx = ((x1 + x2) / 2) / 640
                cy = ((y1 + y2) / 2) / 480
                bw = (x2 - x1) / 640
                bh = (y2 - y1) / 480
                labels.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            img.save(img_dir / f"shelf_{i:04d}.jpg")
            (lbl_dir / f"shelf_{i:04d}.txt").write_text("\n".join(labels))

    classes = cfg["dataset"]["classes"]
    yaml_content = f"""path: {data_dir.resolve()}
train: train/images
val: valid/images
test: test/images

nc: {len(classes)}
names: {classes}
"""
    (data_dir / "data.yaml").write_text(yaml_content)
    print(f"   ✅ Demo dataset created at: {data_dir}")
    print(f"   ⚠️  This is synthetic data — use real dataset for production.")


def get_split_counts(dataset_dir: str) -> Dict[str, int]:
    splits = {}
    for split in ("train", "valid", "test"):
        pattern = os.path.join(dataset_dir, split, "images", "*")
        splits[split] = len(glob.glob(pattern))
    return splits


def get_image_paths(dataset_dir: str, split: str = "test") -> List[str]:
    pattern = os.path.join(dataset_dir, split, "images", "*")
    paths = sorted(glob.glob(pattern))
    if not paths and split == "test":
        return get_image_paths(dataset_dir, "valid")
    return paths


def print_dataset_summary(dataset_dir: str, cfg: Dict[str, Any]) -> None:
    counts  = get_split_counts(dataset_dir)
    classes = cfg["dataset"]["classes"]
    total   = sum(counts.values())

    print("\n" + "=" * 45)
    print("📂  DATASET SUMMARY")
    print("=" * 45)
    print(f"  Location   : {dataset_dir}")
    print(f"  Classes    : {', '.join(classes)}")
    print(f"  Train imgs : {counts.get('train', 0)}")
    print(f"  Val   imgs : {counts.get('valid', 0)}")
    print(f"  Test  imgs : {counts.get('test',  0)}")
    print(f"  Total      : {total}")
    print("=" * 45 + "\n")
