# Converts COCO-format datasets into YOLO training format.
"""
backend/cli/convert_to_yolo.py
-------------------------------
Converts COCO-format retail shelf datasets to YOLO format.

Supports:
  - Roboflow Retail_Shelf_v1i_coco (categories: Items, Product)
  - Standard 2-class datasets (product, empty_space)
"""

# Converts COCO annotations into YOLO labels and dataset splits.

import json
import os
import shutil
import argparse
from pathlib import Path


def coco_to_yolo_bbox(bbox, img_w, img_h):
    """Convert COCO [x, y, w, h] to YOLO [cx, cy, w, h] normalized."""
    x, y, w, h = bbox
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    return cx, cy, nw, nh


def build_category_map(categories):
    """
    Map COCO category IDs to YOLO class IDs.
    Handles multiple naming conventions:
      'Product', 'Items' -> 0 (product)
      'empty_space'      -> 1 (empty_space)
    Returns (cat_map, nc, names)
    """
    cat_map = {}
    has_empty = any(c["name"].lower() in ("empty_space", "empty") for c in categories)

    for cat in categories:
        name = cat["name"].lower()
        if name in ("product", "items"):
            cat_map[cat["id"]] = 0
        elif name in ("empty_space", "empty"):
            cat_map[cat["id"]] = 1

    if has_empty:
        return cat_map, 2, ["product", "empty_space"]
    else:
        return cat_map, 1, ["product"]


def convert_split(coco_json_path, images_dir, out_images_dir, out_labels_dir):
    with open(coco_json_path) as f:
        data = json.load(f)

    os.makedirs(out_images_dir, exist_ok=True)
    os.makedirs(out_labels_dir, exist_ok=True)

    cat_map, nc, names = build_category_map(data["categories"])

    img_map = {img["id"]: img for img in data["images"]}
    ann_map = {}
    for ann in data["annotations"]:
        ann_map.setdefault(ann["image_id"], []).append(ann)

    converted = 0
    for img_info in data["images"]:
        iid   = img_info["id"]
        fname = img_info["file_name"]
        img_w = img_info["width"]
        img_h = img_info["height"]

        src = Path(images_dir) / fname
        if not src.exists():
            print(f"  [WARN] image not found: {src}")
            continue
        shutil.copy(src, Path(out_images_dir) / fname)

        stem       = Path(fname).stem
        label_path = Path(out_labels_dir) / f"{stem}.txt"
        anns       = ann_map.get(iid, [])

        with open(label_path, "w") as lf:
            for ann in anns:
                cls_id = cat_map.get(ann["category_id"])
                if cls_id is None:
                    continue
                cx, cy, nw, nh = coco_to_yolo_bbox(ann["bbox"], img_w, img_h)
                cx = max(0.0, min(1.0, cx))
                cy = max(0.0, min(1.0, cy))
                nw = max(0.0, min(1.0, nw))
                nh = max(0.0, min(1.0, nh))
                lf.write(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

        converted += 1

    total_anns = sum(len(v) for v in ann_map.values())
    print(f"  Converted {converted} images ({total_anns} annotations) from {Path(coco_json_path).parent.name}/")
    return converted, nc, names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco_dir", required=True,
                        help="Path to the extracted COCO dataset folder")
    parser.add_argument("--out_dir",  default="data/retail_shelf",
                        help="Output directory for YOLO dataset")
    args = parser.parse_args()

    root     = Path(__file__).resolve().parents[2]
    coco_dir = Path(args.coco_dir)
    out_dir  = root / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)

    print(f"\n🔄 Converting COCO → YOLO")
    print(f"  Input : {coco_dir}")
    print(f"  Output: {out_dir}\n")

    nc, names = 1, ["product"]
    for split in ("train", "valid", "test"):
        split_path = coco_dir / split
        coco_json  = split_path / "_annotations.coco.json"
        if not split_path.exists() or not coco_json.exists():
            print(f"  [SKIP] {split}/ not found or missing annotations")
            continue
        _, nc, names = convert_split(
            coco_json_path = coco_json,
            images_dir     = split_path,
            out_images_dir = out_dir / split / "images",
            out_labels_dir = out_dir / split / "labels",
        )

    names_str = "\n  ".join([f"{i}: {n}" for i, n in enumerate(names)])
    yaml_path = out_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        f.write(f"""# Retail Shelf dataset — converted from COCO
path: {out_dir.resolve()}

train: train/images
val:   valid/images
test:  test/images

nc: {nc}
names:
  {names_str}
""")

    print(f"\n✅ data.yaml written to: {yaml_path}")
    print(f"   Classes ({nc}): {', '.join(names)}")
    print("\nNow run:")
    print(f"  python backend/cli/train.py --data {args.out_dir}/data.yaml --epochs 30 --batch 4\n")


if __name__ == "__main__":
    main()
