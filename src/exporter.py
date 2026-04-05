"""
exporter.py
-----------
Exports trained model to ONNX and packages outputs.
"""

import os
import shutil
from typing import Dict, Any, List


def export_model(model, cfg: Dict[str, Any]) -> List[str]:
    formats  = cfg["export"]["formats"]
    simplify = cfg["export"]["simplify"]
    imgsz    = cfg["model"]["input_size"]
    exported = []

    for fmt in formats:
        print(f"📦 Exporting to {fmt.upper()}...")
        try:
            path = model.export(format=fmt, imgsz=imgsz, simplify=simplify)
            exported.append(str(path))
            print(f"   ✅ Saved: {path}")
        except Exception as e:
            print(f"   ⚠️  Export to {fmt} failed: {e}")

    return exported


def package_outputs(
    best_weights: str,
    exported_paths: List[str],
    metrics_dict: Dict[str, float],
    extra_files: List[str],
    output_zip: str = "outputs/retail_shelf_results",
) -> str:
    out_dir = output_zip + "_files"
    os.makedirs(out_dir, exist_ok=True)

    if os.path.exists(best_weights):
        shutil.copy(best_weights, os.path.join(out_dir, "best.pt"))

    for path in exported_paths:
        if os.path.exists(path):
            shutil.copy(path, out_dir)

    for path in extra_files:
        if os.path.exists(path):
            shutil.copy(path, out_dir)

    metrics_txt = os.path.join(out_dir, "metrics.txt")
    with open(metrics_txt, "w") as f:
        f.write("Retail Shelf Analytics — YOLOv11n\n")
        f.write("=" * 35 + "\n")
        for k, v in metrics_dict.items():
            f.write(f"{k:<20}: {v}\n")

    zip_path = shutil.make_archive(output_zip, "zip", out_dir)
    shutil.rmtree(out_dir)
    print(f"\n✅ All outputs packaged: {zip_path}")
    return zip_path
