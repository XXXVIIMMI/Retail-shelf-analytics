"""
evaluator.py
------------
Runs validation and prints metrics.
"""

from pathlib import Path
from typing import Dict, Any
from src.config_loader import resolve_device


def evaluate(model, data_yaml: str, cfg: Dict[str, Any]) -> Any:
    eval_cfg  = cfg["evaluation"]
    data_yaml = str(Path(data_yaml).resolve())

    print("\n🔎 Running validation...")
    metrics = model.val(
        data   = data_yaml,
        imgsz  = cfg["model"]["input_size"],
        batch  = cfg["training"]["batch_size"],
        conf   = eval_cfg["conf_threshold"],
        iou    = eval_cfg["iou_threshold"],
        device = resolve_device(cfg),
    )
    return metrics


def print_metrics(metrics: Any) -> Dict[str, float]:
    results = {
        "mAP50":     round(float(metrics.box.map50), 4),
        "mAP50_95":  round(float(metrics.box.map),   4),
        "precision": round(float(metrics.box.mp),    4),
        "recall":    round(float(metrics.box.mr),    4),
    }

    print("\n" + "=" * 50)
    print("📊  VALIDATION RESULTS")
    print("=" * 50)
    print(f"  mAP@0.5       : {results['mAP50']}")
    print(f"  mAP@0.5:0.95  : {results['mAP50_95']}")
    print(f"  Precision     : {results['precision']}")
    print(f"  Recall        : {results['recall']}")
    print("=" * 50 + "\n")
    return results
