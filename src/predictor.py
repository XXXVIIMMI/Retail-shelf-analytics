"""
predictor.py
------------
Runs inference and returns raw YOLO results.
"""

import os
from pathlib import Path
from typing import Dict, Any, List, Union


def predict(
    model,
    sources: Union[List[str], str],
    cfg: Dict[str, Any],
    save_dir: str = "outputs/predictions",
) -> List[Any]:
    eval_cfg = cfg["evaluation"]
    os.makedirs(save_dir, exist_ok=True)

    results = model.predict(
        source   = sources,
        conf     = eval_cfg["conf_threshold"],
        iou      = eval_cfg["iou_threshold"],
        imgsz    = cfg["model"]["input_size"],
        save     = True,
        project  = save_dir,
        name     = "predict",
        exist_ok = True,
        verbose  = False,
    )

    print(f"✅ Predictions saved to: {save_dir}/predict/")
    return results


def predict_single(model, image, cfg: Dict[str, Any]) -> Any:
    """Run inference on a single PIL image or numpy array. Returns one result."""
    eval_cfg = cfg["evaluation"]
    results  = model.predict(
        source  = image,
        conf    = eval_cfg["conf_threshold"],
        iou     = eval_cfg["iou_threshold"],
        imgsz   = cfg["model"]["input_size"],
        verbose = False,
    )
    return results[0]
