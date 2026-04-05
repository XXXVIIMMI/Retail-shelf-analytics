"""
config_loader.py
----------------
Loads and validates the central YAML config.
"""

import yaml
from pathlib import Path
from typing import Dict, Any

DEFAULT_CONFIG = Path(__file__).parent.parent / "configs" / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r") as f:
        return yaml.safe_load(f)


def resolve_device(cfg: Dict[str, Any]) -> str | int:
    device = cfg["model"]["device"]
    if str(device).lower() == "auto":
        try:
            import torch
            return 0 if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return device


def get_training_args(cfg: Dict[str, Any]) -> Dict[str, Any]:
    t   = cfg["training"]
    aug = t["augmentation"]
    return {
        "epochs":        t["epochs"],
        "batch":         t["batch_size"],
        "imgsz":         cfg["model"]["input_size"],
        "optimizer":     t["optimizer"],
        "lr0":           t["lr0"],
        "lrf":           t["lrf"],
        "momentum":      t["momentum"],
        "weight_decay":  t["weight_decay"],
        "warmup_epochs": t["warmup_epochs"],
        "cos_lr":        t["cos_lr"],
        "patience":      t["patience"],
        "save_period":   t["save_period"],
        "device":        resolve_device(cfg),
        "hsv_h":         aug["hsv_h"],
        "hsv_s":         aug["hsv_s"],
        "hsv_v":         aug["hsv_v"],
        "flipud":        aug["flipud"],
        "fliplr":        aug["fliplr"],
        "mosaic":        aug["mosaic"],
        "mixup":         aug["mixup"],
        "pretrained":    True,
        "verbose":       True,
    }
