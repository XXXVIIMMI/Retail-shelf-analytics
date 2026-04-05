# Loads YOLO models and runs training with project-specific configuration.
import os
from pathlib import Path
from typing import Dict, Any, Tuple


def load_base_model(cfg: Dict[str, Any]):
    from ultralytics import YOLO
    base = cfg["model"]["base"]
    print(f"⬇️  Loading base model: {base}")
    return YOLO(base)


def _fix_data_yaml(data_yaml: str) -> str:
    """
    Rewrite data.yaml with the correct absolute path for the current machine.
    YOLO resolves image paths from the 'path:' field inside data.yaml,
    so a stale or relative path causes FileNotFoundError across machines.
    """
    import yaml

    yaml_path = Path(data_yaml).resolve()
    dataset_dir = yaml_path.parent

    with open(yaml_path) as f:
        data = yaml.safe_load(f)

    data["path"] = str(dataset_dir)

    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    print(f"   📍 data.yaml path fixed → {dataset_dir}")
    return str(yaml_path)


def train(
    model,
    data_yaml: str,
    cfg: Dict[str, Any],
    train_kwargs: Dict[str, Any],
) -> Tuple[Any, str]:
    project_name = cfg["project"]["name"]
    runs_dir     = cfg["paths"]["runs_dir"]
    data_yaml    = _fix_data_yaml(data_yaml)

    print(f"\n🚀 Starting training — {cfg['training']['epochs']} epochs")
    print(f"   Model  : {cfg['model']['base']}")
    print(f"   Data   : {data_yaml}")
    print(f"   Device : {train_kwargs.get('device', 'auto')}\n")

    results = model.train(
        data    = data_yaml,
        name    = f"{project_name}_yolo11n",
        project = runs_dir,
        save    = True,
        **train_kwargs,
    )

    best_weights = str(Path(results.save_dir) / "weights" / "best.pt")
    print(f"\n✅ Training complete!")
    print(f"   Best weights : {best_weights}")
    return results, best_weights


def load_best_model(best_weights: str):
    from ultralytics import YOLO
    if not Path(best_weights).exists():
        raise FileNotFoundError(f"Weights not found: {best_weights}")
    print(f"📦 Loading best weights: {best_weights}")
    return YOLO(best_weights)
