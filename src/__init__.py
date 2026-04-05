# Retail Shelf Analytics — src package

from .config_loader import load_config, get_training_args, resolve_device
from .data_loader import prepare_dataset, get_split_counts, get_image_paths, print_dataset_summary
from .trainer import load_base_model, train, load_best_model
from .evaluator import evaluate, print_metrics
from .predictor import predict, predict_single
from .analytics import parse_detections, analyze_shelf, report_to_dict
from .exporter import export_model, package_outputs
from .visualizer import (
    plot_dataset_samples,
    plot_training_curves,
    plot_predictions,
    plot_shelf_report,
)

__all__ = [
    "load_config", "get_training_args", "resolve_device",
    "prepare_dataset", "get_split_counts", "get_image_paths", "print_dataset_summary",
    "load_base_model", "train", "load_best_model",
    "evaluate", "print_metrics",
    "predict", "predict_single",
    "parse_detections", "analyze_shelf", "report_to_dict",
    "export_model", "package_outputs",
    "plot_dataset_samples", "plot_training_curves", "plot_predictions", "plot_shelf_report",
]
