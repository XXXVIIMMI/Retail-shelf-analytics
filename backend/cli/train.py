# Runs end-to-end model training, evaluation, and export from the CLI.
import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from src.config_loader import load_config, get_training_args
from src.data_loader import prepare_dataset, print_dataset_summary, get_image_paths
from src.trainer import load_base_model, train, load_best_model
from src.evaluator import evaluate, print_metrics
from src.predictor import predict
from src.visualizer import plot_dataset_samples, plot_training_curves, plot_predictions
from src.exporter import export_model, package_outputs


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv11n for retail shelf analytics")
    parser.add_argument("--data",      default=None, help="Path to dataset folder with data.yaml")
    parser.add_argument("--api-key",   default=None, help="Roboflow private API key (optional)")
    parser.add_argument("--epochs",    type=int, default=None)
    parser.add_argument("--batch",     type=int, default=None)
    parser.add_argument("--device",    type=str, default=None)
    parser.add_argument("--no-export", action="store_true", help="Skip ONNX export")
    parser.add_argument("--no-plots",  action="store_true", help="Skip saving plots")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg  = load_config()

    if args.epochs: cfg["training"]["epochs"]     = args.epochs
    if args.batch:  cfg["training"]["batch_size"] = args.batch
    if args.device: cfg["model"]["device"]        = args.device

    print("\n" + "=" * 55)
    print("🛒  Retail Shelf Analytics — YOLOv11n Training")
    print("=" * 55)

    print("\n📂 Step 1/5 — Preparing dataset...")
    dataset_dir, data_yaml = prepare_dataset(cfg, data_dir=args.data)
    print_dataset_summary(dataset_dir, cfg)

    if not args.no_plots:
        print("\n🖼️  Step 2/5 — Plotting dataset samples...")
        plot_dataset_samples(dataset_dir, cfg, n=6, save_path="outputs/sample_images.png")
    else:
        print("\n⏭️  Step 2/5 — Skipping plots")

    print("\n🚀 Step 3/5 — Training...")
    train_kwargs = get_training_args(cfg)
    base_model   = load_base_model(cfg)
    results, best_weights = train(base_model, data_yaml, cfg, train_kwargs)

    print("\n📊 Step 4/5 — Evaluating...")
    best_model   = load_best_model(best_weights)
    metrics      = evaluate(best_model, data_yaml, cfg)
    metrics_dict = print_metrics(metrics)

    if not args.no_plots:
        results_csv = str(Path(results.save_dir) / "results.csv")
        plot_training_curves(results_csv, save_path="outputs/training_curves.png")

        test_images = get_image_paths(dataset_dir, split="test")
        if test_images:
            preds = predict(best_model, test_images[:6], cfg)
            plot_predictions(preds, save_path="outputs/test_predictions.png")

    if not args.no_export:
        print("\n📦 Step 5/5 — Exporting model...")
        exported = export_model(best_model, cfg)
        package_outputs(best_weights, exported, metrics_dict, [
            "outputs/sample_images.png",
            "outputs/training_curves.png",
            "outputs/test_predictions.png",
        ])
    else:
        print("\n⏭️  Step 5/5 — Skipping export")

    print("\n" + "=" * 55)
    print("✅  Training complete!")
    print(f"   Weights : {best_weights}")
    print(f"   Outputs : outputs/")
    print(f"\n   Launch web UI: python backend/api/app.py")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
