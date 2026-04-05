# Runs command-line inference and prints shelf analytics results.
import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from src.config_loader import load_config
from src.analytics import parse_detections, analyze_shelf, report_to_dict


def find_best_weights(cfg) -> str | None:
    candidates = sorted(
        (ROOT_DIR / cfg["paths"]["runs_dir"]).glob("**/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return str(candidates[0]) if candidates else None


def parse_args():
    parser = argparse.ArgumentParser(description="Retail shelf inference + analytics")
    parser.add_argument("--source",   required=True, help="Image path or folder")
    parser.add_argument("--weights",  default=None,  help="Model weights (.pt)")
    parser.add_argument("--conf",     type=float, default=None)
    parser.add_argument("--save-dir", default="outputs/predictions")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg  = load_config()

    if args.conf:
        cfg["evaluation"]["conf_threshold"] = args.conf

    weights = args.weights or find_best_weights(cfg) or cfg["model"]["base"]
    if args.weights is None:
        print(f"📦 Auto-detected weights: {weights}")

    from ultralytics import YOLO
    model = YOLO(weights)

    import glob
    import os

    source = args.source
    if os.path.isdir(source):
        paths = sorted(glob.glob(os.path.join(source, "*")))
    else:
        paths = [source]

    print(f"\n🔍 Analyzing {len(paths)} image(s)...\n")

    for img_path in paths:
        result = model.predict(
            source  = img_path,
            conf    = cfg["evaluation"]["conf_threshold"],
            iou     = cfg["evaluation"]["iou_threshold"],
            imgsz   = cfg["model"]["input_size"],
            verbose = False,
        )[0]

        detections = parse_detections(result, cfg)
        h, w = result.orig_shape
        report = analyze_shelf(detections, cfg, img_width=w, img_height=h)
        data   = report_to_dict(report)

        print(f"📷 {Path(img_path).name}")
        print(f"   Health score : {data['summary']['health_score']:.0f}/100  [{data['summary']['status'].upper()}]")
        print(f"   Products     : {data['summary']['total_products']}")
        print(f"   Empty gaps   : {data['summary']['total_empty']}")
        print(f"   Fill rate    : {data['summary']['stock_fill_rate']:.0f}%")
        for alert in data["summary"]["alerts"]:
            print(f"   {alert}")

        print(f"   Zones:")
        for z in data["zones"]:
            print(f"     {z['name']:<8} → {z['health_score']:.0f}/100  products={z['product_count']}  empty={z['empty_count']}")
        print()


if __name__ == "__main__":
    main()
