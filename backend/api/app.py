# Serves the web API and UI endpoints for shelf analytics inference.
from __future__ import annotations

import argparse
import base64
import errno
import json
import os
import sys
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from src.config_loader import load_config
from src.analytics import parse_detections, analyze_shelf, report_to_dict

DEFAULT_PORT = 8000
DEFAULT_HOST = "127.0.0.1"

CFG        = load_config()
MODEL      = None
MODEL_PATH = None


def resolve_model_path(override: str | None = None) -> Path | None:
    if override:
        p = Path(override)
        if not p.is_absolute():
            p = ROOT_DIR / p
        if p.exists():
            return p

    env = os.environ.get("MODEL_PATH")
    if env:
        p = Path(env)
        if p.exists():
            return p

    direct = ROOT_DIR / "best.pt"
    if direct.exists():
        return direct

    candidates = sorted(
        ROOT_DIR.glob("runs/**/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    return None


def get_model():
    global MODEL, MODEL_PATH
    if MODEL is not None:
        return MODEL
    from ultralytics import YOLO
    if MODEL_PATH is None:
        print(f"⚠️  No trained weights found — using base model: {CFG['model']['base']}")
        MODEL = YOLO(CFG["model"]["base"])
    else:
        print(f"📦 Loading: {MODEL_PATH}")
        MODEL = YOLO(str(MODEL_PATH))
    return MODEL


def decode_image(payload: Dict[str, Any]) -> Image.Image:
    image_data = payload.get("image", "")
    if "," in image_data:
        image_data = image_data.split(",", 1)[1]
    return Image.open(BytesIO(base64.b64decode(image_data))).convert("RGB")


class ShelfRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT_DIR), **kwargs)

    def log_message(self, format, *args):
        if args and str(args[1]) not in ("200", "204", "304"):
            super().log_message(format, *args)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin",  "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self.path = "/ui/shelf_analytics.html"
        elif path == "/health":
            self._send_json(200, {
                "ok":         True,
                "model_path": str(MODEL_PATH) if MODEL_PATH else CFG["model"]["base"],
                "classes":    CFG["dataset"]["classes"],
            })
            return
        super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/analyze":
            self._send_json(404, {"error": "Unknown endpoint"})
            return
        try:
            length  = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            image   = decode_image(payload)

            model  = get_model()
            result = model.predict(
                source  = image,
                conf    = CFG["evaluation"]["conf_threshold"],
                iou     = CFG["evaluation"]["iou_threshold"],
                imgsz   = CFG["model"]["input_size"],
                verbose = False,
            )[0]

            h, w       = result.orig_shape
            detections = parse_detections(result, CFG)
            report     = analyze_shelf(detections, CFG, img_width=w, img_height=h)
            self._send_json(200, report_to_dict(report))

        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def _send_json(self, status: int, payload: Dict[str, Any]):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type",   "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    global MODEL_PATH
    parser = argparse.ArgumentParser(description="Retail Shelf Analytics UI server")
    parser.add_argument("--host",    default=DEFAULT_HOST)
    parser.add_argument("--port",    type=int, default=DEFAULT_PORT)
    parser.add_argument("--weights", default=None, help="Path to model weights (.pt)")
    args = parser.parse_args()

    MODEL_PATH = resolve_model_path(args.weights)

    if MODEL_PATH:
        print(f"📦 Model : {MODEL_PATH}")
    else:
        print(f"⚠️  No trained weights — using base model: {CFG['model']['base']}")

    bind_port = args.port
    server = None
    for _ in range(10):
        try:
            server = ThreadingHTTPServer((args.host, bind_port), ShelfRequestHandler)
            break
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                print(f"⚠️  Port {bind_port} is busy, trying {bind_port + 1}...")
                bind_port += 1
                continue
            raise

    if server is None:
        raise OSError(f"Could not bind server to {args.host} on ports {args.port}-{bind_port}")

    print(f"🌐 Open http://{args.host}:{bind_port} in your browser")
    print("   Press Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 Server stopped.")


if __name__ == "__main__":
    main()
