from __future__ import annotations
# Computes shelf analytics and health reports from model detections.
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple
import numpy as np


@dataclass
class Detection:
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2


@dataclass
class ZoneReport:
    name: str                    # "left", "center", "right"
    product_count: int
    empty_count: int
    health_score: float          # 0-100
    status: str                  # "good", "warning", "critical"


@dataclass
class ShelfReport:
    total_products: int
    total_empty: int
    total_detections: int

    product_area: float
    empty_area: float
    total_shelf_area: float

    health_score: float
    stock_fill_rate: float
    empty_ratio: float

    status: str
    alerts: List[str]

    zones: List[ZoneReport]

    detections: List[Detection]

    img_width: int
    img_height: int


def parse_detections(result, cfg: Dict[str, Any]) -> List[Detection]:
    """Convert ultralytics result into Detection objects."""
    detections = []
    min_conf    = cfg["analytics"]["min_product_conf"]

    if result.boxes is None:
        return detections

    h, w = result.orig_shape
    for box in result.boxes:
        conf   = float(box.conf[0])
        cls_id = int(box.cls[0])
        label  = result.names.get(cls_id, str(cls_id))

        if conf < min_conf:
            continue

        label_norm = label.lower()
        if label_norm in ("product", "items"):
            label_norm = "product"
        elif label_norm in ("empty_space", "empty"):
            label_norm = "empty_space"

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        # Normalize box coordinates to [0, 1] so analytics are image-size independent.
        detections.append(Detection(
            label      = label_norm,
            confidence = round(conf, 4),
            x1 = x1 / w, y1 = y1 / h,
            x2 = x2 / w, y2 = y2 / h,
        ))

    return detections


def _estimate_empty_spaces(products: List[Detection]) -> Tuple[float, int]:
    """
    When empty_space class is not annotated, estimate empty shelf area
    by computing gaps between product bounding boxes.

    Returns (estimated_empty_area_normalized, estimated_gap_count).
    """
    if not products:
        return 0.8, 5

    product_area = sum(d.area for d in products)

    shelf_x1 = min(d.x1 for d in products)
    shelf_x2 = max(d.x2 for d in products)
    shelf_y1 = min(d.y1 for d in products)
    shelf_y2 = max(d.y2 for d in products)

    shelf_area = max(0, shelf_x2 - shelf_x1) * max(0, shelf_y2 - shelf_y1)

    if shelf_area <= 0:
        return 0.0, 0

    empty_area = max(0.0, shelf_area - product_area)
    empty_ratio = empty_area / shelf_area

    sorted_prods = sorted(products, key=lambda d: d.x1)
    gap_count = 0
    for i in range(1, len(sorted_prods)):
        gap = sorted_prods[i].x1 - sorted_prods[i-1].x2
        if gap > 0.03:
            gap_count += 1

    return round(empty_area, 4), gap_count


def analyze_shelf(
    detections: List[Detection],
    cfg: Dict[str, Any],
    img_width: int = 640,
    img_height: int = 480,
) -> ShelfReport:
    """
    Run full shelf analysis on a list of detections.
    Returns a ShelfReport with health score, zones, and alerts.
    Handles both 1-class (product only) and 2-class (product + empty_space) modes.
    """
    a_cfg = cfg["analytics"]

    products = [d for d in detections if d.label == "product"]
    empties  = [d for d in detections if d.label == "empty_space"]

    product_area = sum(d.area for d in products)

    if empties:
        empty_area   = sum(d.area for d in empties)
        total_area   = product_area + empty_area
        empty_ratio  = empty_area / total_area if total_area > 0 else 0
        stock_fill   = product_area / total_area if total_area > 0 else 1.0
        est_gap_count = len(empties)
    else:
        empty_area, est_gap_count = _estimate_empty_spaces(products)
        shelf_area = product_area + empty_area
        empty_ratio = empty_area / shelf_area if shelf_area > 0 else 0.0
        stock_fill  = 1.0 - empty_ratio
        total_area  = shelf_area

    health_score = round(max(0, min(100, (1 - empty_ratio) * 100)), 1)

    if empty_ratio >= a_cfg["empty_ratio_critical"]:
        status = "critical"
    elif empty_ratio >= a_cfg["empty_ratio_warning"]:
        status = "warning"
    else:
        status = "good"

    alerts = []
    if empty_ratio >= a_cfg["empty_ratio_critical"]:
        alerts.append(f"🚨 Critical: {empty_ratio*100:.0f}% of shelf is empty — restock immediately")
    elif empty_ratio >= a_cfg["empty_ratio_warning"]:
        alerts.append(f"⚠️  Warning: {empty_ratio*100:.0f}% of shelf is empty — restock soon")
    if len(products) == 0:
        alerts.append("🚨 No products detected — shelf may be completely empty")
    if est_gap_count > len(products) and len(products) > 0:
        alerts.append("⚠️  Many gaps detected — shelf needs restocking")

    zones = _analyze_zones(detections, a_cfg, empty_area if not empties else None)

    return ShelfReport(
        total_products    = len(products),
        total_empty       = est_gap_count if not empties else len(empties),
        total_detections  = len(detections),
        product_area      = round(product_area, 4),
        empty_area        = round(empty_area, 4),
        total_shelf_area  = round(total_area, 4),
        health_score      = health_score,
        stock_fill_rate   = round(stock_fill, 4),
        empty_ratio       = round(empty_ratio, 4),
        status            = status,
        alerts            = alerts,
        zones             = zones,
        detections        = detections,
        img_width         = img_width,
        img_height        = img_height,
    )


def _analyze_zones(
    detections: List[Detection],
    a_cfg: Dict[str, Any],
    global_empty_area: float = None,
) -> List[ZoneReport]:
    """Split shelf into left/center/right and score each zone."""
    zone_defs = [
        ("left",   0.0,  0.33),
        ("center", 0.33, 0.67),
        ("right",  0.67, 1.0),
    ]
    reports = []
    for name, x_min, x_max in zone_defs:
        zone_dets = [d for d in detections if x_min <= d.cx < x_max]
        products  = [d for d in zone_dets if d.label == "product"]
        empties   = [d for d in zone_dets if d.label == "empty_space"]

        p_area = sum(d.area for d in products)

        if empties:
            e_area = sum(d.area for d in empties)
            total  = p_area + e_area
            empty_ratio = e_area / total if total > 0 else 0
            est_gap_count = len(empties)
        else:
            # Infer gaps within this zone
            e_area, est_gap_count = _estimate_empty_spaces(products)
            total = p_area + e_area
            empty_ratio = e_area / total if total > 0 else 0.0

        health = round(max(0, min(100, (1 - empty_ratio) * 100)), 1)

        if empty_ratio >= a_cfg["empty_ratio_critical"]:
            status = "critical"
        elif empty_ratio >= a_cfg["empty_ratio_warning"]:
            status = "warning"
        else:
            status = "good"

        reports.append(ZoneReport(
            name          = name,
            product_count = len(products),
            empty_count   = est_gap_count if not empties else len(empties),
            health_score  = health,
            status        = status,
        ))
    return reports


def report_to_dict(report: ShelfReport) -> Dict[str, Any]:
    """Serialize ShelfReport to a JSON-safe dict for the API."""
    return {
        "summary": {
            "total_products":   report.total_products,
            "total_empty":      report.total_empty,
            "health_score":     report.health_score,
            "stock_fill_rate":  round(report.stock_fill_rate * 100, 1),
            "empty_ratio":      round(report.empty_ratio * 100, 1),
            "status":           report.status,
            "alerts":           report.alerts,
        },
        "zones": [
            {
                "name":          z.name,
                "product_count": z.product_count,
                "empty_count":   z.empty_count,
                "health_score":  z.health_score,
                "status":        z.status,
            }
            for z in report.zones
        ],
        "detections": [
            {
                "label":      d.label,
                "confidence": d.confidence,
                "bbox": [
                    round(d.x1 * 100, 1),
                    round(d.y1 * 100, 1),
                    round(d.x2 * 100, 1),
                    round(d.y2 * 100, 1),
                ],
            }
            for d in report.detections
        ],
        "image": {
            "width":  report.img_width,
            "height": report.img_height,
        },
    }
