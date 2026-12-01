"""Object detection with a pretrained YOLO model (Ultralytics).

No model is trained here. If Ultralytics or the weights are unavailable the
module reports status 'unavailable' and returns NO detections. Simulated
detections are only produced when the caller explicitly asks for them
(demo mode) and are always tagged source='SIMULATED'.

Accuracy options for aerial imagery (small objects):
  * larger model (yolov8s/m/l/x) or your own pretrained aerial weights in models/
  * tiled inference: image is cut into overlapping tiles, each tile is run through
    YOLO at higher effective resolution, boxes are merged with per-class NMS.
"""
from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np

# COCO class ids supported by pretrained YOLO that matter for disaster scenes.
SUPPORTED = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 8: "boat"}
VEHICLE_CLASSES = {"car", "bus", "truck", "motorcycle"}
DEFAULT_WEIGHTS = "yolov8s.pt"

COLORS = {  # BGR
    "person": (0, 200, 255), "car": (255, 160, 40), "bus": (60, 220, 90),
    "truck": (220, 90, 200), "motorcycle": (80, 80, 255), "bicycle": (200, 200, 60),
    "boat": (255, 255, 0),
}

_MODELS: dict[str, Any] = {}
_ERRORS: dict[str, str] = {}


def load_model(weights: str | None = None):
    """Load (once per weights name) and return the YOLO model, or None with the error recorded."""
    weights = weights or DEFAULT_WEIGHTS
    if weights in _MODELS:
        return _MODELS[weights]
    _MODELS[weights] = None
    try:
        from ultralytics import YOLO  # type: ignore
    except Exception as e:  # not installed
        _ERRORS[weights] = f"Ultralytics not installed ({type(e).__name__}: {e})"
        return None
    local = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", os.path.basename(weights))
    last = None
    for w in ([local] if os.path.exists(local) else []) + [weights]:
        try:
            _MODELS[weights] = YOLO(w)
            _ERRORS.pop(weights, None)
            return _MODELS[weights]
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
    _ERRORS[weights] = f"Could not load/download YOLO weights '{weights}' ({last})"
    return None


def model_status(weights: str | None = None) -> dict:
    weights = weights or DEFAULT_WEIGHTS
    m = load_model(weights)
    return {"available": m is not None, "weights": weights, "error": _ERRORS.get(weights)}


def draw_detections(img_bgr: np.ndarray, dets: list[dict]) -> np.ndarray:
    out = img_bgr.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
        col = COLORS.get(d["class_name"], (255, 255, 255))
        sim = d.get("source") == "SIMULATED"
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 1 if sim else 2)
        label = f"{'SIM ' if sim else ''}{d['class_name']} {d['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), col, -1)
        cv2.putText(out, label, (x1 + 2, max(10, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def count_classes(dets: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for d in dets:
        counts[d["class_name"]] = counts.get(d["class_name"], 0) + 1
    return counts


def _predict(model, img: np.ndarray, conf: float, imgsz: int, dx: int = 0, dy: int = 0) -> list[dict]:
    res = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]
    out = []
    for box in res.boxes:
        cid = int(box.cls[0])
        if cid not in SUPPORTED:  # never keep/invent unsupported classes
            continue
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        out.append({"class_name": SUPPORTED[cid], "confidence": float(box.conf[0]),
                    "bbox": [x1 + dx, y1 + dy, x2 + dx, y2 + dy]})
    return out


def _iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def nms(dets: list[dict], iou_thr: float = 0.5) -> list[dict]:
    """Per-class non-maximum suppression (merges duplicates from overlapping tiles)."""
    keep: list[dict] = []
    for d in sorted(dets, key=lambda x: -x["confidence"]):
        if all(k["class_name"] != d["class_name"] or _iou(k["bbox"], d["bbox"]) < iou_thr for k in keep):
            keep.append(d)
    return keep


def tile_origins(length: int, tile: int, overlap: float) -> list[int]:
    if length <= tile:
        return [0]
    step = max(1, int(tile * (1 - overlap)))
    xs = list(range(0, length - tile + 1, step))
    if xs[-1] != length - tile:
        xs.append(length - tile)
    return xs


def detect_tiled(model, img: np.ndarray, conf: float, tile: int = 640, overlap: float = 0.2) -> list[dict]:
    h, w = img.shape[:2]
    imgsz = max(640, tile)
    dets: list[dict] = []
    for y0 in tile_origins(h, tile, overlap):
        for x0 in tile_origins(w, tile, overlap):
            crop = img[y0:y0 + tile, x0:x0 + tile]
            dets.extend(_predict(model, crop, conf, imgsz, x0, y0))
    return nms(dets)


def detect_objects(img_bgr: np.ndarray, conf: float = 0.25, allow_simulated: bool = False,
                   sim_objects: list[dict] | None = None, weights: str | None = None,
                   tiling: bool = False, tile_size: int = 640) -> dict:
    """Run detection. Returns dict(status, mode, message, detections, annotated_bgr, counts)."""
    weights = weights or DEFAULT_WEIGHTS
    h, w = img_bgr.shape[:2]
    model = load_model(weights)
    if model is not None:
        try:
            if tiling:
                raw = detect_tiled(model, img_bgr, conf, tile=int(tile_size))
                how = f"tiled inference ({int(tile_size)} px tiles, 20% overlap, per-class NMS)"
            else:
                raw = _predict(model, img_bgr, conf, imgsz=max(640, min(1280, max(h, w))))
                how = "full-image inference"
            dets = []
            for i, d in enumerate(raw, 1):
                x1, y1, x2, y2 = d["bbox"]
                dets.append({"id": i, "class_name": d["class_name"], "confidence": round(d["confidence"], 4),
                             "bbox": d["bbox"], "center_px": [(x1 + x2) / 2, (y1 + y2) / 2],
                             "source": f"YOLO pretrained ({weights})"})
            return {"status": "ok", "mode": "yolo",
                    "message": f"Real detections from pretrained {weights}, {how}; COCO classes filtered to "
                               f"{', '.join(SUPPORTED.values())}. COCO models are not trained for aerial views and can miss small objects.",
                    "detections": dets, "annotated_bgr": draw_detections(img_bgr, dets),
                    "counts": count_classes(dets)}
        except Exception as e:
            err = f"Inference failed: {type(e).__name__}: {e}"
    else:
        err = _ERRORS.get(weights) or "YOLO model unavailable"

    if allow_simulated and sim_objects:
        dets = []
        for i, o in enumerate(sim_objects, 1):
            cx, cy, bw, bh = o["cx"] * w, o["cy"] * h, o["w"] * w, o["h"] * h
            dets.append({"id": i, "class_name": o["cls"], "confidence": o["conf"],
                         "bbox": [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2],
                         "center_px": [cx, cy], "source": "SIMULATED"})
        return {"status": "simulated", "mode": "simulated",
                "message": f"SIMULATED DEMO DETECTIONS - NOT model predictions. Reason: {err}",
                "detections": dets, "annotated_bgr": draw_detections(img_bgr, dets),
                "counts": count_classes(dets)}

    return {"status": "unavailable", "mode": "unavailable",
            "message": f"Detection unavailable - no results produced. Reason: {err}. "
                       "Enable simulated demo detections in the sidebar to demo the workflow.",
            "detections": [], "annotated_bgr": img_bgr.copy(), "counts": {}}
