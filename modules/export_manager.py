"""CSV / GeoJSON / image exports of detection records."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import cv2
import pandas as pd

from modules.georeferencing import COORD_DISCLAIMER

COLUMNS = ["id", "object_class", "confidence", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
           "est_latitude", "est_longitude", "coord_quality", "zone_id", "risk_category",
           "priority_score", "source", "timestamp_utc"]


def detections_to_df(ctx: dict, timestamp: str | None = None) -> pd.DataFrame:
    ts = timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for d in ctx["priority"]["detections"]:
        x1, y1, x2, y2 = d["bbox"]
        rows.append({"id": d["id"], "object_class": d["class_name"], "confidence": round(d["confidence"], 4),
                     "bbox_x1": round(x1, 1), "bbox_y1": round(y1, 1), "bbox_x2": round(x2, 1), "bbox_y2": round(y2, 1),
                     "est_latitude": round(d["lat"], 7), "est_longitude": round(d["lon"], 7),
                     "coord_quality": d.get("coord_quality", "approximate"), "zone_id": d["zone_id"],
                     "risk_category": d.get("risk_category"), "priority_score": d.get("priority_score"),
                     "source": d["source"], "timestamp_utc": ts})
    return pd.DataFrame(rows, columns=COLUMNS)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def to_geojson_str(df: pd.DataFrame, ctx: dict | None = None) -> str:
    feats = []
    for r in df.to_dict("records"):
        props = {k: (None if pd.isna(v) else v) for k, v in r.items() if k not in ("est_latitude", "est_longitude")}
        feats.append({"type": "Feature",
                      "geometry": {"type": "Point", "coordinates": [r["est_longitude"], r["est_latitude"]]},
                      "properties": props})
    fc = {"type": "FeatureCollection", "features": feats,
          "properties": {"coordinate_note": COORD_DISCLAIMER,
                         "contains_simulated_detections": bool((df["source"] == "SIMULATED").any()) if len(df) else False}}
    return json.dumps(fc, indent=2, default=str)


def zones_to_df(ctx: dict) -> pd.DataFrame:
    rows = [{"rank": z["rank"], "zone_id": z["zone_id"], "priority_score": z["priority_score"],
             "category": z["priority_category"], "people": z["people_count"], "vehicles": z["vehicle_count"],
             "water_pct_heuristic": round(z["water_fraction"] * 100, 1), "accessibility_proxy": z["accessibility"],
             "why": z["why"]} for z in ctx["priority"]["zones"]]
    return pd.DataFrame(rows)


def image_to_png_bytes(img_bgr) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    return buf.tobytes() if ok else b""
