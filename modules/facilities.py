"""Parse a user-supplied facilities CSV (real data supplied by the user; nothing is invented).

Required columns (case-insensitive): name, lat, lon.  Optional: type.
"""
from __future__ import annotations

import io

import pandas as pd

TEMPLATE = "name,type,lat,lon\nExample Hospital,hospital,13.0850,80.2650\n"


def parse_facilities_csv(data: bytes) -> tuple[list[dict], list[str]]:
    warnings: list[str] = []
    try:
        df = pd.read_csv(io.BytesIO(data))
    except Exception as e:
        return [], [f"Could not read CSV: {type(e).__name__}: {e}"]
    df.columns = [str(c).strip().lower() for c in df.columns]
    for need in ("name", "lat", "lon"):
        if need not in df.columns:
            return [], [f"Missing required column '{need}'. Expected: name,type,lat,lon"]
    out = []
    for i, r in df.iterrows():
        try:
            lat, lon = float(r["lat"]), float(r["lon"])
        except Exception:
            warnings.append(f"Row {i + 2}: lat/lon not numeric - skipped")
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            warnings.append(f"Row {i + 2}: lat/lon out of range - skipped")
            continue
        typ = str(r["type"]) if "type" in df.columns and pd.notna(r.get("type")) else "facility"
        out.append({"name": str(r["name"]), "type": typ, "lat": lat, "lon": lon, "simulated": False})
    if not out and not warnings:
        warnings.append("CSV contained no rows.")
    return out, warnings
