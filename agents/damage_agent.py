"""Damage Assessment Agent - classical image processing only.

ALL outputs are HEURISTIC estimates from colour thresholds / image differencing.
They are not verified damage detections and not a trained segmentation model.
"""
from __future__ import annotations

import cv2
import numpy as np

from agents.base import BaseAgent

HEURISTIC_NOTE = ("HEURISTIC estimate from colour thresholding and image differencing; "
                  "NOT verified damage detection. Needs ground validation.")


def risk_category(score: float) -> str:
    if score < 25:
        return "Low"
    if score < 50:
        return "Medium"
    if score < 75:
        return "High"
    return "Critical"


def water_mask(img_bgr: np.ndarray, include_muddy: bool = False) -> np.ndarray:
    """Possible flood-water pixels: blue/cyan hue band (+ optional muddy brown band)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img_bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (85, 40, 40), (135, 255, 255))
    if include_muddy:
        m |= cv2.inRange(hsv, (8, 60, 70), (25, 170, 200))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m


def change_mask(before: np.ndarray, after: np.ndarray, thresh: int = 40) -> np.ndarray:
    b = cv2.resize(before, (after.shape[1], after.shape[0]))
    d = cv2.absdiff(cv2.GaussianBlur(b, (5, 5), 0), cv2.GaussianBlur(after, (5, 5), 0))
    g = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(g, thresh, 255, cv2.THRESH_BINARY)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def overlay(img: np.ndarray, wmask: np.ndarray, cmask: np.ndarray | None) -> np.ndarray:
    out = img.copy()
    layer = out.copy()
    layer[wmask > 0] = (255, 120, 0)
    out = cv2.addWeighted(layer, 0.45, out, 0.55, 0)
    if cmask is not None:
        cnts, _ = cv2.findContours(cmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (0, 200, 255), 1)
    return out


class DamageAssessmentAgent(BaseAgent):
    name = "Damage Assessment Agent"
    role = "Estimates possible flood extent, visual change and severity; splits scene into grid zones."
    method = "OpenCV HSV thresholding + before/after differencing (heuristic)"

    def describe_inputs(self, ctx):
        s = ctx["settings"]
        return {"has_before_image": ctx.get("before_bgr") is not None, "grid": f"{s['grid_n']}x{s['grid_n']}",
                "include_muddy_water_range": s["include_muddy"],
                "footprint_width_m": ctx["meta"]["footprint_m"],
                "vision_detections_available": len(ctx.get("vision", {}).get("detections", []))}

    def run(self, ctx):
        img, before = ctx["image_bgr"], ctx.get("before_bgr")
        s, geo = ctx["settings"], ctx["geo"]
        h, w = img.shape[:2]
        wm = water_mask(img, s["include_muddy"])
        cm = change_mask(before, img) if before is not None else None
        water_frac = float((wm > 0).mean())
        change_frac = float((cm > 0).mean()) if cm is not None else None
        new_water_frac = None
        if before is not None:
            bw = water_mask(cv2.resize(before, (w, h)), s["include_muddy"])
            new_water_frac = float(((wm > 0) & (bw == 0)).mean())

        score = 100.0 * (1.8 * water_frac + (0.6 * change_frac if change_frac is not None else 0.0))
        score = float(min(100.0, score))
        area_km2 = float((wm > 0).sum()) * geo.m_per_px ** 2 / 1e6

        n = s["grid_n"]
        zones = []
        zh, zw = h / n, w / n
        for r in range(n):
            for c in range(n):
                y0, y1, x0, x1 = int(r * zh), int((r + 1) * zh), int(c * zw), int((c + 1) * zw)
                wf = float((wm[y0:y1, x0:x1] > 0).mean())
                cf = float((cm[y0:y1, x0:x1] > 0).mean()) if cm is not None else 0.0
                dz = min(100.0, 100.0 * (1.8 * wf + 0.6 * cf))
                zones.append({"zone_id": f"Z{r + 1}{c + 1}", "row": r, "col": c,
                              "bbox_px": [x0, y0, x1, y1], "water_fraction": round(wf, 4),
                              "change_fraction": round(cf, 4), "damage_score": round(dz, 1),
                              "damage_category": risk_category(dz),
                              "possibly_affected": wf >= 0.15 or cf >= 0.15})
        full = {
            "water_fraction": water_frac, "change_fraction": change_frac, "new_water_fraction": new_water_frac,
            "affected_area_km2": area_km2, "severity_score": round(score, 1),
            "risk_category": risk_category(score), "zones": zones,
            "water_mask": wm, "change_mask": cm,
            "overlay_bgr": overlay(img, wm, cm), "note": HEURISTIC_NOTE,
        }
        summary = {"severity_score": full["severity_score"], "risk_category": full["risk_category"],
                   "possible_water_pct": round(water_frac * 100, 1),
                   "visual_change_pct": None if change_frac is None else round(change_frac * 100, 1),
                   "affected_area_km2_approx": round(area_km2, 4),
                   "possibly_affected_zones": sum(z["possibly_affected"] for z in zones),
                   "verified": False}
        expl = (f"{HEURISTIC_NOTE} Possible water covers {water_frac * 100:.1f}% of the image"
                + (f"; {change_frac * 100:.1f}% of pixels changed vs. the before image." if change_frac is not None
                   else "; no before image supplied, so no change analysis.")
                + " Area uses the user-configured footprint (approximate).")
        return full, summary, expl
