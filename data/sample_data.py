"""Built-in demo data. EVERYTHING here is SIMULATED / synthetic."""
from __future__ import annotations

import cv2
import numpy as np

DEMO_SCENARIO = {
    "disaster_type": "Flood",
    "location_name": "Demo Floodplain (SIMULATED scenario)",
    "lat": 13.0827,
    "lon": 80.2707,
    "footprint_m": 500.0,
    "teams": 6, "boats": 4, "medkits": 40, "supplies": 120,
}

# Simulated objects, relative coordinates (cx, cy, w, h). Drawn onto the synthetic
# image so simulated boxes line up. A real YOLO model is NOT expected to detect them.
SIM_OBJECTS = [
    {"cls": "person", "cx": 0.62, "cy": 0.70, "w": 0.020, "h": 0.045, "conf": 0.91},
    {"cls": "person", "cx": 0.66, "cy": 0.73, "w": 0.020, "h": 0.045, "conf": 0.88},
    {"cls": "person", "cx": 0.64, "cy": 0.78, "w": 0.020, "h": 0.045, "conf": 0.84},
    {"cls": "person", "cx": 0.30, "cy": 0.62, "w": 0.020, "h": 0.045, "conf": 0.80},
    {"cls": "person", "cx": 0.33, "cy": 0.66, "w": 0.020, "h": 0.045, "conf": 0.77},
    {"cls": "person", "cx": 0.82, "cy": 0.30, "w": 0.020, "h": 0.045, "conf": 0.86},
    {"cls": "person", "cx": 0.15, "cy": 0.25, "w": 0.020, "h": 0.045, "conf": 0.72},
    {"cls": "car", "cx": 0.45, "cy": 0.82, "w": 0.060, "h": 0.045, "conf": 0.93},
    {"cls": "car", "cx": 0.55, "cy": 0.58, "w": 0.060, "h": 0.045, "conf": 0.89},
    {"cls": "truck", "cx": 0.78, "cy": 0.62, "w": 0.090, "h": 0.060, "conf": 0.85},
    {"cls": "bus", "cx": 0.25, "cy": 0.45, "w": 0.110, "h": 0.060, "conf": 0.90},
    {"cls": "car", "cx": 0.70, "cy": 0.20, "w": 0.060, "h": 0.045, "conf": 0.87},
    {"cls": "motorcycle", "cx": 0.40, "cy": 0.70, "w": 0.030, "h": 0.040, "conf": 0.69},
    {"cls": "boat", "cx": 0.50, "cy": 0.90, "w": 0.080, "h": 0.040, "conf": 0.78},
]

# Facility offsets (east_m, north_m) from the scenario centre. SIMULATED, not real places.
SIM_FACILITIES = [
    {"name": "SIMULATED Field Hospital A", "type": "hospital", "east_m": -620, "north_m": 380},
    {"name": "SIMULATED Relief Shelter B", "type": "shelter", "east_m": 540, "north_m": 260},
    {"name": "SIMULATED Fire & Rescue Post C", "type": "fire_station", "east_m": 150, "north_m": -700},
]


def _land(h, w, rng):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (70, 130, 80)  # green fields (BGR)
    noise = rng.integers(-14, 14, (h, w, 1)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.rectangle(img, (0, int(h * 0.08)), (w, int(h * 0.14)), (120, 120, 125), -1)       # road
    cv2.rectangle(img, (int(w * 0.48), 0), (int(w * 0.53), h), (115, 115, 120), -1)         # road
    for (x, y, bw, bh) in [(.08, .20, .09, .08), (.18, .20, .07, .06), (.30, .18, .08, .08),
                           (.60, .20, .09, .09), (.72, .22, .08, .07), (.84, .18, .09, .09),
                           (.10, .50, .08, .08), (.60, .45, .09, .08), (.80, .50, .09, .08)]:
        cv2.rectangle(img, (int(x * w), int(y * h)), (int((x + bw) * w), int((y + bh) * h)), (90, 90, 175), -1)
    return img


def make_sample_images(w: int = 960, h: int = 640, seed: int = 7):
    """Return (before_bgr, after_bgr): synthetic aerial scene without / with flood water."""
    rng = np.random.default_rng(seed)
    before = _land(h, w, rng)
    after = before.copy()
    water = np.zeros((h, w), np.uint8)
    pts = np.array([[0, int(h * .52)], [int(w * .25), int(h * .46)], [int(w * .5), int(h * .55)],
                    [int(w * .8), int(h * .50)], [w, int(h * .56)], [w, h], [0, h]], np.int32)
    cv2.fillPoly(water, [pts], 255)
    cv2.circle(water, (int(w * .85), int(h * .30)), int(h * .10), 255, -1)
    water = cv2.GaussianBlur(water, (0, 0), 3)
    layer = np.zeros_like(after)
    layer[:] = (175, 125, 62)  # blue-ish flood water (BGR)
    layer = np.clip(layer.astype(np.int16) + rng.integers(-10, 10, (h, w, 1)), 0, 255).astype(np.uint8)
    a = (water.astype(np.float32) / 255.0 * 0.92)[..., None]
    after = (after * (1 - a) + layer * a).astype(np.uint8)
    for o in SIM_OBJECTS:  # crude stand-ins so simulated boxes line up
        cx, cy, bw, bh = int(o["cx"] * w), int(o["cy"] * h), int(o["w"] * w), int(o["h"] * h)
        col = {"person": (40, 60, 230), "car": (210, 210, 210), "truck": (40, 150, 230),
               "bus": (40, 200, 230), "motorcycle": (30, 30, 30), "boat": (240, 240, 240)}[o["cls"]]
        if o["cls"] == "person":
            cv2.circle(after, (cx, cy), max(3, bw // 2), col, -1)
        else:
            cv2.rectangle(after, (cx - bw // 2, cy - bh // 2), (cx + bw // 2, cy + bh // 2), col, -1)
    cv2.putText(after, "SYNTHETIC DEMO IMAGE", (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(before, "SYNTHETIC DEMO IMAGE (before)", (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return before, after


def sim_facilities_latlon(geo):
    out = []
    for f in SIM_FACILITIES:
        lat, lon = geo.offset_m_to_latlon(f["east_m"], f["north_m"])
        out.append({"name": f["name"], "type": f["type"], "lat": lat, "lon": lon, "simulated": True})
    return out
