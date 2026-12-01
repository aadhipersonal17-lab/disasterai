"""Spatial Intelligence Agent - georeferences detections/zones and relates them to facilities.

Facilities: no online geographic data source is queried (must run offline, no keys).
Demo facilities are SIMULATED and labelled so. Users may supply their own facilities
list in ctx['facilities'] (real data) - none are invented here.
Accessibility is a HEURISTIC proxy (less flooded surface => more accessible); no road
network or hazard data is used, so nothing here is a verified or safe route.
"""
from __future__ import annotations

from agents.base import BaseAgent
from modules.georeferencing import haversine_km, COORD_DISCLAIMER
from modules.detection import VEHICLE_CLASSES


class SpatialIntelligenceAgent(BaseAgent):
    name = "Spatial Intelligence Agent"
    role = "Estimates coordinates, maps detections to zones, assesses facilities and accessibility."
    method = "Approximate pixel->lat/lon mapping + haversine distance + heuristic accessibility"

    def describe_inputs(self, ctx):
        g = ctx["geo"]
        return {"centre": [g.lat, g.lon], "footprint_width_m": g.footprint_width_m,
                "m_per_px": round(g.m_per_px, 4), "detections_in": len(ctx["vision"]["detections"]),
                "zones_in": len(ctx["damage"]["zones"]), "facilities_known": len(ctx.get("facilities", []))}

    def run(self, ctx):
        geo = ctx["geo"]
        dets = [dict(d) for d in ctx["vision"]["detections"]]
        zones = [dict(z) for z in ctx["damage"]["zones"]]
        facilities = ctx.get("facilities", [])
        n = ctx["settings"]["grid_n"]
        h, w = ctx["image_bgr"].shape[:2]

        for d in dets:
            cx, cy = d["center_px"]
            d["lat"], d["lon"] = geo.pixel_to_latlon(cx, cy)
            r = min(n - 1, max(0, int(cy / (h / n))))
            c = min(n - 1, max(0, int(cx / (w / n))))
            d["zone_id"] = f"Z{r + 1}{c + 1}"
            d["coord_quality"] = "approximate"

        for z in zones:
            x0, y0, x1, y1 = z["bbox_px"]
            z["center_lat"], z["center_lon"] = geo.pixel_to_latlon((x0 + x1) / 2, (y0 + y1) / 2)
            z["corners"] = [list(geo.pixel_to_latlon(x, y)) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
            zd = [d for d in dets if d["zone_id"] == z["zone_id"]]
            z["people_count"] = sum(d["class_name"] == "person" for d in zd)
            z["vehicle_count"] = sum(d["class_name"] in VEHICLE_CLASSES for d in zd)
            z["accessibility"] = round(max(0.0, 1.0 - 0.8 * z["water_fraction"]), 3)  # heuristic proxy
            if facilities:
                best = min(facilities, key=lambda f: haversine_km(z["center_lat"], z["center_lon"], f["lat"], f["lon"]))
                z["nearest_facility"] = {"name": best["name"], "type": best["type"], "simulated": best.get("simulated", False),
                                         "distance_km": round(haversine_km(z["center_lat"], z["center_lon"], best["lat"], best["lon"]), 3)}
            else:
                z["nearest_facility"] = None

        # Candidate staging areas: driest, least-changed zones (heuristic, unverified).
        dry = sorted(zones, key=lambda z: (z["water_fraction"], z["change_fraction"]))[:2]
        staging = [{"zone_id": z["zone_id"], "lat": z["center_lat"], "lon": z["center_lon"],
                    "label": f"Candidate staging area in {z['zone_id']} (heuristic: lowest detected water; unverified)"}
                   for z in dry]
        full = {"detections": dets, "zones": zones, "facilities": facilities, "staging": staging,
                "disclaimer": COORD_DISCLAIMER}
        summary = {"detections_georeferenced": len(dets), "zones": len(zones),
                   "facilities_considered": len(facilities),
                   "facilities_are_simulated": bool(facilities and all(f.get("simulated") for f in facilities)),
                   "staging_candidates": [s["zone_id"] for s in staging], "coordinates": "approximate"}
        expl = (COORD_DISCLAIMER + " Accessibility is a flood-extent proxy, not road data. "
                + ("Facilities shown are SIMULATED demo placeholders." if summary["facilities_are_simulated"]
                   else "No facility data supplied." if not facilities else "User-supplied facilities used."))
        return full, summary, expl
