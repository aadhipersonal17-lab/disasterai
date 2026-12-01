"""Orchestrator: runs the five agents in sequence, passing structured outputs along."""
from __future__ import annotations

from agents.vision_agent import VisionAgent
from agents.damage_agent import DamageAssessmentAgent
from agents.spatial_agent import SpatialIntelligenceAgent
from agents.priority_agent import EmergencyPriorityAgent
from agents.response_agent import EmergencyResponseAgent
from modules.detection import VEHICLE_CLASSES
from modules.georeferencing import GeoConfig
from data.sample_data import sim_facilities_latlon

PIPELINE = [("vision", VisionAgent), ("damage", DamageAssessmentAgent), ("spatial", SpatialIntelligenceAgent),
            ("priority", EmergencyPriorityAgent), ("response", EmergencyResponseAgent)]


def run_pipeline(image_bgr, meta: dict, settings: dict, before_bgr=None, is_demo_image=False,
                 facilities: list[dict] | None = None, on_step=None) -> dict:
    """Execute all agents. Returns ctx with each agent's full output + 'trace' list."""
    h, w = image_bgr.shape[:2]
    geo = GeoConfig(meta["lat"], meta["lon"], meta["footprint_m"], w, h)
    if facilities is None:
        facilities = sim_facilities_latlon(geo) if is_demo_image or settings.get("use_sim_facilities") else []
    ctx = {"image_bgr": image_bgr, "before_bgr": before_bgr, "meta": meta, "settings": settings,
           "geo": geo, "is_demo_image": is_demo_image, "facilities": facilities, "trace": []}
    for key, cls in PIPELINE:
        agent = cls()
        if on_step:
            on_step(agent.name)
        rec = agent.execute(ctx)
        ctx["trace"].append({k: v for k, v in rec.items() if k != "_full"})
        if rec["status"] != "completed":
            ctx["failed"] = agent.name
            break
        ctx[key] = rec["_full"]
    return ctx


def kpis(ctx: dict) -> dict:
    dets = ctx["priority"]["detections"]
    zones = ctx["priority"]["zones"]
    res = ctx["meta"]["resources"]
    return {
        "people": sum(d["class_name"] == "person" for d in dets),
        "vehicles": sum(d["class_name"] in VEHICLE_CLASSES for d in dets),
        "affected_areas": sum(z["possibly_affected"] for z in zones),
        "critical_locations": sum(z["priority_category"] == "Critical" for z in zones),
        "overall_risk": ctx["priority"]["overall_risk_score"],
        "overall_category": ctx["priority"]["overall_risk_category"],
        "resources": res,
    }
