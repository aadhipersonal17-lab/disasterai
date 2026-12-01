from __future__ import annotations

from agents.base import BaseAgent
from modules.detection import detect_objects, model_status
from data.sample_data import SIM_OBJECTS


class VisionAgent(BaseAgent):
    name = "Vision Agent"
    role = "Receives imagery, detects supported objects, returns boxes + confidences."
    method = "Pretrained YOLO (Ultralytics) if available; otherwise unavailable / labelled simulation"

    def describe_inputs(self, ctx):
        h, w = ctx["image_bgr"].shape[:2]
        return {"image_size_px": f"{w}x{h}", "confidence_threshold": ctx["settings"]["conf"],
                "allow_simulated": ctx["settings"]["allow_simulated"], "model": model_status(ctx["settings"].get("yolo_weights")),
                "tiling": ctx["settings"].get("tiling", False)}

    def run(self, ctx):
        s = ctx["settings"]
        res = detect_objects(ctx["image_bgr"], conf=s["conf"], allow_simulated=s["allow_simulated"],
                             sim_objects=SIM_OBJECTS if ctx.get("is_demo_image") else None,
                             weights=s.get("yolo_weights"), tiling=s.get("tiling", False),
                             tile_size=s.get("tile_size", 640))
        summary = {"mode": res["mode"], "total_detections": len(res["detections"]), "counts": res["counts"]}
        expl = res["message"]
        return res, summary, expl
