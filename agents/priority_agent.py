"""Emergency Priority Agent - transparent weighted scoring per zone (0-100)."""
from __future__ import annotations

import math

from agents.base import BaseAgent
from agents.damage_agent import risk_category

WEIGHTS = {"people": 0.35, "damage": 0.30, "accessibility": 0.15, "facility_distance": 0.10, "resource_gap": 0.10}


class EmergencyPriorityAgent(BaseAgent):
    name = "Emergency Priority Agent"
    role = "Scores and ranks zones 0-100 and explains each ranking."
    method = "Weighted rule-based scoring (no ML, no LLM)"

    def describe_inputs(self, ctx):
        return {"zones_in": len(ctx["spatial"]["zones"]), "weights": WEIGHTS,
                "resources": ctx["meta"]["resources"]}

    def run(self, ctx):
        zones = [dict(z) for z in ctx["spatial"]["zones"]]
        dets = [dict(d) for d in ctx["spatial"]["detections"]]
        res = ctx["meta"]["resources"]
        flooding_matters = ctx["meta"]["disaster_type"] in ("Flood", "Cyclone", "Other")
        for z in zones:
            p = 1 - math.exp(-z["people_count"] / 3.0)
            dmg = min(1.0, z["damage_score"] / 100.0)
            acc_risk = 1 - z["accessibility"]
            nf = z["nearest_facility"]
            dist = min(1.0, nf["distance_km"] / 2.0) if nf else 0.5  # unknown => neutral
            if flooding_matters and z["water_fraction"] >= 0.2 and res["boats"] == 0:
                gap = 1.0
            else:
                gap = min(1.0, z["people_count"] / max(1, res["teams"]))
            terms = {"people": p, "damage": dmg, "accessibility": acc_risk, "facility_distance": dist, "resource_gap": gap}
            score = 100 * sum(WEIGHTS[k] * v for k, v in terms.items())
            z["priority_score"] = round(score, 1)
            z["priority_category"] = risk_category(score)
            z["score_terms"] = {k: round(v, 3) for k, v in terms.items()}
            reasons = []
            if z["people_count"]:
                reasons.append(f"{z['people_count']} person detection(s) (counts may under-represent people present)")
            if z["water_fraction"] >= 0.15:
                reasons.append(f"~{z['water_fraction'] * 100:.0f}% of zone flagged as possible water (heuristic)")
            if z["accessibility"] < 0.6:
                reasons.append("reduced estimated accessibility (flood-extent proxy)")
            if nf:
                reasons.append(f"nearest facility {nf['distance_km']:.2f} km away" + (" (simulated)" if nf["simulated"] else ""))
            if z["vehicle_count"]:
                reasons.append(f"{z['vehicle_count']} vehicle detection(s) - possible stranded vehicles (unverified)")
            z["why"] = "; ".join(reasons) or "no notable indicators detected"
        zones.sort(key=lambda z: -z["priority_score"])
        for i, z in enumerate(zones, 1):
            z["rank"] = i
        zmap = {z["zone_id"]: z for z in zones}
        for d in dets:
            z = zmap.get(d["zone_id"])
            d["risk_category"] = z["priority_category"] if z else "Low"
            d["priority_score"] = z["priority_score"] if z else 0.0
        top3 = [z["priority_score"] for z in zones[:3]]
        overall = round(0.5 * ctx["damage"]["severity_score"] + 0.5 * (sum(top3) / max(1, len(top3))), 1)
        full = {"zones": zones, "detections": dets, "overall_risk_score": overall,
                "overall_risk_category": risk_category(overall), "weights": WEIGHTS}
        summary = {"overall_risk_score": overall, "overall_risk_category": risk_category(overall),
                   "top_zones": [(z["zone_id"], z["priority_score"], z["priority_category"]) for z in zones[:5]],
                   "critical_zones": sum(z["priority_category"] == "Critical" for z in zones)}
        expl = ("Score = 100 x (0.35 people + 0.30 damage + 0.15 inaccessibility + 0.10 facility distance + "
                "0.10 resource gap). Ranking is decision support only and must be reviewed by responders.")
        return full, summary, expl
