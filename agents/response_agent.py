"""Emergency Response Agent - allocates resources and drafts an action plan."""
from __future__ import annotations

from agents.base import BaseAgent
from modules.georeferencing import haversine_km


def allocate(total: int, weights: list[float]) -> list[int]:
    """Largest-remainder proportional allocation; sums to `total` if any weight > 0."""
    sw = sum(weights)
    if total <= 0 or sw <= 0:
        return [0] * len(weights)
    raw = [total * w / sw for w in weights]
    base = [int(r) for r in raw]
    left = total - sum(base)
    order = sorted(range(len(weights)), key=lambda i: -(raw[i] - base[i]))
    for i in order[:left]:
        base[i] += 1
    return base


class EmergencyResponseAgent(BaseAgent):
    name = "Emergency Response Agent"
    role = "Allocates teams, boats, kits and supplies to priority zones and writes an action plan."
    method = "Proportional allocation rules (deterministic)"

    def describe_inputs(self, ctx):
        top = ctx["priority"]["zones"][:3]
        return {"top_priority_zones": [z["zone_id"] for z in top], "resources": ctx["meta"]["resources"]}

    def run(self, ctx):
        res = ctx["meta"]["resources"]
        dtype = ctx["meta"]["disaster_type"]
        zones = ctx["priority"]["zones"]
        targets = [z for z in zones if z["priority_score"] >= 25][:6] or zones[:3]
        scores = [z["priority_score"] for z in targets]
        teams = allocate(res["teams"], scores)
        boats_ok = dtype in ("Flood", "Cyclone", "Other")
        boats = allocate(res["boats"], [z["priority_score"] if z["water_fraction"] >= 0.15 else 0 for z in targets]) if boats_ok else [0] * len(targets)
        kit_w = [z["people_count"] + z["priority_score"] / 100 for z in targets]
        kits = allocate(res["medkits"], kit_w)
        sup = allocate(res["supplies"], kit_w)
        deployments, routes = [], []
        for z, t, b, k, s in zip(targets, teams, boats, kits, sup):
            acts = []
            if t:
                acts.append(f"Send {t} rescue team(s) to {z['zone_id']} for ground/aerial verification and search")
            if b:
                acts.append(f"Assign {b} boat(s) (possible flooded surface; confirm depth/current on site)")
            if k:
                acts.append(f"Provide {k} medical kit(s)")
            if s:
                acts.append(f"Provide {s} food/water supply unit(s)")
            if z["vehicle_count"]:
                acts.append("Check detected vehicles for stranded occupants")
            nf = z["nearest_facility"]
            if nf:
                acts.append(f"Plan evacuation/hand-over toward {nf['name']}" + (" [SIMULATED facility]" if nf["simulated"] else ""))
                f = next((f for f in ctx["spatial"]["facilities"] if f["name"] == nf["name"]), None)
                if f:
                    routes.append({"zone_id": z["zone_id"], "to": nf["name"],
                                   "coords": [[z["center_lat"], z["center_lon"]], [f["lat"], f["lon"]]],
                                   "km": round(haversine_km(z["center_lat"], z["center_lon"], f["lat"], f["lon"]), 3),
                                   "type": "straight-line indication",
                                   "warning": "NOT a road route; no road-network or hazard data used. Not verified safe."})
            deployments.append({"zone_id": z["zone_id"], "rank": z["rank"], "priority_score": z["priority_score"],
                                "priority_category": z["priority_category"], "teams": t, "boats": b,
                                "medkits": k, "supplies": s, "actions": acts, "rationale": z["why"],
                                "lat": z["center_lat"], "lon": z["center_lon"]})
        used = {k: sum(d[k] for d in deployments) for k in ("teams", "boats", "medkits", "supplies")}
        remaining = {"teams": res["teams"] - used["teams"], "boats": res["boats"] - used["boats"],
                     "medkits": res["medkits"] - used["medkits"], "supplies": res["supplies"] - used["supplies"]}
        plan = ["1. Treat all findings as decision support; dispatch verification before committing scarce assets."]
        for i, d in enumerate(deployments[:3], 2):
            plan.append(f"{i}. PRIORITY {d['rank']} - {d['zone_id']} ({d['priority_category']}, {d['priority_score']}): "
                        + "; ".join(d["actions"][:3]))
        plan.append(f"{len(plan) + 1}. Hold remaining resources in reserve: {remaining}.")
        plan.append(f"{len(plan) + 1}. Re-run the analysis when new imagery is available.")
        full = {"deployments": deployments, "routes": routes, "allocated": used, "remaining": remaining,
                "action_plan": plan, "staging": ctx["spatial"]["staging"]}
        summary = {"zones_with_deployments": len(deployments), "allocated": used, "remaining": remaining,
                   "routes": "straight-line indications only (no road data)"}
        expl = ("Resources are split in proportion to zone priority scores; boats only go to zones with possible "
                "flooded surface and only for flood-type events. Routes are straight lines, not verified safe routes.")
        return full, summary, expl
