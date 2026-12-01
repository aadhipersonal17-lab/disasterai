"""Markdown disaster assessment report."""
from __future__ import annotations

from datetime import datetime, timezone

from agents.orchestrator import kpis
from modules.georeferencing import COORD_DISCLAIMER


def generate_report(ctx: dict) -> str:
    m, k = ctx["meta"], kpis(ctx)
    v, dm, pr, rs, sp = ctx["vision"], ctx["damage"], ctx["priority"], ctx["response"], ctx["spatial"]
    sim_det = v["mode"] == "simulated"
    sim_fac = bool(sp["facilities"]) and all(f.get("simulated") for f in sp["facilities"])
    L = []
    L.append(f"# Disaster Assessment Report - {m['disaster_type']}")
    L.append(f"*Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} UTC*\n")
    L.append(f"**Location:** {m['location_name']} ({m['lat']:.5f}, {m['lon']:.5f})  ")
    L.append(f"**Assumed image footprint width:** {m['footprint_m']:.0f} m\n")
    L.append("## Important limitations")
    L.append("- Agents are deterministic rule-based Python components, not an autonomous LLM system.")
    L.append("- Damage figures are HEURISTIC estimates (colour thresholds / image differencing), not verified damage detections.")
    L.append(f"- {COORD_DISCLAIMER}")
    L.append("- Routes, where shown, are straight-line indications, not verified safe routes.")
    if sim_det:
        L.append("- **Detections in this report are SIMULATED demo data, not model predictions.**")
    if sim_fac:
        L.append("- **Facilities in this report are SIMULATED placeholders, not real locations.**")
    L.append("\n## Key indicators")
    L.append(f"- People detected: {k['people']}\n- Vehicles detected: {k['vehicles']}\n- Possibly affected zones: {k['affected_areas']}")
    L.append(f"- Critical locations: {k['critical_locations']}\n- Overall risk score: {k['overall_risk']} ({k['overall_category']})")
    L.append("\n## Object detection")
    L.append(f"Mode: **{v['mode']}**. {v['message']}")
    L.append("Counts: " + (", ".join(f"{c}: {n}" for c, n in v["counts"].items()) or "none"))
    L.append("\n## Damage assessment (heuristic)")
    L.append(f"- Severity score: {dm['severity_score']} / 100 ({dm['risk_category']})")
    L.append(f"- Possible water coverage: {dm['water_fraction'] * 100:.1f}% of image")
    if dm["change_fraction"] is not None:
        L.append(f"- Visual change vs. before image: {dm['change_fraction'] * 100:.1f}%")
    L.append(f"- Approx. affected area: {dm['affected_area_km2']:.4f} km2")
    L.append("\n## Priority ranking")
    L.append("| Rank | Zone | Score | Category | People | Vehicles | Why |\n|---|---|---|---|---|---|---|")
    for z in pr["zones"][:10]:
        L.append(f"| {z['rank']} | {z['zone_id']} | {z['priority_score']} | {z['priority_category']} | "
                 f"{z['people_count']} | {z['vehicle_count']} | {z['why']} |")
    L.append("\n## Recommended response")
    L.extend(rs["action_plan"])
    L.append("\n| Zone | Teams | Boats | Med kits | Supplies |\n|---|---|---|---|---|")
    for d in rs["deployments"]:
        L.append(f"| {d['zone_id']} | {d['teams']} | {d['boats']} | {d['medkits']} | {d['supplies']} |")
    L.append(f"\nRemaining in reserve: {rs['remaining']}")
    L.append("\n## Agent execution trace")
    for t in ctx["trace"]:
        L.append(f"- **{t['agent']}** - {t['status']} ({t['duration_ms']} ms)")
    return "\n".join(L)
