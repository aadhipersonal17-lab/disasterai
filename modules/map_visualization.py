"""Interactive Folium map. Base tiles need internet; markers/overlays do not."""
from __future__ import annotations

from modules.detection import VEHICLE_CLASSES

try:
    import folium
except Exception:  # pragma: no cover
    folium = None

RISK_COLORS = {"Critical": "#e63946", "High": "#fb8500", "Medium": "#f4d03f", "Low": "#2dc653"}
FOLIUM_ICON = {"Critical": "red", "High": "orange", "Medium": "beige", "Low": "green"}

LEGEND = """
<div style="position: fixed; bottom: 24px; left: 24px; z-index: 9999; background: rgba(10,25,47,.92);
 color:#e6edf7; padding:10px 14px; border-radius:8px; font-size:12px; border:1px solid #234;">
<b>Severity</b><br>
<span style="color:#e63946">&#9679;</span> Critical &nbsp;<span style="color:#fb8500">&#9679;</span> High<br>
<span style="color:#f4d03f">&#9679;</span> Medium &nbsp;&nbsp;<span style="color:#2dc653">&#9679;</span> Low<br>
<b>Layers</b><br>&#9679; person &nbsp;&#9632; vehicle &nbsp;&#9650; facility (blue) &nbsp;&#9733; response site<br>
<span style="opacity:.8">Coordinates approximate.<br>Dashed lines: straight-line, not roads.</span></div>
"""


def build_map(ctx: dict):
    if folium is None:
        return None
    m = ctx["meta"]
    geo = ctx["geo"]
    fmap = folium.Map(location=[m["lat"], m["lon"]], zoom_start=16, tiles="OpenStreetMap", control_scale=True)
    folium.Rectangle(bounds=geo.bounds(), color="#4cc9f0", weight=1, fill=False,
                     tooltip="Assumed image footprint (user-configured)").add_to(fmap)

    g_zones = folium.FeatureGroup(name="Affected / priority zones")
    for z in ctx["priority"]["zones"]:
        col = RISK_COLORS[z["priority_category"]]
        show = z["priority_score"] >= 25 or z["possibly_affected"]
        folium.Polygon(z["corners"], color=col, weight=1, fill=True, fill_color=col,
                       fill_opacity=0.35 if show else 0.08,
                       popup=folium.Popup(f"<b>{z['zone_id']}</b> rank {z['rank']}<br>Priority {z['priority_score']} "
                                          f"({z['priority_category']})<br>People {z['people_count']}, vehicles {z['vehicle_count']}<br>"
                                          f"Water (heuristic) {z['water_fraction'] * 100:.0f}%<br><i>{z['why']}</i>", max_width=300)).add_to(g_zones)
    g_zones.add_to(fmap)

    g_people = folium.FeatureGroup(name="Detected people")
    g_veh = folium.FeatureGroup(name="Detected vehicles")
    for d in ctx["priority"]["detections"]:
        col = RISK_COLORS.get(d.get("risk_category", "Low"), "#2dc653")
        sim = " [SIMULATED]" if d["source"] == "SIMULATED" else ""
        html = (f"<b>{d['class_name']}{sim}</b><br>conf {d['confidence']:.2f}<br>zone {d['zone_id']} - {d.get('risk_category')}<br>"
                f"approx ({d['lat']:.6f}, {d['lon']:.6f})<br>source: {d['source']}")
        if d["class_name"] == "person":
            folium.CircleMarker([d["lat"], d["lon"]], radius=6, color="#111", weight=1, fill=True, fill_color=col,
                                fill_opacity=0.95, popup=folium.Popup(html, max_width=260)).add_to(g_people)
        elif d["class_name"] in VEHICLE_CLASSES:
            folium.RegularPolygonMarker([d["lat"], d["lon"]], number_of_sides=4, radius=7, color="#111",
                                        fill_color=col, fill_opacity=0.95,
                                        popup=folium.Popup(html, max_width=260)).add_to(g_veh) \
                if hasattr(folium, "RegularPolygonMarker") else \
                folium.CircleMarker([d["lat"], d["lon"]], radius=5, color="#111", fill=True, fill_color=col,
                                    popup=folium.Popup(html, max_width=260)).add_to(g_veh)
    g_people.add_to(fmap)
    g_veh.add_to(fmap)

    g_fac = folium.FeatureGroup(name="Emergency facilities")
    for f in ctx["spatial"]["facilities"]:
        tag = " (SIMULATED placeholder)" if f.get("simulated") else ""
        folium.Marker([f["lat"], f["lon"]], icon=folium.Icon(color="blue", icon="plus-sign"),
                      popup=f"<b>{f['name']}</b><br>{f['type']}{tag}").add_to(g_fac)
    g_fac.add_to(fmap)

    g_resp = folium.FeatureGroup(name="Rescue locations")
    for d in ctx["response"]["deployments"]:
        folium.Marker([d["lat"], d["lon"]], icon=folium.Icon(color=FOLIUM_ICON[d["priority_category"]], icon="star"),
                      popup=folium.Popup(f"<b>Rescue site {d['zone_id']}</b> (rank {d['rank']})<br>Teams {d['teams']}, boats {d['boats']}, "
                                         f"kits {d['medkits']}, supplies {d['supplies']}", max_width=280)).add_to(g_resp)
    for r in ctx["response"]["routes"]:
        folium.PolyLine(r["coords"], color="#ffd166", weight=2, dash_array="6",
                        tooltip=f"{r['zone_id']} -> {r['to']}: {r['km']} km straight line. {r['warning']}").add_to(g_resp)
    g_resp.add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)
    fmap.get_root().html.add_child(folium.Element(LEGEND))
    return fmap
