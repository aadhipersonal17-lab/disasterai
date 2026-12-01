"""Disaster Command Center - Streamlit dashboard (Google Maps edition).

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

try:
    import plotly.graph_objects as go
except Exception:  # pragma: no cover
    go = None
try:
    from streamlit_folium import st_folium
except Exception:  # pragma: no cover
    st_folium = None

from agents import run_pipeline, kpis
from agents.priority_agent import WEIGHTS
from data.sample_data import DEMO_SCENARIO, make_sample_images
from modules.detection import model_status
from modules.facilities import parse_facilities_csv, TEMPLATE
from modules.export_manager import detections_to_df, to_csv_bytes, to_geojson_str, zones_to_df, image_to_png_bytes
from modules.google_map import build_command_map_html, build_preview_html, data_uri, geocode
from modules.map_visualization import build_map, folium
from modules.report_generator import generate_report
from modules.ui_components import (SEV_COLOR, chip, compare_slider_html, kpi_card, notice, pipeline_html,
                                   priority_row, esc)
from modules.video_processing import process_video

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
os.makedirs(OUT, exist_ok=True)

st.set_page_config(page_title="Disaster Command Center", page_icon="🛰️", layout="wide", initial_sidebar_state="collapsed")
with open(os.path.join(BASE, "assets", "styles.css"), encoding="utf-8") as _f:
    st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

PAGES = ["Setup", "Overview", "Live map", "Detection", "Damage", "Agents", "Response", "Reports"]
TONE = {"Critical": "crit", "High": "high", "Medium": "med", "Low": "low"}

DEFAULTS = {"nav": "Setup", "disaster_type": "Flood", "loc_name": "My Location", "lat": 13.0827, "lon": 80.2707,
            "footprint": 500.0, "teams": 5, "boats": 2, "medkits": 20, "supplies": 60, "place_query": "",
            "conf": 0.25, "grid_n": 4, "yolo_model": "yolov8s.pt", "yolo_custom": "", "tiling": True, "tile_size": 640,
            "allow_sim": False, "muddy": False, "gmaps_key": "", "run_id": 0, "last_after_sig": None,
            "img_after": None, "img_before": None, "video_bytes": None, "is_demo": False, "result": None, "facilities": None}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)
    st.session_state[_k] = st.session_state[_k]  # widgets on other pages are not rendered; keep their values alive
ss = st.session_state


# ------------------------------------------------------------------ helpers
def stretch(fn, *a, **kw):
    """Full-width widget across Streamlit versions (width='stretch' is new; use_container_width is old)."""
    try:
        return fn(*a, width="stretch", **kw)
    except Exception:
        return fn(*a, use_container_width=True, **kw)


def decode(b: bytes | None):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) if b else None


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def png(img):
    return image_to_png_bytes(img)


def api_key() -> str:
    k = (ss.get("gmaps_key") or "").strip()
    if k:
        return k
    k = os.environ.get("GOOGLE_MAPS_API_KEY", "").strip()
    if k:
        return k
    try:
        return str(st.secrets.get("GOOGLE_MAPS_API_KEY", "")).strip()
    except Exception:
        return ""


def go_to(page: str):
    ss.nav = page


def request_run():
    ss.pending_run = True


def load_demo():
    before, after = make_sample_images()
    ss.img_before, ss.img_after = png(before), png(after)
    d = DEMO_SCENARIO
    ss.update(disaster_type=d["disaster_type"], loc_name=d["location_name"], lat=d["lat"], lon=d["lon"],
              footprint=d["footprint_m"], teams=d["teams"], boats=d["boats"], medkits=d["medkits"],
              supplies=d["supplies"], allow_sim=True, is_demo=True, pending_run=True)


def find_place():
    res, err = geocode(ss.place_query, api_key())
    if res:
        ss.lat, ss.lon, ss.loc_name = res["lat"], res["lon"], res["name"][:80]
        ss.geo_msg = ("ok", f"Moved to {res['name']}")
    else:
        ss.geo_msg = ("warn", err)


def run_analysis() -> bool:
    after = decode(ss.img_after)
    if after is None:
        st.error("Add an image on the Setup page, or load the demo scene, then run again.")
        return False
    meta = {"disaster_type": ss.disaster_type, "location_name": ss.loc_name, "lat": float(ss.lat), "lon": float(ss.lon),
            "footprint_m": float(ss.footprint),
            "resources": {"teams": int(ss.teams), "boats": int(ss.boats), "medkits": int(ss.medkits), "supplies": int(ss.supplies)}}
    settings = {"yolo_weights": (ss.yolo_custom.strip() or ss.yolo_model), "tiling": bool(ss.tiling),
                "tile_size": int(ss.tile_size), "conf": float(ss.conf), "allow_simulated": bool(ss.allow_sim),
                "grid_n": int(ss.grid_n), "include_muddy": bool(ss.muddy), "use_sim_facilities": bool(ss.allow_sim)}
    with st.status("Running the five agents", expanded=True) as status:
        ctx = run_pipeline(after, meta, settings, before_bgr=decode(ss.img_before), is_demo_image=bool(ss.is_demo),
                           facilities=ss.facilities or None,
                           on_step=lambda name: st.write(f"{name} is working..."))
        ss.result = ctx
        ss.run_id += 1
        if ctx.get("failed"):
            status.update(label=f"Stopped at {ctx['failed']}", state="error")
            st.error(ctx["trace"][-1]["explanation"])
            return False
        status.update(label="Analysis complete", state="complete", expanded=False)
    return True


# ------------------------------------------------------------------ run (before the nav widget so we can jump pages)
top = st.container()
run_box = st.container()
if ss.pop("pending_run", False):
    with run_box:
        if run_analysis():
            ss.nav = "Live map"

ctx = ss.result
ms = model_status(ss.yolo_custom.strip() or ss.yolo_model)

# ------------------------------------------------------------------ top bar
with top:
    pills = [f'<span class="pill {"on" if ms["available"] else "off"}"><i></i>{"YOLO ready" if ms["available"] else "YOLO unavailable"}</span>',
             f'<span class="pill {"on" if api_key() else "off"}"><i></i>{"Google Maps key set" if api_key() else "No Google Maps key"}</span>']
    if ctx and not ctx.get("failed") and ctx["vision"]["mode"] == "simulated":
        pills.append('<span class="pill sim"><i></i>Simulated demo data</span>')
    st.markdown(
        '<div class="topbar"><div class="brand"><div class="mark"><svg viewBox="0 0 24 24" fill="none" stroke="#0F2A38" stroke-width="2.2" '
        'stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/></svg></div>'
        '<div><div class="t">Disaster Command Center</div><div class="s">Aerial assessment, priority ranking and response planning</div></div></div>'
        f'<div class="status">{"".join(pills)}</div></div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ navigation
if hasattr(st, "segmented_control"):
    st.segmented_control("Page", PAGES, selection_mode="single", key="nav", label_visibility="collapsed")
else:  # older Streamlit
    st.radio("Page", PAGES, key="nav", horizontal=True, label_visibility="collapsed")
page = ss.nav if ss.nav in PAGES else "Setup"


def need_result() -> bool:
    if ctx is None or ctx.get("failed"):
        st.markdown(notice("info", "<b>No analysis yet.</b> Load the demo scene to see everything working, or add your own imagery in Setup."),
                    unsafe_allow_html=True)
        a, b, _ = st.columns([1, 1, 3])
        a.button("Load demo scene", on_click=load_demo, type="primary", key=f"ed_{page}")
        b.button("Open Setup", on_click=go_to, args=("Setup",), key=f"es_{page}")
        return True
    return False


def banners():
    if ctx["vision"]["mode"] == "simulated":
        st.markdown(notice("sim", "<b>Simulated data.</b> Detections and facilities are demo placeholders, not model predictions or real places."), unsafe_allow_html=True)
    elif ctx["vision"]["mode"] == "unavailable":
        st.markdown(notice("warn", f"<b>Detection unavailable.</b> {esc(ctx['vision']['message'])}"), unsafe_allow_html=True)


def style_fig(fig, height=320):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family="IBM Plex Sans, sans-serif", color="#14202B"),
                      height=height, margin=dict(t=44, b=24, l=10, r=10))
    return fig


# ================================================================== SETUP
if page == "Setup":
    st.markdown(
        '<div class="hero"><div><h2>Find out where help is needed first</h2>'
        '<p>Add a drone or satellite image of the affected area. Five agents detect people and vehicles, estimate flooding and damage, '
        'place everything on a Google map and rank the zones by urgency.</p>'
        '<p style="font-size:.8rem">Agents are deterministic rules and OpenCV/YOLO, not an LLM. Damage and coordinates are estimates that responders must verify.</p></div>'
        '<div class="flow"><div><b>Vision</b>detect objects</div><div><b>Damage</b>flood and change</div><div><b>Spatial</b>map to lat/lon</div>'
        '<div><b>Priority</b>score zones</div><div><b>Response</b>allocate teams</div></div></div>', unsafe_allow_html=True)
    ca, cb, cc = st.columns([1.1, 1.1, 2.2])
    ca.button("Load demo flood scene", on_click=load_demo, type="primary", help="Synthetic before/after image with SIMULATED detections. Runs the analysis and opens the map.")
    cb.button("Run analysis", on_click=request_run, key="run_top", help="Uses the imagery and settings below.")

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Imagery")
        up = st.file_uploader("Disaster image (JPG or PNG). This is the 'after' image.", type=["jpg", "jpeg", "png"], key="up_after")
        if up is not None and ss.get("last_after_sig") != (up.name, up.size):
            ss.img_after, ss.is_demo, ss.last_after_sig = up.getvalue(), False, (up.name, up.size)
        upb = st.file_uploader("Optional 'before' image for change detection", type=["jpg", "jpeg", "png"], key="up_before")
        if upb is not None:
            ss.img_before = upb.getvalue()
        upv = st.file_uploader("Optional video (MP4)", type=["mp4"], key="up_video")
        if upv is not None:
            ss.video_bytes = upv.getvalue()
        upf = st.file_uploader("Optional facilities CSV (name, type, lat, lon) with real places you supply", type=["csv"], key="up_fac")
        if upf is not None:
            facs, warns = parse_facilities_csv(upf.getvalue())
            ss.facilities = facs or None
            for w_ in warns:
                st.warning(w_)
            if facs:
                st.success(f"{len(facs)} facilities loaded. They are used for distances, the map and routes.")
        elif ss.facilities:
            st.caption(f"{len(ss.facilities)} facilities currently loaded.")
        st.download_button("Download facilities CSV template", TEMPLATE, "facilities_template.csv", "text/csv")
        p1, p2 = st.columns(2)
        if ss.img_before:
            stretch(p1.image, rgb(decode(ss.img_before)), caption="Before")
        if ss.img_after:
            stretch(p2.image, rgb(decode(ss.img_after)), caption="After (main image)")
        if ss.video_bytes:
            st.video(ss.video_bytes)
        if ss.is_demo:
            st.markdown(notice("sim", "The demo image is <b>synthetic</b>. Demo detections and facilities are <b>simulated</b>."), unsafe_allow_html=True)

    with right:
        st.subheader("Location")
        s1, s2 = st.columns([3, 1])
        s1.text_input("Search a place or address", key="place_query", placeholder="e.g. Adyar River, Chennai",
                      help="Uses the Google Geocoding API with your key.", label_visibility="collapsed")
        s2.button("Find place", on_click=find_place, disabled=not api_key(), key="find")
        gm = ss.get("geo_msg")
        if gm:
            st.markdown(notice("ok" if gm[0] == "ok" else "warn", esc(gm[1])), unsafe_allow_html=True)
        if not api_key():
            st.caption("Add a Google Maps key below to search places and see the map.")
        c1, c2 = st.columns(2)
        c1.number_input("Latitude", -90.0, 90.0, format="%.6f", key="lat")
        c2.number_input("Longitude", -180.0, 180.0, format="%.6f", key="lon")
        d1, d2 = st.columns(2)
        d1.selectbox("Disaster type", ["Flood", "Earthquake", "Cyclone", "Other"], key="disaster_type")
        d2.number_input("Ground width covered by image (m)", 10.0, 50000.0, step=50.0, key="footprint",
                        help="Used for approximate georeferencing. A wrong value shifts every coordinate.")
        st.text_input("Location name", key="loc_name")
        aspect = 0.75
        if ss.img_after:
            im = decode(ss.img_after)
            if im is not None:
                aspect = im.shape[0] / im.shape[1]
        if api_key():
            components.html(build_preview_html(float(ss.lat), float(ss.lon), float(ss.footprint), aspect, api_key()), height=290)
            st.caption("Blue box is the assumed image footprint. Click the map to read coordinates, then copy them into the fields above.")
        else:
            stretch(st.map, pd.DataFrame({"lat": [float(ss.lat)], "lon": [float(ss.lon)]}), zoom=14, height=250)

        st.subheader("Resources available")
        r1, r2, r3, r4 = st.columns(4)
        r1.number_input("Rescue teams", 0, 500, key="teams")
        r2.number_input("Boats", 0, 500, key="boats")
        r3.number_input("Medical kits", 0, 5000, key="medkits")
        r4.number_input("Food/water units", 0, 50000, key="supplies")

        with st.expander("Google Maps connection", expanded=not api_key()):
            st.text_input("Google Maps API key", key="gmaps_key", type="password",
                          help="Or set GOOGLE_MAPS_API_KEY as an environment variable or in .streamlit/secrets.toml.")
            st.markdown(
                "Enable in Google Cloud: **Maps JavaScript API** (required), **Places API (New)** (nearby hospitals), "
                "**Routes API** (road routes) and **Geocoding API** (place search). Google requires a billing account but gives a free monthly credit. "
                "If the key is restricted by HTTP referrer, allow `http://localhost:8501/*`.")
        with st.expander("Detection settings"):
            st.slider("Detection confidence", 0.05, 0.9, key="conf")
            st.selectbox("YOLO model (bigger is more accurate but slower)", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"], key="yolo_model")
            st.text_input("Custom weights file in models/ (optional)", key="yolo_custom",
                          help="For example an aerial-trained pretrained model. Overrides the choice above.")
            st.checkbox("Tiled detection (better for small objects in aerial images)", key="tiling")
            st.select_slider("Tile size in px (smaller finds smaller objects, slower)", [320, 480, 640, 800, 1024], key="tile_size")
            st.slider("Analysis grid (N x N zones)", 2, 8, key="grid_n")
            st.checkbox("Allow SIMULATED detections if YOLO is unavailable (demo image only)", key="allow_sim",
                        help="Always labelled SIMULATED.")
            st.checkbox("Treat muddy brown as possible water too", key="muddy")
            st.caption(("YOLO ready: " + str(ms["weights"])) if ms["available"] else "YOLO unavailable: " + str(ms["error"]))
    st.button("Run analysis", on_click=request_run, type="primary", key="run_bottom")

# ================================================================== OVERVIEW
elif page == "Overview":
    if not need_result():
        banners()
        k = kpis(ctx)
        r = k["resources"]
        cards = [kpi_card("People detected", k["people"], "from detections", "high"),
                 kpi_card("Vehicles detected", k["vehicles"], "car, bus, truck, motorcycle", "tide"),
                 kpi_card("Affected zones", k["affected_areas"], "heuristic estimate", "med"),
                 kpi_card("Critical zones", k["critical_locations"], "priority 75 or higher", "crit"),
                 kpi_card("Overall risk", f"{k['overall_risk']:.0f}", k["overall_category"], TONE[k["overall_category"]]),
                 kpi_card("Rescue teams", r["teams"], f"{r['boats']} boats, {r['medkits']} kits, {r['supplies']} supply units", "low")]
        st.markdown('<div class="kpis">' + "".join(cards) + "</div>", unsafe_allow_html=True)
        a, b = st.columns([3, 2], gap="large")
        with a:
            st.subheader("Scene")
            components.html(compare_slider_html(ctx["image_bgr"], ctx["vision"]["annotated_bgr"], "Original", "Detections", 430), height=430)
            st.button("Open on Google map", on_click=go_to, args=("Live map",), type="primary", key="ov_map")
        with b:
            st.subheader("Where to send help first")
            for z in ctx["priority"]["zones"][:6]:
                st.markdown(priority_row(z), unsafe_allow_html=True)
        if go:
            zs = pd.DataFrame(ctx["priority"]["zones"])
            c1, c2, c3 = st.columns([3, 2, 3])
            top10 = zs.head(10)
            f1 = go.Figure(go.Bar(x=top10["zone_id"], y=top10["priority_score"], marker_color=[SEV_COLOR[c] for c in top10["priority_category"]],
                                  hovertemplate="%{x}: %{y}<extra></extra>"))
            f1.update_layout(title="Priority score by zone", yaxis_range=[0, 100])
            stretch(c1.plotly_chart, style_fig(f1))
            counts = zs["priority_category"].value_counts()
            order = [c for c in ("Critical", "High", "Medium", "Low") if c in counts.index]
            f2 = go.Figure(go.Pie(labels=order, values=[int(counts[c]) for c in order], hole=.55, marker_colors=[SEV_COLOR[c] for c in order], sort=False))
            f2.update_layout(title="Zones by severity", showlegend=True)
            stretch(c2.plotly_chart, style_fig(f2))
            f3 = go.Figure()
            names = {"people": "People", "damage": "Damage", "accessibility": "Inaccessibility", "facility_distance": "Facility distance", "resource_gap": "Resource gap"}
            pal = ["#0B6FA4", "#D7263D", "#F18F01", "#6C757D", "#3BA55D"]
            for (key, label), col in zip(names.items(), pal):
                f3.add_bar(x=top10["zone_id"], y=[100 * WEIGHTS[key] * z[key] for z in top10["score_terms"]], name=label, marker_color=col)
            f3.update_layout(barmode="stack", title="What drives each score (points)")
            stretch(c3.plotly_chart, style_fig(f3))

# ================================================================== LIVE MAP
elif page == "Live map":
    if not need_result():
        banners()
        key = api_key()
        if key:
            overlays = [{"name": "Detections (annotated image)", "url": data_uri(ctx["vision"]["annotated_bgr"], 1024)},
                        {"name": "Possible water and change", "url": data_uri(ctx["damage"]["overlay_bgr"], 1024)}]
            components.html(build_command_map_html(ctx, key, overlays), height=780)
            st.caption("Zones, detections and the image overlay use approximate coordinates (nadir, north-up image, your ground width). "
                       "Nearby places and road routes come from Google and are not verified safe during a disaster. "
                       "Dashed yellow lines are straight lines, not roads.")
        else:
            st.markdown(notice("info", "<b>Add a Google Maps API key to use the Google map.</b> Showing the offline-capable OpenStreetMap view meanwhile."), unsafe_allow_html=True)
            st.button("Add Google Maps key", on_click=go_to, args=("Setup",), type="primary", key="addkey")
            if folium is None or st_folium is None:
                st.error("folium / streamlit-folium not installed. Run: pip install folium streamlit-folium")
            else:
                st_folium(build_map(ctx), height=640, use_container_width=True, returned_objects=[])

# ================================================================== DETECTION
elif page == "Detection":
    if not need_result():
        banners()
        v = ctx["vision"]
        components.html(compare_slider_html(ctx["image_bgr"], v["annotated_bgr"], "Original", f"Annotated ({v['mode']})", 520), height=520)
        st.caption(v["message"])
        if v["detections"]:
            df = detections_to_df(ctx)
            f1, f2 = st.columns([2, 1])
            classes = sorted(df["object_class"].unique())
            pick = f1.multiselect("Classes shown", classes, default=classes)
            minc = f2.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)
            view = df[df["object_class"].isin(pick) & (df["confidence"] >= minc)]
            cc = st.columns(max(1, len(pick)) + 1)
            cc[0].metric("Objects shown", len(view))
            for c, k_ in zip(cc[1:], pick):
                c.metric(k_, int((view["object_class"] == k_).sum()))
            stretch(st.dataframe, view, hide_index=True)
        st.divider()
        st.subheader("Video processing")
        if ss.video_bytes:
            if st.button("Process uploaded video"):
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tmp.write(ss.video_bytes)
                tmp.close()
                out_path = os.path.join(OUT, "annotated_video.mp4")
                bar = st.progress(0.0)
                ss.video_result = process_video(tmp.name, out_path, conf=float(ss.conf), progress_cb=bar.progress,
                                                weights=(ss.yolo_custom.strip() or ss.yolo_model), tiling=bool(ss.tiling), tile_size=int(ss.tile_size))
            vr = ss.get("video_result")
            if vr:
                if vr["status"] == "error":
                    st.error(vr["message"])
                else:
                    st.info(vr["message"])
                    st.json({k_: v_ for k_, v_ in vr.items() if k_ != "message"})
                    if os.path.exists(vr["output_path"]):
                        with open(vr["output_path"], "rb") as fh:
                            data = fh.read()
                        st.video(data)
                        st.download_button("Download annotated video", data, "annotated_video.mp4", "video/mp4")
        else:
            st.caption("Upload an MP4 in Setup to enable this. Video never uses simulated detections: without YOLO it reports that no model is available.")

# ================================================================== DAMAGE
elif page == "Damage":
    if not need_result():
        banners()
        d = ctx["damage"]
        st.markdown(notice("warn", esc(d["note"])), unsafe_allow_html=True)
        cards = [kpi_card("Severity score", f"{d['severity_score']:.0f}/100", d["risk_category"], TONE[d["risk_category"]]),
                 kpi_card("Possible water", f"{d['water_fraction'] * 100:.1f}%", "of image, heuristic", "tide"),
                 kpi_card("Visual change", "n/a" if d["change_fraction"] is None else f"{d['change_fraction'] * 100:.1f}%", "compared with the before image", "med"),
                 kpi_card("Affected area", f"{d['affected_area_km2']:.3f} km²", "approximate, from your ground width", "high")]
        st.markdown('<div class="kpis">' + "".join(cards) + "</div>", unsafe_allow_html=True)
        a, b = st.columns([3, 2], gap="large")
        with a:
            st.subheader("Before the damage, and what changed")
            left = ctx["before_bgr"] if ctx.get("before_bgr") is not None else ctx["image_bgr"]
            llabel = "Before" if ctx.get("before_bgr") is not None else "Original"
            if ctx.get("before_bgr") is not None and left.shape[:2] != d["overlay_bgr"].shape[:2]:
                left = cv2.resize(left, (d["overlay_bgr"].shape[1], d["overlay_bgr"].shape[0]))
            components.html(compare_slider_html(left, d["overlay_bgr"], llabel, "Possible water (blue) and change (yellow)", 460), height=460)
        with b:
            if go:
                n = ctx["settings"]["grid_n"]
                grid = np.zeros((n, n))
                labels = [[""] * n for _ in range(n)]
                for z in d["zones"]:
                    grid[z["row"], z["col"]] = z["water_fraction"] * 100
                    labels[z["row"]][z["col"]] = z["zone_id"]
                fig = go.Figure(go.Heatmap(z=grid, text=labels, texttemplate="%{text}", colorscale="Blues", zmin=0, zmax=100,
                                           colorbar_title="% water", hovertemplate="%{text}: %{z:.0f}% possible water<extra></extra>"))
                fig.update_yaxes(autorange="reversed", showticklabels=False)
                fig.update_xaxes(showticklabels=False)
                fig.update_layout(title="Possible water by zone (heuristic)")
                stretch(st.plotly_chart, style_fig(fig, 400))
            if d["change_mask"] is not None:
                stretch(st.image, d["change_mask"], caption="Change mask (before vs after)")

# ================================================================== AGENTS
elif page == "Agents":
    if not need_result():
        banners()
        st.markdown(notice("ok", "Vision, then Damage Assessment, Spatial Intelligence, Emergency Priority and Emergency Response. Each is a separate Python class. "
                                 "They are <b>deterministic</b> (OpenCV, YOLO, rules) and <b>not</b> autonomous LLM agents."), unsafe_allow_html=True)
        st.markdown(pipeline_html(ctx["trace"]), unsafe_allow_html=True)
        for i, t in enumerate(ctx["trace"], 1):
            with st.expander(f"{i}. {t['agent']}  ({t['status']}, {t['duration_ms']} ms)", expanded=(i == 1)):
                st.caption(f"Role: {t['role']}  |  Method: {t['method']}")
                x, y = st.columns(2)
                x.markdown("**Inputs**")
                x.json(t["inputs"], expanded=False)
                y.markdown("**Outputs**")
                y.json(t["outputs"], expanded=False)
                st.markdown(f"**Why it did this:** {t['explanation']}")

# ================================================================== RESPONSE
elif page == "Response":
    if not need_result():
        banners()
        rs = ctx["response"]
        st.markdown(notice("warn", "Decision support only. Routes on this page are straight lines, <b>not</b> verified safe routes (no road or hazard data). "
                                   "The Live map can request road routes from Google, which also cannot know about flooded roads. Verify on the ground before committing assets."), unsafe_allow_html=True)
        cards = [kpi_card(k_.capitalize(), f"{rs['allocated'][k_]}", f"{rs['remaining'][k_]} in reserve", t_)
                 for k_, t_ in zip(["teams", "boats", "medkits", "supplies"], ["tide", "high", "crit", "low"])]
        st.markdown('<div class="kpis">' + "".join(cards) + "</div>", unsafe_allow_html=True)
        a, b = st.columns([2, 3], gap="large")
        with a:
            st.subheader("Action plan")
            st.caption("Tick items off as they are done.")
            for i, line in enumerate(rs["action_plan"]):
                st.checkbox(line, key=f"plan_{ss.run_id}_{i}")
        with b:
            st.subheader("Deployments by priority")
            for d in rs["deployments"]:
                with st.expander(f"#{d['rank']}  {d['zone_id']}  -  {d['priority_category']} ({d['priority_score']})", expanded=(d["rank"] == 1)):
                    m = st.columns(4)
                    m[0].metric("Teams", d["teams"])
                    m[1].metric("Boats", d["boats"])
                    m[2].metric("Med kits", d["medkits"])
                    m[3].metric("Supplies", d["supplies"])
                    st.markdown("**Why:** " + d["rationale"])
                    for a_ in d["actions"]:
                        st.write("- " + a_)
        if go:
            dd = pd.DataFrame(rs["deployments"])
            fig = go.Figure()
            for k_, col_ in zip(["teams", "boats", "medkits"], ["#0B6FA4", "#F18F01", "#D7263D"]):
                fig.add_bar(x=dd["zone_id"], y=dd[k_], name=k_, marker_color=col_)
            fig.update_layout(barmode="group", title="Allocation by zone")
            stretch(st.plotly_chart, style_fig(fig))
        if rs["routes"]:
            st.subheader("Indicative routes (straight lines)")
            stretch(st.dataframe, pd.DataFrame(rs["routes"]).drop(columns=["coords"]), hide_index=True)

# ================================================================== REPORTS
elif page == "Reports":
    if not need_result():
        banners()
        df = detections_to_df(ctx)
        st.subheader("Downloads")
        c = st.columns(4)
        c[0].download_button("Annotated image (PNG)", png(ctx["vision"]["annotated_bgr"]), "annotated.png", "image/png")
        c[1].download_button("Detections (CSV)", to_csv_bytes(df), "detections.csv", "text/csv")
        c[2].download_button("Detections (GeoJSON)", to_geojson_str(df, ctx), "detections.geojson", "application/geo+json")
        c[3].download_button("Zone ranking (CSV)", to_csv_bytes(zones_to_df(ctx)), "zones.csv", "text/csv")
        if len(df) == 0:
            st.info("No detections exist (model unavailable or nothing found), so the CSV and GeoJSON are empty. Nothing is fabricated.")
        stretch(st.dataframe, df, hide_index=True)
        st.subheader("Assessment report")
        if st.button("Generate assessment report", type="primary"):
            ss.report = generate_report(ctx)
        if ss.get("report"):
            st.download_button("Download report (Markdown)", ss.report, "disaster_assessment_report.md", "text/markdown")
            st.markdown(ss.report)
