# Agentic AI-Powered Disaster Assessment & Emergency Response (prototype)

Streamlit command-centre dashboard: upload satellite/UAV imagery -> YOLO object detection ->
heuristic flood/damage assessment -> 5 cooperating agents -> priority ranking -> interactive map ->
response plan -> CSV / GeoJSON / report exports.

## Install & run
```bash
cd disaster_ai
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Optional real YOLO detection (best on Python 3.10-3.12; may lack wheels on 3.14):
```bash
pip install -r requirements-yolo.txt
```
Without it the app still runs; use the simulated demo scenario.
First run with YOLO and internet downloads `yolov8n.pt` (or place it at `models/yolov8n.pt` beforehand for offline use).
Detection/analysis need no API key. The Google map needs a Google Maps API key (see below) and internet access.

## Improving detection accuracy (aerial images)
COCO-trained YOLO is built for ground-level photos and misses small objects from above. In the sidebar:
* pick a bigger model (yolov8s default; m/l/x are more accurate but slower and download larger weights);
* keep **Tiled detection** on and try a smaller tile size (320-480) for tiny people/cars; lower the confidence slider a little;
* for best results use a pretrained *aerial* model (e.g. a VisDrone-trained one): put the .pt file in `models/` and type its file name under "Custom weights". Note its class names must map to COCO ids used by this app, otherwise its classes are ignored.

## Google Maps setup (needed for the map)
1. In Google Cloud Console create a project, attach billing (Google gives a free monthly credit), and create an API key.
2. Enable **Maps JavaScript API** (required). Optional: **Places API (New)** for "Find hospitals and shelters", **Routes API** for road routes, **Geocoding API** for place search.
3. Give the app the key in any one way: paste it in **Setup > Google Maps connection**, set `GOOGLE_MAPS_API_KEY`, or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
4. If you restrict the key by HTTP referrer, allow `http://localhost:8501/*`.
Without a key the app still runs and falls back to the OpenStreetMap (Folium) view.

## Demo (judges)
1. `streamlit run app.py`, open **Setup**, click **Load demo flood scene**. It loads a synthetic before/after image, runs all five agents (live progress) and jumps to the map.
2. **Live map** (Google): satellite/hybrid/roadmap/terrain, image overlay with opacity slider, severity-coloured zones (click for score breakdown), people/vehicle markers, facility and rescue-site markers, ranked priority queue (click to fly to a zone), severity and layer filters, distance measuring, nearby hospitals/shelters from Google Places, road route from a zone to the nearest real facility.
3. **Overview**: KPI cards, drag-to-compare original vs detections, priority queue, charts including what drives each score.
4. **Detection**: compare slider, class/confidence filters. **Damage**: before vs water/change slider, per-zone water heatmap.
5. **Agents**: pipeline stepper with inputs/outputs/explanation per agent. **Response**: allocations, tick-off action plan, deployments.
6. **Reports**: PNG, CSV, GeoJSON, zone ranking CSV, Markdown assessment report.
Real data: **Setup** -> upload image(s)/MP4 (and optionally a facilities CSV with name,type,lat,lon) -> search or enter location, set ground width and resources -> **Run analysis**.

## Architecture
`agents/` Vision, Damage, Spatial, Priority, Response (+ `orchestrator.py` running them in sequence with structured hand-off).
`modules/` detection, georeferencing, video_processing, google_map (Google Maps JS command map + setup preview + geocoding), map_visualization (Folium fallback), ui_components (compare slider, KPI cards, pipeline stepper), report_generator, export_manager. `data/sample_data.py` synthetic demo data.

## Honesty notes
* Agents are **deterministic Python** (OpenCV/YOLO/rules), **not** an autonomous LLM system.
* Detections are real only when Ultralytics + weights load. Otherwise results are **unavailable**; the demo image can use clearly-labelled **SIMULATED** detections (a YOLO model is not expected to detect the crude synthetic shapes).
* Damage/water estimates are **heuristic** (HSV thresholds, image differencing) - not verified damage detection.
* Coordinates are **approximate** (nadir, north-up assumption, user-supplied footprint). No accuracy claim is made.
* Facilities in demo mode are **simulated**; no real hospitals/roads are fetched. Routes are straight-line indications, **not** verified safe routes.

* Google Places / Routes results are Google data, not verified for disaster conditions: they cannot know about flooded or blocked roads, or whether a facility is open.
* The image overlay on the Google map is only as well aligned as the approximate georeferencing assumptions.
