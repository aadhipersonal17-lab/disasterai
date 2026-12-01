# HANDOFF PROMPT - paste this into a new Claude / Claude Code session together with the zip

ROLE: Senior AI Engineer & Full-Stack Developer. I am in the PromptWars x TechSpark hackathon (2-hour limit).
Project: "Agentic AI-Powered Disaster Assessment and Emergency Response System" (Python, Streamlit, OpenCV,
Ultralytics YOLO, Pandas/NumPy, Folium + streamlit-folium, Plotly, CSV + GeoJSON exports). No paid API keys. No model training.

Unzip `disaster_ai.zip`. The project is already built (below). DO NOT rebuild it. Your job: install dependencies,
launch it, fix any errors, finish the remaining items, and run the final acceptance test. Do not ask me questions; decide and proceed.

## Current state (completed)
Structure:
- app.py (Streamlit; sidebar nav; 8 pages: Command Center, Data Upload, Object Detection, Damage Assessment, AI Agents, Geospatial Map, Emergency Response, Reports & Exports)
- agents/: base.py, vision_agent.py, damage_agent.py, spatial_agent.py, priority_agent.py, response_agent.py, orchestrator.py (run_pipeline, kpis)
- modules/: detection.py (YOLOv8n via Ultralytics, COCO classes person/bicycle/car/motorcycle/bus/truck/boat; fallback = "unavailable", or labelled SIMULATED only when explicitly allowed for the demo image), georeferencing.py, video_processing.py, map_visualization.py, report_generator.py, export_manager.py
- data/sample_data.py (synthetic before/after flood image, simulated objects, simulated facilities), assets/styles.css, requirements.txt, README.md, outputs/

Design rules already implemented (keep them):
- Agents are deterministic Python (OpenCV/YOLO/rules), NOT an LLM system, and the UI says so.
- Damage/water estimates are heuristic (HSV thresholds + before/after differencing), labelled "not verified".
- Georeferencing: nadir north-up assumption, image centre = user lat/lon, user-set ground width (m); coordinates labelled approximate; no accuracy claim.
- Facilities in demo mode are SIMULATED placeholders; no real hospitals/roads invented. Routes are straight-line indications, labelled not verified safe.
- Simulated detections are always tagged source="SIMULATED" in UI, CSV, GeoJSON and report. Fallback is never presented as model output.
- Priority score per grid zone (0-100) = 100 x (0.35 people + 0.30 damage + 0.15 inaccessibility + 0.10 facility distance + 0.10 resource gap); categories Low <25, Medium <50, High <75, Critical >=75.
- Response agent allocates teams/boats/medkits/supplies proportionally to priority (largest-remainder); boats only for flood-type events in zones with possible water.

## Verified so far (in a sandbox with only OpenCV/NumPy/Pandas installed)
- All files compile; full 5-agent pipeline runs headlessly on the demo image (with and without simulated detections).
- CSV (14 rows) and GeoJSON (14 Point features) exports valid; Markdown report generated; video pipeline writes a valid MP4 and honestly reports "no model" when YOLO is missing.
- All page bodies of app.py execute under a stub Streamlit (weak test).

## NOT yet verified (do these first)
1. `pip install -r requirements.txt` (streamlit, streamlit-folium, folium, plotly, ultralytics, opencv-python-headless, pandas, numpy, Pillow). If ultralytics/weights fail, keep the fallback and continue.
2. `streamlit run app.py`; fix any runtime errors in the real UI (widgets, plotly charts, st_folium map, CSS, download buttons).
3. Real YOLO detection on a real aerial/drone image (yolov8n.pt downloads on first run, or put it at models/yolov8n.pt). The synthetic demo image will likely yield zero real detections - that is expected.
4. Folium map: severity colours (Red Critical, Orange High, Yellow Medium, Green Low), click popups, legend, layer control.

## Remaining / optional work
- Optional real facility data (user-supplied CSV/OSM) instead of simulated placeholders.
- Better video playback (H.264 codec) and per-frame georeferenced tracking.
- UI polish / responsive layout checks; README demo steps check.

## Final acceptance test (verify in the real app, no manual file edits)
Launch app -> load sample flood image -> enter location + coordinates -> run detection -> annotated image with boxes -> damage assessment -> all five agents execute -> priority scores shown -> detections on interactive map -> rescue recommendations -> download CSV -> download GeoJSON -> generate assessment report.

## Final response format
Tell me: files created/changed; fully working features; simulated/approximate features; incomplete features; installation problems; exact run command; exact demo steps for judges. Be honest about anything not actually tested.
