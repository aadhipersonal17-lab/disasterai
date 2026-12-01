# Disaster Assessment Report - Flood
*Generated 2026-12-01T04:05:21+00:00 UTC*

**Location:** Demo Floodplain (SIMULATED scenario) (13.08270, 80.27070)  
**Assumed image footprint width:** 500 m

## Important limitations
- Agents are deterministic rule-based Python components, not an autonomous LLM system.
- Damage figures are HEURISTIC estimates (colour thresholds / image differencing), not verified damage detections.
- Coordinates are APPROXIMATE: derived from the user-supplied centre point and estimated ground footprint assuming a nadir, north-up image. Not validated against ground truth; no accuracy figure is claimed.
- Routes, where shown, are straight-line indications, not verified safe routes.
- **Detections in this report are SIMULATED demo data, not model predictions.**
- **Facilities in this report are SIMULATED placeholders, not real locations.**

## Key indicators
- People detected: 7
- Vehicles detected: 6
- Possibly affected zones: 9
- Critical locations: 0
- Overall risk score: 76.0 (Critical)

## Object detection
Mode: **simulated**. SIMULATED DEMO DETECTIONS - NOT model predictions. Reason: Ultralytics not installed (ModuleNotFoundError: No module named 'ultralytics')
Counts: person: 7, car: 3, truck: 1, bus: 1, motorcycle: 1, boat: 1

## Damage assessment (heuristic)
- Severity score: 90.8 / 100 (Critical)
- Possible water coverage: 49.0% of image
- Visual change vs. before image: 4.4%
- Approx. affected area: 0.0817 km2

## Priority ranking
| Rank | Zone | Score | Category | People | Vehicles | Why |
|---|---|---|---|---|---|---|
| 1 | Z32 | 64.7 | High | 2 | 1 | 2 person detection(s) (counts may under-represent people present); ~92% of zone flagged as possible water (heuristic); reduced estimated accessibility (flood-extent proxy); nearest facility 0.67 km away (simulated); 1 vehicle detection(s) - possible stranded vehicles (unverified) |
| 2 | Z33 | 63.0 | High | 2 | 1 | 2 person detection(s) (counts may under-represent people present); ~82% of zone flagged as possible water (heuristic); reduced estimated accessibility (flood-extent proxy); nearest facility 0.56 km away (simulated); 1 vehicle detection(s) - possible stranded vehicles (unverified) |
| 3 | Z43 | 56.1 | High | 1 | 0 | 1 person detection(s) (counts may under-represent people present); ~97% of zone flagged as possible water (heuristic); reduced estimated accessibility (flood-extent proxy); nearest facility 0.58 km away (simulated) |
| 4 | Z41 | 45.3 | Medium | 0 | 0 | ~100% of zone flagged as possible water (heuristic); reduced estimated accessibility (flood-extent proxy); nearest facility 0.66 km away (simulated) |
| 5 | Z31 | 44.9 | Medium | 0 | 0 | ~99% of zone flagged as possible water (heuristic); reduced estimated accessibility (flood-extent proxy); nearest facility 0.60 km away (simulated) |
| 6 | Z44 | 44.6 | Medium | 0 | 0 | ~100% of zone flagged as possible water (heuristic); reduced estimated accessibility (flood-extent proxy); nearest facility 0.52 km away (simulated) |
| 7 | Z42 | 44.3 | Medium | 0 | 1 | ~94% of zone flagged as possible water (heuristic); reduced estimated accessibility (flood-extent proxy); nearest facility 0.61 km away (simulated); 1 vehicle detection(s) - possible stranded vehicles (unverified) |
| 8 | Z34 | 42.2 | Medium | 0 | 1 | ~82% of zone flagged as possible water (heuristic); reduced estimated accessibility (flood-extent proxy); nearest facility 0.46 km away (simulated); 1 vehicle detection(s) - possible stranded vehicles (unverified) |
| 9 | Z24 | 31.7 | Medium | 1 | 0 | 1 person detection(s) (counts may under-represent people present); ~26% of zone flagged as possible water (heuristic); nearest facility 0.41 km away (simulated) |
| 10 | Z21 | 18.0 | Low | 1 | 0 | 1 person detection(s) (counts may under-represent people present); nearest facility 0.55 km away (simulated) |

## Recommended response
1. Treat all findings as decision support; dispatch verification before committing scarce assets.
2. PRIORITY 1 - Z32 (High, 64.7): Send 1 rescue team(s) to Z32 for ground/aerial verification and search; Assign 1 boat(s) (possible flooded surface; confirm depth/current on site); Provide 13 medical kit(s)
3. PRIORITY 2 - Z33 (High, 63.0): Send 1 rescue team(s) to Z33 for ground/aerial verification and search; Assign 1 boat(s) (possible flooded surface; confirm depth/current on site); Provide 13 medical kit(s)
4. PRIORITY 3 - Z43 (High, 56.1): Send 1 rescue team(s) to Z43 for ground/aerial verification and search; Assign 1 boat(s) (possible flooded surface; confirm depth/current on site); Provide 8 medical kit(s)
5. Hold remaining resources in reserve: {'teams': 0, 'boats': 0, 'medkits': 0, 'supplies': 0}.
6. Re-run the analysis when new imagery is available.

| Zone | Teams | Boats | Med kits | Supplies |
|---|---|---|---|---|
| Z32 | 1 | 1 | 13 | 39 |
| Z33 | 1 | 1 | 13 | 38 |
| Z43 | 1 | 1 | 8 | 23 |
| Z41 | 1 | 1 | 2 | 7 |
| Z31 | 1 | 0 | 2 | 7 |
| Z44 | 1 | 0 | 2 | 6 |

Remaining in reserve: {'teams': 0, 'boats': 0, 'medkits': 0, 'supplies': 0}

## Agent execution trace
- **Vision Agent** - completed (1.1 ms)
- **Damage Assessment Agent** - completed (22.3 ms)
- **Spatial Intelligence Agent** - completed (0.4 ms)
- **Emergency Priority Agent** - completed (0.2 ms)
- **Emergency Response Agent** - completed (0.1 ms)