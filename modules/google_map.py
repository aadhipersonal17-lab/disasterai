"""Google Maps JavaScript API command map (rendered inside a Streamlit HTML component).

Needs a Google Maps API key (free monthly credit, but a billing account is required by Google).
Enable in Google Cloud: "Maps JavaScript API" (required), "Places API (New)" (optional, nearby
hospitals/shelters), "Routes API" (optional, road routes), "Geocoding API" (optional, location search).

Honesty notes (also shown in the UI):
* Coordinates of detections/zones are APPROXIMATE (see georeferencing.py).
* The image overlay is only as well aligned as those assumptions.
* Places/Routes results come from Google, not from this app, and are NOT verified safe in a disaster.
"""
from __future__ import annotations

import base64
import json
import urllib.parse
import urllib.request

import cv2

from modules.detection import VEHICLE_CLASSES

SEVERITY = {"Critical": "#D7263D", "High": "#F18F01", "Medium": "#E9B824", "Low": "#3BA55D"}


# ------------------------------------------------------------------ helpers
def data_uri(img_bgr, max_side: int = 1024, quality: int = 80) -> str:
    """Downscale + JPEG-encode a BGR image into a data: URI (for GroundOverlay)."""
    h, w = img_bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def geocode(query: str, api_key: str, timeout: float = 8.0) -> tuple[dict | None, str]:
    """Google Geocoding REST call. Returns ({'lat','lon','name'}, '') or (None, error message)."""
    if not api_key:
        return None, "Add a Google Maps API key first."
    if not query.strip():
        return None, "Type a place name or address."
    url = "https://maps.googleapis.com/maps/api/geocode/json?" + urllib.parse.urlencode({"address": query, "key": api_key})
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:  # offline, DNS, TLS ...
        return None, f"Could not reach Google Geocoding ({type(e).__name__}: {e})"
    status = data.get("status")
    if status != "OK" or not data.get("results"):
        msg = data.get("error_message") or status
        hint = " Enable the Geocoding API for this key." if status == "REQUEST_DENIED" else ""
        return None, f"Geocoding failed: {msg}.{hint}"
    top = data["results"][0]
    loc = top["geometry"]["location"]
    return {"lat": float(loc["lat"]), "lon": float(loc["lng"]), "name": top.get("formatted_address", query)}, ""


def _json(obj) -> str:
    # "</" must not appear inside an inline <script>
    return json.dumps(obj, separators=(",", ":"), default=str).replace("</", "<\\/")


def build_payload(ctx: dict, overlays: list[dict] | None = None) -> dict:
    geo = ctx["geo"]
    (s, w), (n, e) = geo.bounds()
    zones = []
    for z in ctx["priority"]["zones"]:
        nf = z.get("nearest_facility")
        zones.append({
            "id": z["zone_id"], "rank": z["rank"], "score": z["priority_score"], "cat": z["priority_category"],
            "corners": z["corners"], "center": [z["center_lat"], z["center_lon"]],
            "people": z["people_count"], "vehicles": z["vehicle_count"],
            "water": round(z["water_fraction"] * 100, 1), "access": z["accessibility"],
            "affected": bool(z["possibly_affected"]), "why": z["why"], "terms": z.get("score_terms", {}),
            "nearest": None if not nf else {"name": nf["name"], "type": nf["type"], "km": nf["distance_km"],
                                            "simulated": bool(nf.get("simulated"))},
        })
    dets = []
    for d in ctx["priority"]["detections"]:
        dets.append({"id": d["id"], "cls": d["class_name"], "kind": "person" if d["class_name"] == "person"
                     else "vehicle" if d["class_name"] in VEHICLE_CLASSES else "other",
                     "conf": round(d["confidence"], 2), "lat": d["lat"], "lon": d["lon"], "zone": d["zone_id"],
                     "cat": d.get("risk_category", "Low"), "sim": d["source"] == "SIMULATED"})
    facilities = [{"name": f["name"], "type": f["type"], "lat": f["lat"], "lon": f["lon"],
                   "sim": bool(f.get("simulated"))} for f in ctx["spatial"]["facilities"]]
    rescue = [{"zone": d["zone_id"], "rank": d["rank"], "cat": d["priority_category"], "lat": d["lat"], "lon": d["lon"],
               "teams": d["teams"], "boats": d["boats"], "kits": d["medkits"], "supplies": d["supplies"]}
              for d in ctx["response"]["deployments"]]
    routes = [{"zone": r["zone_id"], "to": r["to"], "coords": r["coords"], "km": r["km"]} for r in ctx["response"]["routes"]]
    staging = [{"zone": s_["zone_id"], "lat": s_["lat"], "lon": s_["lon"]} for s_ in ctx["spatial"]["staging"]]
    return {
        "center": [ctx["meta"]["lat"], ctx["meta"]["lon"]], "name": ctx["meta"]["location_name"],
        "disaster": ctx["meta"]["disaster_type"], "bounds": {"south": s, "west": w, "north": n, "east": e},
        "overall": {"score": ctx["priority"]["overall_risk_score"], "cat": ctx["priority"]["overall_risk_category"]},
        "zones": zones, "dets": dets, "facilities": facilities, "rescue": rescue, "routes": routes, "staging": staging,
        "overlays": overlays or [], "simulated": ctx["vision"]["mode"] == "simulated",
        "colors": SEVERITY,
    }


# ------------------------------------------------------------------ shared head / loader
_FONTS = "https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Sans+Condensed:wght@500;600;700&display=swap"

_LOADER = """
window.gm_authFailure = function () { showFatal("Google rejected this API key.",
  "Check that the Maps JavaScript API is enabled, billing is attached to the project, and (if the key is restricted by HTTP referrer) that your app address, e.g. http://localhost:8501/*, is allowed."); };
function showFatal(title, detail) {
  var b = document.getElementById("fatal"); if (!b) return;
  b.innerHTML = "<b>" + title + "</b><span>" + detail + "</span>"; b.style.display = "flex";
}
function loadMaps(key, cb) {
  window.__gmReady = cb;
  var s = document.createElement("script");
  s.async = true;
  s.src = "https://maps.googleapis.com/maps/api/js?key=" + encodeURIComponent(key) + "&loading=async&v=weekly&callback=__gmReady";
  s.onerror = function () { showFatal("Could not load Google Maps.", "Check your internet connection and that nothing is blocking maps.googleapis.com."); };
  document.head.appendChild(s);
}
"""

# ------------------------------------------------------------------ command map
_COMMAND_TEMPLATE = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="__FONTS__">
<style>
:root{--ink:#14202B;--mute:#5B6B79;--line:#D5DCE3;--paper:#FFFFFF;--bg:#F3F5F7;--tide:#0B6FA4;--crit:#D7263D;--high:#F18F01;--med:#E9B824;--low:#3BA55D}
*{box-sizing:border-box}html,body{margin:0;height:100%;font-family:'IBM Plex Sans',system-ui,sans-serif;color:var(--ink);background:var(--bg);font-size:13px}
#app{display:grid;grid-template-columns:340px 1fr;height:100%}
#side{background:var(--paper);border-right:1px solid var(--line);display:flex;flex-direction:column;min-height:0}
#side .sec{padding:12px 14px;border-bottom:1px solid var(--line)}
#side h3{margin:0 0 8px;font:600 12px/1.2 'IBM Plex Sans Condensed',sans-serif;letter-spacing:.02em;color:var(--mute)}
#side summary{font:600 12px/1.2 'IBM Plex Sans Condensed',sans-serif;letter-spacing:.02em;color:var(--mute);cursor:pointer}
#head{display:flex;align-items:center;gap:10px}
#head .big{font:700 30px/1 'IBM Plex Sans Condensed',sans-serif}
#head .nm{font-weight:600;line-height:1.25}#head .sub{color:var(--mute);font-size:11px}
.chip{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:600;color:#fff}
.row{display:flex;flex-wrap:wrap;gap:6px}
.tg{border:1px solid var(--line);background:#fff;border-radius:999px;padding:4px 10px;font:500 12px 'IBM Plex Sans',system-ui,sans-serif;cursor:pointer;color:var(--ink);display:inline-flex;align-items:center;gap:6px}
.tg i{width:9px;height:9px;border-radius:50%;display:inline-block}
.tg.off{opacity:.4;background:var(--bg)}
.tg:focus-visible,.btn:focus-visible,.zc:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--tide);outline-offset:1px}
.btn{border:1px solid var(--tide);background:var(--tide);color:#fff;border-radius:7px;padding:6px 10px;font:600 12px 'IBM Plex Sans',system-ui,sans-serif;cursor:pointer}
.btn.ghost{background:#fff;color:var(--tide)}.btn:disabled{opacity:.5;cursor:wait}
select,input[type=range]{font:12px 'IBM Plex Sans',system-ui,sans-serif}select{border:1px solid var(--line);border-radius:6px;padding:4px 6px;background:#fff}
label.ck{display:flex;align-items:center;gap:6px;margin:3px 0;cursor:pointer}
#list{flex:1;overflow:auto;padding:8px 10px;display:flex;flex-direction:column;gap:6px;min-height:140px}
.zc{border:1px solid var(--line);border-left:5px solid var(--c);border-radius:8px;padding:7px 9px;background:#fff;cursor:pointer;text-align:left;font:inherit;color:inherit;width:100%}
.zc:hover,.zc.act{background:#EEF5FA;border-color:var(--tide);border-left-color:var(--c)}
.zc .t{display:flex;justify-content:space-between;align-items:baseline;font-weight:600}
.zc .t b{font:700 16px 'IBM Plex Sans Condensed'}
.bar{height:4px;background:#E6EAEE;border-radius:3px;margin:5px 0 4px;overflow:hidden}.bar>div{height:100%;background:var(--c)}
.zc .w{color:var(--mute);font-size:11px;line-height:1.35;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
#foot{padding:8px 14px;border-top:1px solid var(--line);color:var(--mute);font-size:11px;display:flex;justify-content:space-between;gap:8px}
#msg{font-size:11px;color:var(--mute);margin-top:6px;line-height:1.4}
#stage{position:relative;min-height:0}#map{position:absolute;inset:0}
#legend{position:absolute;left:12px;bottom:26px;background:rgba(255,255,255,.95);border:1px solid var(--line);border-radius:8px;padding:8px 10px;font-size:11px;line-height:1.55;z-index:5;pointer-events:none}
#legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
#fatal{display:none;position:absolute;inset:0;z-index:20;background:rgba(20,32,43,.92);color:#fff;flex-direction:column;align-items:center;justify-content:center;gap:8px;text-align:center;padding:30px}
#fatal span{max-width:520px;line-height:1.5;opacity:.9}
.mk{width:14px;height:14px;border-radius:50%;border:2px solid #fff;box-shadow:0 0 0 1px rgba(0,0,0,.45)}
.mk.veh{border-radius:3px;width:13px;height:13px}
.mk.fac{width:24px;height:24px;border-radius:6px;background:#0B6FA4;color:#fff;display:flex;align-items:center;justify-content:center;font:700 15px 'IBM Plex Sans'}
.mk.fac.g{background:#2B5C8A;border-style:dashed}
.mk.res{width:24px;height:24px;border-radius:50%;color:#fff;display:flex;align-items:center;justify-content:center;font:700 12px 'IBM Plex Sans Condensed'}
.mk.stg{width:0;height:0;border:none;box-shadow:none;border-left:8px solid transparent;border-right:8px solid transparent;border-bottom:15px solid #0B6FA4;border-radius:0}
.iw{font:13px/1.45 'IBM Plex Sans',sans-serif;color:#14202B;max-width:260px}.iw h4{margin:0 0 4px;font:700 15px 'IBM Plex Sans Condensed'}
.iw .k{color:#5B6B79}.iw .sim{background:#FDE7EA;color:#9B1C2E;border-radius:4px;padding:1px 5px;font-size:11px;font-weight:600}
.iw .btn{margin-top:6px;margin-right:4px}.iw table{border-collapse:collapse;width:100%;margin-top:4px}.iw td{padding:1px 0}
@media (max-width:760px){#app{grid-template-columns:1fr;grid-template-rows:46% 54%}#side{order:2;border-right:0;border-top:1px solid var(--line)}}
@media (prefers-reduced-motion:no-preference){.zc{transition:background .12s}}
</style></head>
<body><div id="app">
<aside id="side">
  <div class="sec" id="head"><div class="big" id="ov"></div><div><div class="nm" id="nm"></div><div class="sub" id="sub"></div></div></div>
  <div class="sec"><h3>Show zones by severity</h3><div class="row" id="sevs"></div></div>
  <div class="sec" style="padding-bottom:4px"><h3>Priority queue (click a zone)</h3></div>
  <div id="list"></div>
  <details class="sec" open><summary>Basemap and tools</summary>
    <div class="row" style="margin-top:8px">
      <button class="tg" data-bm="hybrid">Hybrid</button><button class="tg" data-bm="satellite">Satellite</button>
      <button class="tg" data-bm="roadmap">Roadmap</button><button class="tg" data-bm="terrain">Terrain</button>
    </div>
    <div class="row" style="margin-top:8px">
      <button class="btn ghost" id="fit">Fit all</button>
      <button class="btn ghost" id="measure">Measure</button>
      <button class="btn" id="nearby">Find hospitals and shelters</button>
    </div>
    <div class="row" style="margin-top:6px;align-items:center"><span class="sub" style="color:var(--mute)">Search radius</span>
      <select id="rad"><option value="1000">1 km</option><option value="3000" selected>3 km</option><option value="5000">5 km</option><option value="10000">10 km</option></select></div>
    <div id="msg"></div>
  </details>
  <details class="sec"><summary>Layers</summary>
    <div style="columns:2;column-gap:8px;margin-top:8px" id="layers"></div>
    <div id="ovrow" style="margin-top:8px;display:none">
      <select id="ovsel" aria-label="Image overlay"></select>
      <input id="ovop" type="range" min="0" max="100" value="65" style="width:100%;margin-top:6px" aria-label="Overlay opacity">
    </div>
  </details>
  <div id="foot"><span id="cur">Move over the map</span><span>approximate coordinates</span></div>
</aside>
<main id="stage"><div id="map"></div><div id="legend"></div><div id="fatal"></div></main>
</div>
<script>
const D = __DATA__;
const KEY = __KEY__;
__LOADER__
const C = D.colors;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let map, iw, ov = null, measuring = false, mPath = null, mPts = [], mTotal = 0, active = null;
const L = {zones: [], people: [], vehicles: [], facilities: [], rescue: [], routes: [], staging: [], google: []};
const polys = {}, show = {Critical: true, High: true, Medium: true, Low: true};
const layerOn = {zones: true, people: true, vehicles: true, facilities: true, rescue: true, routes: true, staging: true, footprint: true, overlay: true};
let AME, PinEl, spherical, footprintRect;

function el(cls, html, bg) { const d = document.createElement("div"); d.className = cls; if (html) d.textContent = html; if (bg) d.style.background = bg; return d; }
function km(a, b) { return spherical.computeDistanceBetween(new google.maps.LatLng(a[0], a[1]), new google.maps.LatLng(b[0], b[1])) / 1000; }
function openInfo(html, pos, anchor) { iw.setContent('<div class="iw">' + html + '</div>'); iw.setPosition(pos); iw.open(anchor ? {map, anchor} : {map}); }
function simTag(s) { return s ? ' <span class="sim">SIMULATED</span>' : ''; }

function zoneHtml(z) {
  const t = z.terms || {};
  const rows = Object.keys(t).map(k => '<tr><td class="k">' + esc(k.replace('_', ' ')) + '</td><td style="text-align:right">' + (t[k] * 100).toFixed(0) + '%</td></tr>').join('');
  const nf = z.nearest ? '<div class="k">Nearest facility: ' + esc(z.nearest.name) + ' (' + z.nearest.km + ' km straight line)' + simTag(z.nearest.sim) + '</div>' : '';
  return '<h4>' + z.id + ' <span class="chip" style="background:' + C[z.cat] + '">' + z.cat + ' ' + z.score + '</span></h4>' +
    '<div>Rank #' + z.rank + ' &middot; people ' + z.people + ' &middot; vehicles ' + z.vehicles + ' &middot; possible water ' + z.water + '%</div>' +
    '<div class="k" style="margin:4px 0">' + esc(z.why) + '</div>' + nf +
    '<details><summary class="k" style="cursor:pointer;margin-top:4px">Score breakdown</summary><table>' + rows + '</table></details>' +
    '<button class="btn" onclick="routeFrom(\'' + z.id + '\')">Road route to nearest facility</button>';
}

function focusZone(id, openIt) {
  const z = D.zones.find(q => q.id === id); if (!z) return;
  active = id;
  document.querySelectorAll('.zc').forEach(e => e.classList.toggle('act', e.dataset.id === id));
  const b = new google.maps.LatLngBounds(); z.corners.forEach(c => b.extend({lat: c[0], lng: c[1]}));
  map.fitBounds(b, 90);
  Object.keys(polys).forEach(k => polys[k].setOptions({strokeWeight: k === id ? 3 : 1, strokeColor: k === id ? '#ffffff' : C[D.zones.find(q => q.id === k).cat]}));
  if (openIt) openInfo(zoneHtml(z), {lat: z.center[0], lng: z.center[1]});
}

function buildList() {
  const box = $('list'); box.innerHTML = '';
  D.zones.filter(z => show[z.cat]).forEach(z => {
    const b = document.createElement('button'); b.className = 'zc'; b.dataset.id = z.id; b.style.setProperty('--c', C[z.cat]);
    b.innerHTML = '<div class="t"><span>#' + z.rank + ' ' + z.id + '</span><b>' + z.score + '</b></div><div class="bar"><div style="width:' + z.score + '%"></div></div><div class="w">' + esc(z.why) + '</div>';
    b.onclick = () => focusZone(z.id, true);
    box.appendChild(b);
  });
  if (!box.children.length) box.innerHTML = '<div class="w" style="padding:8px;color:var(--mute)">No zones match the selected severities.</div>';
}

function applyVisibility() {
  D.zones.forEach(z => { const p = polys[z.id]; p.setMap(layerOn.zones && show[z.cat] ? map : null); });
  const vis = (arr, on) => arr.forEach(m => { m.map = on ? map : null; });
  vis(L.people, layerOn.people); vis(L.vehicles, layerOn.vehicles); vis(L.facilities, layerOn.facilities);
  vis(L.google, layerOn.facilities); vis(L.rescue, layerOn.rescue); vis(L.staging, layerOn.staging);
  L.routes.forEach(p => p.setMap(layerOn.routes ? map : null));
  footprintRect.setMap(layerOn.footprint ? map : null);
  if (ov) ov.setMap(layerOn.overlay ? map : null);
  buildList();
  if (active) document.querySelectorAll('.zc').forEach(e => e.classList.toggle('act', e.dataset.id === active));
}

async function routeFrom(id) {
  const z = D.zones.find(q => q.id === id); if (!z) return;
  const all = D.facilities.concat(L.google.map(m => ({name: m.title, type: 'google', lat: m.position.lat, lon: m.position.lng, sim: false})));
  const real = all.filter(f => !f.sim); const pool = real.length ? real : all;
  if (!pool.length) { $('msg').textContent = 'No facilities yet: use "Find hospitals and shelters" or supply a facilities CSV.'; return; }
  let best = null, bd = 1e9; pool.forEach(f => { const d = km(z.center, [f.lat, f.lon]); if (d < bd) { bd = d; best = f; } });
  if (best.sim) { $('msg').textContent = 'Nearest facility is a SIMULATED placeholder, so no road route is requested.'; return; }
  $('msg').textContent = 'Requesting road route to ' + best.name + ' ...';
  try {
    const {Route} = await google.maps.importLibrary('routes');
    const res = await Route.computeRoutes({origin: {lat: z.center[0], lng: z.center[1]}, destination: {lat: best.lat, lng: best.lon},
      travelMode: 'DRIVING', fields: ['path', 'distanceMeters', 'durationMillis']});
    const r = res.routes && res.routes[0]; if (!r) throw new Error('no route returned');
    const line = new google.maps.Polyline({path: r.path, strokeColor: '#0B6FA4', strokeWeight: 5, strokeOpacity: .9, map});
    L.routes.push(line);
    const mins = r.durationMillis ? Math.round(r.durationMillis / 60000) : '?';
    $('msg').innerHTML = '<b>' + z.id + ' &rarr; ' + esc(best.name) + '</b>: ' + (r.distanceMeters / 1000).toFixed(1) + ' km by road, about ' + mins + ' min in normal traffic. <b>Not verified safe</b>: flooded or blocked roads are not known to Google.';
  } catch (e) {
    $('msg').textContent = 'Road route unavailable (' + (e.message || e) + '). Enable the Routes API for this key. Showing straight line instead.';
    L.routes.push(new google.maps.Polyline({path: [{lat: z.center[0], lng: z.center[1]}, {lat: best.lat, lng: best.lon}], strokeColor: '#F18F01', strokeOpacity: 0, map,
      icons: [{icon: {path: 'M 0,-1 0,1', strokeOpacity: 1, scale: 3}, offset: '0', repeat: '14px'}]}));
  }
}
window.routeFrom = routeFrom;

async function findNearby() {
  const btn = $('nearby'); btn.disabled = true; $('msg').textContent = 'Searching Google Places ...';
  try {
    const {Place} = await google.maps.importLibrary('places');
    const radius = parseInt($('rad').value, 10);
    const types = [['hospital', 'H'], ['fire_station', 'F'], ['police', 'P'], ['school', 'S']];
    L.google.forEach(m => { m.map = null; }); L.google = [];
    let n = 0;
    for (const [t, g] of types) {
      try {
        const {places} = await Place.searchNearby({fields: ['displayName', 'location', 'formattedAddress', 'googleMapsURI'],
          locationRestriction: {center: {lat: D.center[0], lng: D.center[1]}, radius}, includedPrimaryTypes: [t], maxResultCount: 8, rankPreference: 'DISTANCE'});
        places.forEach(p => {
          if (!p.location) return;
          const c = el('mk fac g', g); const m = new AME({map, position: p.location, content: c, title: p.displayName || t});
          m.addEventListener('gmp-click', () => openInfo('<h4>' + esc(p.displayName || t) + '</h4><div class="k">' + t.replace('_', ' ') + ' &middot; from Google Places</div><div>' + esc(p.formattedAddress || '') + '</div>' +
            (p.googleMapsURI ? '<a href="' + p.googleMapsURI + '" target="_blank" rel="noopener">Open in Google Maps</a>' : ''), p.location, m));
          L.google.push(m); n++;
        });
      } catch (e) { if (t === 'hospital') throw e; }
    }
    $('msg').textContent = n ? n + ' places loaded from Google Places (dashed markers). Availability, capacity and road access during the disaster are unknown.' : 'Google returned no places within that radius.';
  } catch (e) {
    $('msg').textContent = 'Nearby search failed (' + (e.message || e) + '). Enable "Places API (New)" for this key.';
  }
  btn.disabled = false;
}

function setupMeasure() {
  $('measure').onclick = () => {
    measuring = !measuring; $('measure').textContent = measuring ? 'Stop measuring' : 'Measure';
    map.setOptions({draggableCursor: measuring ? 'crosshair' : null});
    if (!measuring) return;
    if (mPath) mPath.setMap(null);
    mPts = []; mTotal = 0; mPath = new google.maps.Polyline({map, strokeColor: '#ffffff', strokeWeight: 3, geodesic: true,
      icons: [{icon: {path: google.maps.SymbolPath.CIRCLE, scale: 3, strokeColor: '#0B6FA4', fillOpacity: 1}, offset: '0', repeat: '40px'}]});
    $('msg').textContent = 'Click points on the map to measure distance.';
  };
  map.addListener('click', e => {
    if (!measuring) return;
    if (mPts.length) mTotal += spherical.computeDistanceBetween(mPts[mPts.length - 1], e.latLng);
    mPts.push(e.latLng); mPath.setPath(mPts);
    $('msg').innerHTML = 'Distance: <b>' + (mTotal / 1000).toFixed(2) + ' km</b> (straight segments)';
  });
}

async function init() {
  const {Map, InfoWindow, Polygon, Rectangle, GroundOverlay} = await google.maps.importLibrary('maps');
  ({AdvancedMarkerElement: AME} = await google.maps.importLibrary('marker'));
  ({spherical} = await google.maps.importLibrary('geometry'));
  map = new Map($('map'), {center: {lat: D.center[0], lng: D.center[1]}, zoom: 17, mapTypeId: 'hybrid', mapId: 'DEMO_MAP_ID',
    mapTypeControl: false, streetViewControl: false, fullscreenControl: true, gestureHandling: 'greedy', clickableIcons: false});
  iw = new InfoWindow({maxWidth: 280});

  $('ov').textContent = D.overall.score; $('ov').style.color = C[D.overall.cat];
  $('nm').textContent = D.name; $('sub').innerHTML = esc(D.disaster) + ' &middot; overall risk <span class="chip" style="background:' + C[D.overall.cat] + '">' + D.overall.cat + '</span>' + (D.simulated ? ' <span class="chip" style="background:#9B1C2E">SIMULATED</span>' : '');

  const b = D.bounds; const fb = {south: b.south, west: b.west, north: b.north, east: b.east};
  footprintRect = new Rectangle({bounds: fb, strokeColor: '#4cc9f0', strokeWeight: 2, strokeOpacity: .9, fillOpacity: 0, clickable: false, map});
  map.fitBounds(fb, 30);

  D.zones.forEach(z => {
    const p = new Polygon({paths: z.corners.map(c => ({lat: c[0], lng: c[1]})), strokeColor: C[z.cat], strokeWeight: 1, fillColor: C[z.cat],
      fillOpacity: (z.score >= 25 || z.affected) ? .34 : .07, map});
    p.addListener('click', e => { if (!measuring) focusZone(z.id, false), openInfo(zoneHtml(z), e.latLng); });
    p.addListener('mouseover', () => p.setOptions({fillOpacity: .55})); p.addListener('mouseout', () => p.setOptions({fillOpacity: (z.score >= 25 || z.affected) ? .34 : .07}));
    polys[z.id] = p;
  });

  D.dets.forEach(d => {
    const kind = d.kind === 'person' ? 'mk' : 'mk veh'; const c = el(kind, '', C[d.cat] || '#3BA55D');
    const m = new AME({map, position: {lat: d.lat, lng: d.lon}, content: c, title: d.cls});
    m.addEventListener('gmp-click', () => { if (!measuring) openInfo('<h4>' + esc(d.cls) + simTag(d.sim) + '</h4><div>Confidence ' + d.conf + ' &middot; zone ' + d.zone + ' (' + d.cat + ')</div><div class="k">approx. ' + d.lat.toFixed(6) + ', ' + d.lon.toFixed(6) + '</div>', m.position, m); });
    (d.kind === 'person' ? L.people : L.vehicles).push(m);
  });
  D.facilities.forEach(f => {
    const m = new AME({map, position: {lat: f.lat, lng: f.lon}, content: el('mk fac', '+'), title: f.name});
    m.addEventListener('gmp-click', () => openInfo('<h4>' + esc(f.name) + simTag(f.sim) + '</h4><div class="k">' + esc(f.type) + '</div>', m.position, m)); L.facilities.push(m);
  });
  D.rescue.forEach(r => {
    const m = new AME({map, position: {lat: r.lat, lng: r.lon}, content: el('mk res', '#' + r.rank, C[r.cat]), title: 'Rescue site ' + r.zone});
    m.addEventListener('gmp-click', () => openInfo('<h4>Rescue site ' + r.zone + '</h4><div>Teams ' + r.teams + ' &middot; boats ' + r.boats + ' &middot; kits ' + r.kits + ' &middot; supplies ' + r.supplies + '</div>', m.position, m)); L.rescue.push(m);
  });
  D.staging.forEach(s => {
    const m = new AME({map, position: {lat: s.lat, lng: s.lon}, content: el('mk stg'), title: 'Candidate staging ' + s.zone});
    m.addEventListener('gmp-click', () => openInfo('<h4>Candidate staging area ' + s.zone + '</h4><div class="k">Heuristic: lowest detected water. Unverified.</div>', m.position, m)); L.staging.push(m);
  });
  D.routes.forEach(r => L.routes.push(new google.maps.Polyline({path: r.coords.map(c => ({lat: c[0], lng: c[1]})), strokeOpacity: 0, map,
    icons: [{icon: {path: 'M 0,-1 0,1', strokeOpacity: 1, strokeColor: '#FFD166', scale: 3}, offset: '0', repeat: '14px'}]})));

  if (D.overlays.length) {
    $('ovrow').style.display = 'block';
    const sel = $('ovsel'); D.overlays.forEach((o, i) => { const op = document.createElement('option'); op.value = i; op.textContent = o.name; sel.appendChild(op); });
    const setOv = () => { if (ov) ov.setMap(null); ov = new GroundOverlay(D.overlays[+sel.value].url, fb, {opacity: $('ovop').value / 100, clickable: false}); ov.setMap(layerOn.overlay ? map : null); };
    sel.onchange = setOv; $('ovop').oninput = () => { if (ov) ov.setOpacity($('ovop').value / 100); }; setOv();
  }

  // controls
  const sevs = $('sevs');
  ['Critical', 'High', 'Medium', 'Low'].forEach(k => {
    const t = document.createElement('button'); t.className = 'tg'; t.innerHTML = '<i style="background:' + C[k] + '"></i>' + k;
    t.onclick = () => { show[k] = !show[k]; t.classList.toggle('off', !show[k]); applyVisibility(); }; sevs.appendChild(t);
  });
  const names = {zones: 'Zones', people: 'People', vehicles: 'Vehicles', facilities: 'Facilities', rescue: 'Rescue sites', routes: 'Routes', staging: 'Staging', footprint: 'Image footprint', overlay: 'Image overlay'};
  Object.keys(names).forEach(k => {
    const l = document.createElement('label'); l.className = 'ck'; const i = document.createElement('input'); i.type = 'checkbox'; i.checked = true;
    i.onchange = () => { layerOn[k] = i.checked; applyVisibility(); }; l.appendChild(i); l.appendChild(document.createTextNode(names[k])); $('layers').appendChild(l);
  });
  document.querySelectorAll('[data-bm]').forEach(bn => { bn.onclick = () => { map.setMapTypeId(bn.dataset.bm); document.querySelectorAll('[data-bm]').forEach(x => x.classList.toggle('off', x !== bn)); }; if (bn.dataset.bm !== 'hybrid') bn.classList.add('off'); });
  $('fit').onclick = () => { map.fitBounds(fb, 30); iw.close(); };
  $('nearby').onclick = findNearby;
  map.addListener('mousemove', e => { $('cur').textContent = e.latLng.lat().toFixed(6) + ', ' + e.latLng.lng().toFixed(6); });
  setupMeasure(); buildList();
  $('legend').innerHTML = '<b>Severity</b><br>' + ['Critical', 'High', 'Medium', 'Low'].map(k => '<i style="background:' + C[k] + '"></i>' + k).join(' &nbsp;') +
    '<br>&#9679; person &nbsp;&#9632; vehicle &nbsp;<b style="color:#0B6FA4">+</b> facility &nbsp;&#9650; staging<br>Dashed yellow: straight line, not a road';
}

if (!KEY) showFatal('No Google Maps API key', 'Add a key in Setup to show the map.'); else loadMaps(KEY, init);
</script></body></html>
"""


def build_command_map_html(ctx: dict, api_key: str, overlays: list[dict] | None = None) -> str:
    return (_COMMAND_TEMPLATE.replace("__FONTS__", _FONTS).replace("__LOADER__", _LOADER)
            .replace("__DATA__", _json(build_payload(ctx, overlays))).replace("__KEY__", _json(api_key or "")))


# ------------------------------------------------------------------ setup preview map
_PREVIEW_TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="__FONTS__">
<style>html,body{margin:0;height:100%;font-family:'IBM Plex Sans',sans-serif}#map{position:absolute;inset:0}
#bar{position:absolute;left:10px;bottom:24px;z-index:3;background:rgba(255,255,255,.96);border:1px solid #D5DCE3;border-radius:8px;padding:6px 10px;font-size:12px;color:#14202B}
#fatal{display:none;position:absolute;inset:0;z-index:9;background:#14202B;color:#fff;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:20px;gap:6px;font-size:13px}
button{font:600 12px 'IBM Plex Sans';border:1px solid #0B6FA4;background:#fff;color:#0B6FA4;border-radius:6px;padding:3px 8px;cursor:pointer;margin-left:8px}</style></head>
<body><div id="map"></div><div id="bar"><span id="t">Click the map to read coordinates</span><button id="cp" style="display:none">Copy</button></div><div id="fatal"></div>
<script>
const P = __DATA__; const KEY = __KEY__;
__LOADER__
async function init() {
  const {Map, Rectangle} = await google.maps.importLibrary('maps');
  const {AdvancedMarkerElement} = await google.maps.importLibrary('marker');
  const map = new Map(document.getElementById('map'), {center: {lat: P.lat, lng: P.lon}, zoom: P.zoom, mapTypeId: 'hybrid', mapId: 'DEMO_MAP_ID',
    mapTypeControl: true, streetViewControl: false, fullscreenControl: false, gestureHandling: 'greedy'});
  new AdvancedMarkerElement({map, position: {lat: P.lat, lng: P.lon}, title: 'Scene centre'});
  const r = new Rectangle({map, bounds: P.bounds, strokeColor: '#4cc9f0', strokeWeight: 2, fillColor: '#4cc9f0', fillOpacity: .08, clickable: false});
  map.fitBounds(P.bounds, 40);
  let last = null; const t = document.getElementById('t'), cp = document.getElementById('cp');
  map.addListener('click', e => { last = e.latLng.lat().toFixed(6) + ', ' + e.latLng.lng().toFixed(6); t.textContent = last; cp.style.display = 'inline'; });
  cp.onclick = () => { try { navigator.clipboard.writeText(last); cp.textContent = 'Copied'; } catch (e) { cp.textContent = 'Copy failed'; } setTimeout(() => cp.textContent = 'Copy', 1500); };
}
if (!KEY) showFatal('No Google Maps API key', 'Add a key to preview the location.'); else loadMaps(KEY, init);
</script></body></html>"""


def build_preview_html(lat: float, lon: float, footprint_m: float, aspect: float, api_key: str) -> str:
    """Small map showing the chosen centre and the assumed image footprint (aspect = height / width)."""
    from modules.georeferencing import GeoConfig
    w = 1000
    g = GeoConfig(lat, lon, footprint_m, w, max(1, int(w * aspect)))
    (s, wst), (n, e) = g.bounds()
    data = {"lat": lat, "lon": lon, "zoom": 16, "bounds": {"south": s, "west": wst, "north": n, "east": e}}
    return (_PREVIEW_TEMPLATE.replace("__FONTS__", _FONTS).replace("__LOADER__", _LOADER)
            .replace("__DATA__", _json(data)).replace("__KEY__", _json(api_key or "")))
