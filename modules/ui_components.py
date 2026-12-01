"""Small HTML building blocks for the dashboard (no external dependencies)."""
from __future__ import annotations

import html

from modules.google_map import data_uri

SEV_COLOR = {"Critical": "#D7263D", "High": "#F18F01", "Medium": "#E9B824", "Low": "#3BA55D"}


def esc(s) -> str:
    return html.escape(str(s))


def kpi_card(label: str, value, sub: str = "", tone: str = "ink") -> str:
    return (f'<div class="kpi tone-{tone}"><div class="kl">{esc(label)}</div>'
            f'<div class="kv">{esc(value)}</div><div class="ks">{esc(sub)}</div></div>')


def chip(text: str, cat: str | None = None) -> str:
    c = SEV_COLOR.get(cat or text, "#5B6B79")
    return f'<span class="chip" style="background:{c}">{esc(text)}</span>'


def notice(kind: str, body_html: str) -> str:
    """kind: sim | warn | ok | info.  body_html is trusted markup written in this codebase."""
    return f'<div class="note n-{kind}">{body_html}</div>'


def priority_row(z: dict) -> str:
    c = SEV_COLOR[z["priority_category"]]
    return (f'<div class="prow" style="--c:{c}"><div class="ph"><span>#{z["rank"]} &nbsp;{esc(z["zone_id"])}</span>'
            f'<b>{z["priority_score"]}</b></div><div class="pbar"><div style="width:{min(100, z["priority_score"])}%"></div></div>'
            f'<div class="pw">{esc(z["why"])}</div></div>')


def pipeline_html(trace: list[dict]) -> str:
    """Horizontal stepper showing each agent's status and duration."""
    steps = []
    for i, t in enumerate(trace, 1):
        ok = t["status"] == "completed"
        steps.append(f'<div class="step {"ok" if ok else "bad"}"><div class="sd">{"&#10003;" if ok else "!"}</div>'
                     f'<div class="sn">{esc(t["agent"])}</div><div class="sm">{t["duration_ms"]} ms</div></div>')
    return '<div class="pipe">' + '<div class="sl"></div>'.join(steps) + "</div>"


def compare_slider_html(img_left_bgr, img_right_bgr, label_left: str, label_right: str, height: int = 460) -> str:
    """Drag-to-compare slider. Left image is shown on the left of the handle."""
    a, b = data_uri(img_left_bgr, 1280, 85), data_uri(img_right_bgr, 1280, 85)
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;height:100%;background:#0E1A24;font-family:'IBM Plex Sans',system-ui,sans-serif}}
#w{{position:relative;height:100%;overflow:hidden;user-select:none;touch-action:none}}
img{{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none}}
#top{{clip-path:inset(0 0 0 50%)}}
#h{{position:absolute;top:0;bottom:0;left:50%;width:3px;background:#fff;box-shadow:0 0 0 1px rgba(0,0,0,.4);pointer-events:none}}
#h::after{{content:"\\2194";position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:34px;height:34px;border-radius:50%;background:#fff;color:#14202B;display:flex;align-items:center;justify-content:center;font-size:18px;box-shadow:0 1px 6px rgba(0,0,0,.5)}}
.l{{position:absolute;top:10px;padding:3px 10px;border-radius:999px;background:rgba(20,32,43,.82);color:#fff;font-size:12px;font-weight:600}}
input{{position:absolute;inset:0;width:100%;height:100%;opacity:0;cursor:ew-resize;margin:0}}
</style></head><body><div id="w">
<img src="{a}" alt="{esc(label_left)}"><img id="top" src="{b}" alt="{esc(label_right)}">
<div id="h"></div><span class="l" style="left:10px">{esc(label_left)}</span><span class="l" style="right:10px">{esc(label_right)}</span>
<input id="r" type="range" min="0" max="100" value="50" aria-label="Compare {esc(label_left)} and {esc(label_right)}"></div>
<script>const r=document.getElementById('r'),t=document.getElementById('top'),h=document.getElementById('h');
function u(){{t.style.clipPath='inset(0 0 0 '+r.value+'%)';h.style.left=r.value+'%';}}r.addEventListener('input',u);u();</script>
</body></html>"""
