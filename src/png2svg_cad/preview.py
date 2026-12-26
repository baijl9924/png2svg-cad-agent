"""Generate zero-CDN interactive side-by-side HTML visual comparator (docs/preview.html)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

from .schema import SEMANTIC_COLORS, VectorDocument, to_svg


def _png_to_data_uri(arr: np.ndarray) -> str:
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_preview_html(
    cases_payload: List[Dict[str, object]],
    output_path: str | Path,
) -> Path:
    """Write self-contained interactive comparator HTML with zero external dependencies.

    Each entry in cases_payload expects keys:
      id, title, png_array, pred_doc, ref_doc, metrics (dict).
    """
    serialized = []
    for item in cases_payload:
        pred_doc: VectorDocument = item["pred_doc"]  # type: ignore[assignment]
        ref_doc: VectorDocument = item["ref_doc"]  # type: ignore[assignment]
        png_arr: np.ndarray = item["png_array"]  # type: ignore[assignment]
        serialized.append(
            {
                "id": item["id"],
                "title": item["title"],
                "width": pred_doc.width,
                "height": pred_doc.height,
                "png_uri": _png_to_data_uri(png_arr),
                "pred_svg": to_svg(pred_doc, colorize=True, include_layer_groups=True),
                "ref_svg": to_svg(ref_doc, colorize=True, include_layer_groups=True),
                "metrics": item["metrics"],
                "semantic_counts": {("other" if k == "auxiliary" else k): v for k, v in pred_doc.semantic_counts.items()},
            }
        )

    palette_json = json.dumps(SEMANTIC_COLORS, ensure_ascii=False)
    data_json = json.dumps(serialized, ensure_ascii=False)

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>png2svg-cad-agent Visual Comparator</title>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #111827;
    --border: #1f2937;
    --text: #e5e7eb;
    --muted: #9ca3af;
    --accent: #38bdf8;
    --ok: #34d399;
    --warn: #fbbf24;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans CJK SC", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }}
  header {{
    padding: 16px 24px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    background: #0f172a;
  }}
  header h1 {{
    margin: 0;
    font-size: 18px;
    font-weight: 600;
    letter-spacing: 0.2px;
  }}
  header .sub {{
    color: var(--muted);
    font-size: 12px;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }}
  button, select {{
    background: #1e293b;
    color: var(--text);
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 13px;
    cursor: pointer;
  }}
  button.active {{
    background: #0369a1;
    border-color: var(--accent);
  }}
  main {{
    display: grid;
    grid-template-columns: 1fr 290px;
    gap: 16px;
    padding: 16px 24px 28px;
  }}
  @media (max-width: 1024px) {{
    main {{ grid-template-columns: 1fr; }}
  }}
  .stage-wrap {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
  }}
  .stage-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    font-size: 13px;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .viewport {{
    position: relative;
    width: 100%;
    overflow: auto;
    background: #0f172a;
    min-height: 460px;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .split-container {{
    position: relative;
    width: 100%;
    max-width: 100%;
    aspect-ratio: 1600 / 1100;
    user-select: none;
    background: #ffffff;
  }}
  .split-container img,
  .split-container .svg-layer {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
  }}
  .split-container .svg-layer svg {{
    width: 100%;
    height: 100%;
    display: block;
  }}
  .svg-clip {{
    position: absolute;
    inset: 0;
    overflow: hidden;
    background: #ffffff;
  }}
  .split-line {{
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    background: var(--accent);
    pointer-events: none;
    z-index: 5;
  }}
  .side-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    width: 100%;
    padding: 8px;
    background: #0f172a;
  }}
  .side-card {{
    background: #ffffff;
    border-radius: 6px;
    overflow: hidden;
    position: relative;
  }}
  .side-card span.tag {{
    position: absolute;
    top: 6px;
    left: 6px;
    z-index: 4;
    background: rgba(15, 23, 42, 0.85);
    color: #f8fafc;
    font-size: 11px;
    padding: 2px 6px;
    border-radius: 4px;
  }}
  .side-card img, .side-card svg {{
    width: 100%;
    height: auto;
    display: block;
  }}
  aside {{
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
  }}
  .card h2 {{
    margin: 0 0 10px;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: var(--muted);
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }}
  .kpi {{
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 8px 10px;
  }}
  .kpi .lbl {{
    font-size: 11px;
    color: var(--muted);
  }}
  .kpi .val {{
    font-size: 17px;
    font-weight: 600;
    color: var(--ok);
  }}
  .kpi .val.blue {{ color: var(--accent); }}
  .kpi .val.warn {{ color: var(--warn); }}
  .layer-list {{
    display: flex;
    flex-direction: column;
    gap: 6px;
    max-height: 280px;
    overflow: auto;
    font-size: 12px;
  }}
  .layer-item {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    cursor: pointer;
  }}
  .swatch {{
    width: 10px;
    height: 10px;
    border-radius: 2px;
    display: inline-block;
    margin-right: 6px;
  }}
  .slider-row {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
  }}
  input[type="range"] {{
    accent-color: var(--accent);
    width: 160px;
  }}
</style>
</head>
<body>
<header>
  <div>
    <h1>png2svg-cad-agent Visual Comparator</h1>
    <div class="sub">Synthetic Chinese Architectural &amp; Structural Benchmark (Tianchi 532537 schema)</div>
  </div>
  <div class="controls">
    <select id="caseSelect" aria-label="Select benchmark drawing"></select>
    <button id="modeSplit" class="active" type="button">Split</button>
    <button id="modeSide" type="button">Side-by-side</button>
    <button id="modeOverlay" type="button">Overlay</button>
  </div>
</header>
<main>
  <section class="stage-wrap">
    <div class="stage-bar">
      <div id="caseTitle"></div>
      <div class="slider-row">
        <label for="splitRange" id="sliderLabel">Split</label>
        <input id="splitRange" type="range" min="0" max="100" value="50"/>
        <span id="sliderPct">50%</span>
      </div>
    </div>
    <div class="viewport" id="viewport"></div>
  </section>
  <aside>
    <div class="card">
      <h2>Metrics</h2>
      <div class="kpi-grid" id="kpiGrid"></div>
    </div>
    <div class="card">
      <h2>Semantic Layers</h2>
      <div class="layer-list" id="layerList"></div>
    </div>
  </aside>
</main>
<script>
const PALETTE = {palette_json};
const CASES = {data_json};

let currentIdx = 0;
let mode = "split";
let sliderVal = 50;
const hiddenLayers = new Set();

const caseSelect = document.getElementById("caseSelect");
const caseTitle = document.getElementById("caseTitle");
const viewport = document.getElementById("viewport");
const kpiGrid = document.getElementById("kpiGrid");
const layerList = document.getElementById("layerList");
const splitRange = document.getElementById("splitRange");
const sliderPct = document.getElementById("sliderPct");
const sliderLabel = document.getElementById("sliderLabel");

CASES.forEach((c, idx) => {{
  const opt = document.createElement("option");
  opt.value = String(idx);
  opt.textContent = `${{c.id}} - ${{c.title}}`;
  caseSelect.appendChild(opt);
}});

function setActiveBtn() {{
  document.getElementById("modeSplit").classList.toggle("active", mode === "split");
  document.getElementById("modeSide").classList.toggle("active", mode === "side");
  document.getElementById("modeOverlay").classList.toggle("active", mode === "overlay");
  sliderLabel.textContent = mode === "overlay" ? "SVG Opacity" : "Split";
}}

function applyLayerVisibility(container) {{
  container.querySelectorAll("g[data-category]").forEach((g) => {{
    const cat = g.getAttribute("data-category");
    g.style.display = hiddenLayers.has(cat) ? "none" : "";
  }});
}}

function renderKPIs(c) {{
  const m = c.metrics;
  const rows = [
    ["Tianchi Proxy", `${{m.total_score.toFixed(1)}}/100`, ""],
    ["Prim Match F1", `${{(m.primitive_f1 * 100).toFixed(1)}}%`, "blue"],
    ["Semantic Macro", `${{(m.semantic_macro_f1 * 100).toFixed(1)}}%`, ""],
    ["Render 4px F1", `${{(m.render_f1 * 100).toFixed(1)}}%`, "blue"],
    ["Chamfer (px)", `${{m.chamfer_px.toFixed(2)}}`, "warn"],
    ["Strict IoU", `${{(m.iou * 100).toFixed(1)}}%`, "blue"],
    ["Primitives", `${{m.pred_primitives}}`, ""],
    ["vs Baseline", `${{m.compression_ratio.toFixed(1)}}x`, ""],
  ];
  kpiGrid.innerHTML = rows.map(([lbl, val, cls]) => (
    `<div class="kpi"><div class="lbl">${{lbl}}</div><div class="val ${{cls}}">${{val}}</div></div>`
  )).join("");
}}

function renderLayers(c) {{
  const entries = Object.entries(c.semantic_counts).sort((a, b) => b[1] - a[1]);
  layerList.innerHTML = "";
  entries.forEach(([cat, count]) => {{
    const row = document.createElement("label");
    row.className = "layer-item";
    const left = document.createElement("span");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = !hiddenLayers.has(cat);
    cb.addEventListener("change", () => {{
      if (cb.checked) hiddenLayers.delete(cat);
      else hiddenLayers.add(cat);
      applyLayerVisibility(viewport);
    }});
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.background = PALETTE[cat] || "#475569";
    left.appendChild(cb);
    left.appendChild(document.createTextNode(" "));
    left.appendChild(sw);
    left.appendChild(document.createTextNode(cat));
    const right = document.createElement("span");
    right.style.color = "#9ca3af";
    right.textContent = String(count);
    row.appendChild(left);
    row.appendChild(right);
    layerList.appendChild(row);
  }});
}}

function renderStage() {{
  const c = CASES[currentIdx];
  caseTitle.textContent = `${{c.id}} / ${{c.width}}x${{c.height}}px / ${{c.title}}`;
  setActiveBtn();
  renderKPIs(c);
  renderLayers(c);
  sliderPct.textContent = `${{sliderVal}}%`;

  if (mode === "side") {{
    viewport.innerHTML = `
      <div class="side-grid">
        <div class="side-card"><span class="tag">Input PNG</span><img src="${{c.png_uri}}" alt="input"/></div>
        <div class="side-card"><span class="tag">Predicted SVG</span><div class="svg-wrap">${{c.pred_svg}}</div></div>
      </div>
    `;
  }} else if (mode === "overlay") {{
    viewport.innerHTML = `
      <div class="split-container" style="aspect-ratio:${{c.width}}/${{c.height}}">
        <img src="${{c.png_uri}}" alt="input"/>
        <div class="svg-layer" id="overlaySvg" style="opacity:${{sliderVal / 100}}">${{c.pred_svg}}</div>
      </div>
    `;
  }} else {{
    viewport.innerHTML = `
      <div class="split-container" style="aspect-ratio:${{c.width}}/${{c.height}}">
        <img src="${{c.png_uri}}" alt="input"/>
        <div class="svg-clip" id="svgClip" style="clip-path: inset(0 0 0 ${{sliderVal}}%)">
          <div class="svg-layer">${{c.pred_svg}}</div>
        </div>
        <div class="split-line" id="splitLine" style="left:${{sliderVal}}%"></div>
      </div>
    `;
  }}
  applyLayerVisibility(viewport);
}}

caseSelect.addEventListener("change", (e) => {{
  currentIdx = Number(e.target.value);
  renderStage();
}});
document.getElementById("modeSplit").addEventListener("click", () => {{ mode = "split"; renderStage(); }});
document.getElementById("modeSide").addEventListener("click", () => {{ mode = "side"; renderStage(); }});
document.getElementById("modeOverlay").addEventListener("click", () => {{ mode = "overlay"; renderStage(); }});
splitRange.addEventListener("input", (e) => {{
  sliderVal = Number(e.target.value);
  sliderPct.textContent = `${{sliderVal}}%`;
  if (mode === "split") {{
    const clip = document.getElementById("svgClip");
    const line = document.getElementById("splitLine");
    if (clip) clip.style.clipPath = `inset(0 0 0 ${{sliderVal}}%)`;
    if (line) line.style.left = `${{sliderVal}}%`;
  }} else if (mode === "overlay") {{
    const ov = document.getElementById("overlaySvg");
    if (ov) ov.style.opacity = String(sliderVal / 100);
  }}
}});

renderStage();
</script>
</body>
</html>
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
