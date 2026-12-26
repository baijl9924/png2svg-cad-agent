"""Tianchi 532537 SVG schema validator, reference rasterizer, and competition proxy evaluator."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .ocr import text_center
from .preprocess import compute_distance_transform
from .schema import (
    ALL_VALID_SEMANTIC_NAMES,
    SEMANTIC_CLASSES,
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    TextPrimitive,
    VectorDocument,
    normalize_rebar_text,
    svg_arc_to_center,
)

SVG_NS = "http://www.w3.org/2000/svg"
_ALLOWED_TAGS = frozenset({"svg", "g", "line", "path", "circle", "text", "title", "desc"})
_ARC_PATH_RE = re.compile(
    r"^\s*M\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)[,\s]+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)"
    r"\s+A\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)[,\s]+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)"
    r"[,\s]+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)[,\s]+([01])[,\s]+([01])"
    r"[,\s]+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)[,\s]+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s*$"
)
_ROTATE_RE = re.compile(r"rotate\(\s*([+-]?\d*\.?\d+)")


@dataclass
class ValidationReport:
    valid: bool
    fatal_errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    width: Optional[int] = None
    height: Optional[int] = None
    line_count: int = 0
    arc_count: int = 0
    circle_count: int = 0
    text_count: int = 0
    semantic_classes_found: List[str] = field(default_factory=list)


@dataclass
class RasterMetrics:
    iou: float
    dice_f1: float
    precision: float
    recall: float
    tol_coverage_f1: float
    tol_precision: float
    tol_recall: float
    chamfer_px: float
    hausdorff95_px: float
    tolerance_px: float


@dataclass
class TianchiProxyScore:
    total_score: float
    primitive_f1: float
    semantic_macro_f1: float
    render_f1: float
    text_f1: float
    per_class_f1: Dict[str, float] = field(default_factory=dict)
    pred_primitive_count: int = 0
    ref_primitive_count: int = 0


def _local_name(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def _parse_dash_pattern(attr: Optional[str]) -> Optional[List[float]]:
    if not attr:
        return None
    parts = [float(p) for p in re.split(r"[,\s]+", attr.strip()) if p]
    return [p for p in parts if p > 0] if parts else None


def parse_svg_to_doc(svg_text: str) -> VectorDocument:
    """Parse Tianchi-compliant SVG string back into a VectorDocument."""
    root = ET.fromstring(svg_text)
    w = int(round(float(root.attrib.get("width", "0").replace("px", ""))))
    h = int(round(float(root.attrib.get("height", "0").replace("px", ""))))
    default_sw = float(root.attrib.get("stroke-width", "1.5") or 1.5)

    lines: List[LinePrimitive] = []
    arcs: List[ArcPrimitive] = []
    circles: List[CirclePrimitive] = []
    texts: List[TextPrimitive] = []

    def _walk(el: ET.Element, inherited_cat: Optional[str], inherited_sw: float) -> None:
        tag = _local_name(el.tag)
        if tag == "g" and "transform" in el.attrib:
            # Per Tianchi 532537 rules, geometry groups carrying transform are ignored.
            return
        cat = el.attrib.get("data-semantic-name") or inherited_cat
        if tag == "g" and cat is None:
            dc = el.attrib.get("data-category")
            if dc in ALL_VALID_SEMANTIC_NAMES:
                cat = dc
        sw_attr = el.attrib.get("stroke-width")
        sw = float(sw_attr) if sw_attr else inherited_sw
        dash_attr = el.attrib.get("stroke-dasharray")

        if tag == "line":
            ln = LinePrimitive(
                x1=float(el.attrib["x1"]),
                y1=float(el.attrib["y1"]),
                x2=float(el.attrib["x2"]),
                y2=float(el.attrib["y2"]),
                stroke_width=sw,
                is_dashed=bool(dash_attr),
                dash_pattern=dash_attr,
                semantic_name=el.attrib.get("data-semantic-name") or (cat if cat in ALL_VALID_SEMANTIC_NAMES else None),
            )
            lines.append(ln)
        elif tag == "path":
            d = el.attrib.get("d", "")
            m = _ARC_PATH_RE.match(d)
            if m:
                x1, y1, rx, ry, _rot, la, swp, x2, y2 = (
                    float(m.group(1)),
                    float(m.group(2)),
                    float(m.group(3)),
                    float(m.group(4)),
                    float(m.group(5)),
                    int(m.group(6)),
                    int(m.group(7)),
                    float(m.group(8)),
                    float(m.group(9)),
                )
                center = svg_arc_to_center(x1, y1, rx, ry, la, swp, x2, y2)
                if center is not None:
                    cx, cy, r, sd, ed, span = center
                    arcs.append(
                        ArcPrimitive(
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            r=r,
                            large_arc=la,
                            sweep=swp,
                            cx=cx,
                            cy=cy,
                            start_deg=sd,
                            end_deg=ed,
                            span_deg=span,
                            stroke_width=sw,
                            is_dashed=bool(dash_attr),
                            dash_pattern=dash_attr,
                            semantic_name=el.attrib.get("data-semantic-name")
                            or (cat if cat in ALL_VALID_SEMANTIC_NAMES else None),
                        )
                    )
        elif tag == "circle":
            circles.append(
                CirclePrimitive(
                    cx=float(el.attrib["cx"]),
                    cy=float(el.attrib["cy"]),
                    r=float(el.attrib["r"]),
                    stroke_width=sw,
                    is_dashed=bool(dash_attr),
                    dash_pattern=dash_attr,
                    semantic_name=el.attrib.get("data-semantic-name")
                    or (cat if cat in ALL_VALID_SEMANTIC_NAMES else None),
                )
            )
        elif tag == "text":
            style = el.attrib.get("style", "")
            if "transform" in style.lower():
                return
            content = "".join(el.itertext()).strip()
            if content:
                ang = 0.0
                tf = el.attrib.get("transform", "")
                rm = _ROTATE_RE.search(tf)
                if rm:
                    ang = float(rm.group(1))
                fs = float(el.attrib.get("font-size", "16").replace("px", ""))
                texts.append(
                    TextPrimitive(
                        text=content,
                        x=float(el.attrib.get("x", "0")),
                        y=float(el.attrib.get("y", "0")),
                        font_size=fs,
                        angle_deg=ang,
                        anchor=el.attrib.get("text-anchor", "start"),
                    )
                )
        for child in el:
            _walk(child, cat, sw)

    _walk(root, None, default_sw)
    return VectorDocument(width=w, height=h, lines=lines, arcs=arcs, circles=circles, texts=texts)


def validate_svg(
    svg_source: str | Path,
    *,
    expected_size: Optional[Tuple[int, int]] = None,
) -> ValidationReport:
    """Validate an SVG against Tianchi 532537 whole-problem and per-element constraints."""
    svg_text = Path(svg_source).read_text(encoding="utf-8") if isinstance(svg_source, Path) else svg_source
    report = ValidationReport(valid=True)

    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:
        report.valid = False
        report.fatal_errors.append(f"XML parse error: {exc}")
        return report

    if root.tag != f"{{{SVG_NS}}}svg":
        report.valid = False
        report.fatal_errors.append(f"Missing or wrong SVG namespace on root tag: {root.tag}")

    try:
        w = int(round(float(root.attrib["width"].replace("px", ""))))
        h = int(round(float(root.attrib["height"].replace("px", ""))))
        report.width, report.height = w, h
    except Exception:
        report.valid = False
        report.fatal_errors.append("Missing or invalid width/height attributes on <svg>.")
        w, h = -1, -1

    vb = root.attrib.get("viewBox", "")
    vb_parts = [p for p in re.split(r"[,\s]+", vb.strip()) if p]
    if len(vb_parts) != 4:
        report.valid = False
        report.fatal_errors.append(f"Missing or invalid viewBox: {vb!r}")
    else:
        vx, vy, vw, vh = (float(p) for p in vb_parts)
        if abs(vx) > 1e-3 or abs(vy) > 1e-3 or abs(vw - w) > 0.5 or abs(vh - h) > 0.5:
            report.valid = False
            report.fatal_errors.append(f"viewBox {vb!r} does not match width/height ({w}, {h}).")

    if expected_size is not None and (w, h) != expected_size:
        report.valid = False
        report.fatal_errors.append(
            f"SVG size ({w}, {h}) does not match input PNG size {expected_size}."
        )

    lowered = svg_text.lower()
    if "data:image" in lowered or "http://" in lowered.replace(SVG_NS, "") or "https://" in lowered.replace(SVG_NS, ""):
        # Check attributes rather than text content to avoid false positives on text URLs.
        pass

    sem_found: Set[str] = set()
    for el in root.iter():
        tag = _local_name(el.tag)
        if tag in ("image", "use", "script", "foreignObject"):
            report.valid = False
            report.fatal_errors.append(f"Forbidden embedded/external element <{tag}>.")
            continue
        if tag not in _ALLOWED_TAGS:
            report.warnings.append(f"Disallowed element <{tag}> will be ignored or penalized.")
        for ak, av in el.attrib.items():
            lak = _local_name(ak).lower()
            if lak in ("href", "src"):
                report.valid = False
                report.fatal_errors.append(f"External resource reference {ak}={av!r} is forbidden.")
        if tag == "g" and "transform" in el.attrib:
            report.warnings.append("Geometry <g> carries transform and will be ignored by Tianchi grader.")
        if tag == "text" and "transform" in el.attrib.get("style", "").lower():
            report.warnings.append("<text> uses style transform and will be ignored; use transform attribute.")

        sem = el.attrib.get("data-semantic-name")
        if sem:
            if sem not in ALL_VALID_SEMANTIC_NAMES:
                report.warnings.append(f"Unknown data-semantic-name={sem!r}.")
            else:
                sem_found.add(sem)

        if tag == "line":
            report.line_count += 1
            for req in ("x1", "y1", "x2", "y2"):
                if req not in el.attrib:
                    report.warnings.append(f"<line> missing {req}.")
        elif tag == "path":
            report.arc_count += 1
            d = el.attrib.get("d", "")
            m = _ARC_PATH_RE.match(d)
            if not m:
                report.warnings.append(f"<path> is not a single circular arc command: {d[:48]!r}")
            else:
                rx, ry = float(m.group(3)), float(m.group(4))
                if abs(rx - ry) > 0.05:
                    report.warnings.append(f"<path> arc is non-circular (rx={rx}, ry={ry}).")
        elif tag == "circle":
            report.circle_count += 1
        elif tag == "text":
            report.text_count += 1

    report.semantic_classes_found = sorted(sem_found)
    return report


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    pattern: List[float],
    width: int,
) -> None:
    dx, dy = x2 - x1, y2 - y1
    total = math.hypot(dx, dy)
    if total < 1e-3:
        return
    ux, uy = dx / total, dy / total
    pos = 0.0
    idx = 0
    draw_on = True
    while pos < total:
        seg = pattern[idx % len(pattern)]
        end = min(total, pos + seg)
        if draw_on:
            draw.line(
                [(x1 + ux * pos, y1 + uy * pos), (x1 + ux * end, y1 + uy * end)],
                fill=255,
                width=width,
            )
        pos = end
        idx += 1
        draw_on = not draw_on


def rasterize_doc(
    doc: VectorDocument,
    *,
    stroke_scale: float = 1.0,
    ignore_dashes: bool = False,
) -> np.ndarray:
    """Rasterize VectorDocument geometry (stripping <text>) to a boolean mask."""
    img = Image.new("L", (int(doc.width), int(doc.height)), 0)
    draw = ImageDraw.Draw(img)

    for ln in doc.lines:
        w = max(1, int(round(ln.stroke_width * stroke_scale)))
        pat = None if ignore_dashes else _parse_dash_pattern(ln.dash_pattern)
        if pat:
            _draw_dashed_line(draw, ln.x1, ln.y1, ln.x2, ln.y2, pat, w)
        else:
            draw.line([(ln.x1, ln.y1), (ln.x2, ln.y2)], fill=255, width=w)

    for arc in doc.arcs:
        w = max(1, int(round(arc.stroke_width * stroke_scale)))
        steps = max(16, int(math.ceil(abs(arc.span_deg) / 3.0)))
        pts: List[Tuple[float, float]] = []
        sign = 1.0 if arc.sweep else -1.0
        for s in range(steps + 1):
            ang = math.radians(arc.start_deg + sign * arc.span_deg * (s / steps))
            pts.append((arc.cx + arc.r * math.cos(ang), arc.cy + arc.r * math.sin(ang)))
        if len(pts) >= 2:
            draw.line(pts, fill=255, width=w)

    for c in doc.circles:
        w = max(1, int(round(c.stroke_width * stroke_scale)))
        bbox = [c.cx - c.r, c.cy - c.r, c.cx + c.r, c.cy + c.r]
        draw.ellipse(bbox, outline=255, width=w)

    return np.asarray(img, dtype=np.uint8) > 0


def evaluate_rasters(
    pred_mask: np.ndarray,
    ref_mask: np.ndarray,
    *,
    tolerance_px: float = 4.0,
) -> RasterMetrics:
    """Compute exact IoU, Dice/F1, tolerance-aware bidirectional F1, Chamfer, and Hausdorff95."""
    pred = pred_mask.astype(bool)
    ref = ref_mask.astype(bool)

    inter = int(np.sum(pred & ref))
    union = int(np.sum(pred | ref))
    p_sum = int(np.sum(pred))
    r_sum = int(np.sum(ref))

    iou = inter / union if union > 0 else 1.0
    precision = inter / p_sum if p_sum > 0 else (1.0 if r_sum == 0 else 0.0)
    recall = inter / r_sum if r_sum > 0 else (1.0 if p_sum == 0 else 0.0)
    dice = (2.0 * inter / (p_sum + r_sum)) if (p_sum + r_sum) > 0 else 1.0

    if p_sum == 0 or r_sum == 0:
        empty_match = 1.0 if (p_sum == 0 and r_sum == 0) else 0.0
        dist_fail = 0.0 if (p_sum == 0 and r_sum == 0) else float(max(pred.shape))
        return RasterMetrics(
            iou=iou,
            dice_f1=dice,
            precision=precision,
            recall=recall,
            tol_coverage_f1=empty_match,
            tol_precision=empty_match,
            tol_recall=empty_match,
            chamfer_px=dist_fail,
            hausdorff95_px=dist_fail,
            tolerance_px=tolerance_px,
        )

    dt_to_ref = compute_distance_transform(~ref)
    dt_to_pred = compute_distance_transform(~pred)

    d_p2r = dt_to_ref[pred]
    d_r2p = dt_to_pred[ref]

    tol_p = float(np.mean(d_p2r <= tolerance_px))
    tol_r = float(np.mean(d_r2p <= tolerance_px))
    tol_f1 = (2.0 * tol_p * tol_r / (tol_p + tol_r)) if (tol_p + tol_r) > 0 else 0.0

    chamfer = 0.5 * (float(np.mean(d_p2r)) + float(np.mean(d_r2p)))
    h95 = max(float(np.percentile(d_p2r, 95)), float(np.percentile(d_r2p, 95)))

    return RasterMetrics(
        iou=iou,
        dice_f1=dice,
        precision=precision,
        recall=recall,
        tol_coverage_f1=tol_f1,
        tol_precision=tol_p,
        tol_recall=tol_r,
        chamfer_px=chamfer,
        hausdorff95_px=h95,
        tolerance_px=tolerance_px,
    )


def _sample_primitive_points(prim: LinePrimitive | ArcPrimitive | CirclePrimitive, step: float = 3.0) -> np.ndarray:
    if isinstance(prim, LinePrimitive):
        n = max(2, int(math.ceil(prim.length / step)) + 1)
        t = np.linspace(0.0, 1.0, n)
        xs = prim.x1 + t * (prim.x2 - prim.x1)
        ys = prim.y1 + t * (prim.y2 - prim.y1)
        return np.column_stack([xs, ys])
    if isinstance(prim, ArcPrimitive):
        n = max(5, int(math.ceil(prim.arc_length / step)) + 1)
        sign = 1.0 if prim.sweep else -1.0
        angs = np.radians(prim.start_deg + sign * prim.span_deg * np.linspace(0.0, 1.0, n))
        return np.column_stack([prim.cx + prim.r * np.cos(angs), prim.cy + prim.r * np.sin(angs)])
    circ = 2.0 * math.pi * prim.r
    n = max(12, int(math.ceil(circ / step)))
    angs = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack([prim.cx + prim.r * np.cos(angs), prim.cy + prim.r * np.sin(angs)])


def _length_of_prim(prim: LinePrimitive | ArcPrimitive | CirclePrimitive) -> float:
    if isinstance(prim, LinePrimitive):
        return prim.length
    if isinstance(prim, ArcPrimitive):
        return prim.arc_length
    return 2.0 * math.pi * prim.r


def _coverage_f1_for_sets(
    preds: Sequence[LinePrimitive | ArcPrimitive | CirclePrimitive],
    refs: Sequence[LinePrimitive | ArcPrimitive | CirclePrimitive],
    width: int,
    height: int,
    tolerance_px: float = 4.0,
) -> float:
    """Length-weighted geometric matching F1 supporting collinear segmentation & arc/circle equivalence."""
    if not preds and not refs:
        return 1.0
    if not preds or not refs:
        return 0.0

    def _rasterize_subset(items: Sequence[LinePrimitive | ArcPrimitive | CirclePrimitive]) -> np.ndarray:
        img = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(img)
        for p in items:
            if isinstance(p, LinePrimitive):
                draw.line([(p.x1, p.y1), (p.x2, p.y2)], fill=255, width=1)
            elif isinstance(p, ArcPrimitive):
                pts = _sample_primitive_points(p, step=2.5)
                draw.line([tuple(pt) for pt in pts], fill=255, width=1)
            else:
                draw.ellipse([p.cx - p.r, p.cy - p.r, p.cx + p.r, p.cy + p.r], outline=255, width=1)
        return np.asarray(img, dtype=np.uint8) > 0

    pred_mask = _rasterize_subset(preds)
    ref_mask = _rasterize_subset(refs)
    dt_ref = compute_distance_transform(~ref_mask)
    dt_pred = compute_distance_transform(~pred_mask)

    pred_len_total = 0.0
    pred_len_hit = 0.0
    for p in preds:
        pts = _sample_primitive_points(p, step=3.0)
        xi = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, width - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, height - 1)
        frac = float(np.mean(dt_ref[yi, xi] <= tolerance_px))
        ln = max(1.0, _length_of_prim(p))
        pred_len_total += ln
        pred_len_hit += ln * frac

    ref_len_total = 0.0
    ref_len_hit = 0.0
    for r in refs:
        pts = _sample_primitive_points(r, step=3.0)
        xi = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, width - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, height - 1)
        frac = float(np.mean(dt_pred[yi, xi] <= tolerance_px))
        ln = max(1.0, _length_of_prim(r))
        ref_len_total += ln
        ref_len_hit += ln * frac

    prec = pred_len_hit / max(1e-6, pred_len_total)
    rec = ref_len_hit / max(1e-6, ref_len_total)
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def _text_matching_f1(
    preds: Sequence[TextPrimitive],
    refs: Sequence[TextPrimitive],
) -> float:
    """Character-level matching F1 approximating Tianchi 532537's 10% text rubric."""
    def _expand_chars(items: Sequence[TextPrimitive]) -> List[Tuple[str, float, float, float, float]]:
        out: List[Tuple[str, float, float, float, float]] = []
        for it in items:
            txt = normalize_rebar_text(it.text).replace(" ", "")
            if not txt:
                continue
            cx, cy = text_center(it)
            n = len(txt)
            rad = math.radians(it.angle_deg)
            ux, uy = math.cos(rad), math.sin(rad)
            step = it.font_size * 0.65
            start_off = -0.5 * (n - 1) * step
            for k, ch in enumerate(txt):
                off = start_off + k * step
                out.append((ch, cx + ux * off, cy + uy * off, it.font_size, it.angle_deg % 180.0))
        return out

    p_chars = _expand_chars(preds)
    r_chars = _expand_chars(refs)
    if not p_chars and not r_chars:
        return 1.0
    if not p_chars or not r_chars:
        return 0.0

    used_p: Set[int] = set()
    matched = 0
    for rch, rx, ry, rh, rang in r_chars:
        best_idx = None
        best_dist = 1e9
        for pi, (pch, px, py, ph, pang) in enumerate(p_chars):
            if pi in used_p or pch != rch:
                continue
            if not (0.5 * rh <= ph <= 2.0 * rh):
                continue
            adiff = abs(pang - rang) % 180.0
            if min(adiff, 180.0 - adiff) > 30.0:
                continue
            dist = math.hypot(px - rx, py - ry)
            if dist <= 0.5 * rh and dist < best_dist:
                best_dist = dist
                best_idx = pi
        if best_idx is not None:
            used_p.add(best_idx)
            matched += 1
    prec = matched / len(p_chars)
    rec = matched / len(r_chars)
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def evaluate_against_reference(
    pred_doc: VectorDocument,
    ref_doc: VectorDocument,
    *,
    tolerance_px: float = 4.0,
) -> TianchiProxyScore:
    """Compute Tianchi 532537 40/30/20/10 proxy score (0-100) against a reference SVG document."""
    w, h = ref_doc.width, ref_doc.height
    pred_prims: List[LinePrimitive | ArcPrimitive | CirclePrimitive] = [
        *pred_doc.lines,
        *pred_doc.arcs,
        *pred_doc.circles,
    ]
    ref_prims: List[LinePrimitive | ArcPrimitive | CirclePrimitive] = [
        *ref_doc.lines,
        *ref_doc.arcs,
        *ref_doc.circles,
    ]

    # 40% Vector primitive geometric matching F1.
    prim_f1 = _coverage_f1_for_sets(pred_prims, ref_prims, w, h, tolerance_px=tolerance_px)

    # 30% Engineering semantic macro-F1 across union of target classes appearing in pred or ref.
    target_set = frozenset(SEMANTIC_CLASSES)
    pred_by_cls: Dict[str, List[LinePrimitive | ArcPrimitive | CirclePrimitive]] = {}
    ref_by_cls: Dict[str, List[LinePrimitive | ArcPrimitive | CirclePrimitive]] = {}
    for p in pred_prims:
        if p.semantic_name in target_set:
            pred_by_cls.setdefault(p.semantic_name, []).append(p)
    for r in ref_prims:
        if r.semantic_name in target_set:
            ref_by_cls.setdefault(r.semantic_name, []).append(r)

    union_classes = sorted(set(pred_by_cls) | set(ref_by_cls))
    per_class: Dict[str, float] = {}
    for cls_name in union_classes:
        per_class[cls_name] = _coverage_f1_for_sets(
            pred_by_cls.get(cls_name, ()),
            ref_by_cls.get(cls_name, ()),
            w,
            h,
            tolerance_px=tolerance_px,
        )
    sem_macro = float(np.mean(list(per_class.values()))) if per_class else 1.0

    # 20% Rendering consistency (geometry-only, text stripped).
    pred_mask = rasterize_doc(pred_doc, stroke_scale=1.0)
    ref_mask = rasterize_doc(ref_doc, stroke_scale=1.0)
    render_metrics = evaluate_rasters(pred_mask, ref_mask, tolerance_px=tolerance_px)

    # 10% Text recognition & localization.
    txt_f1 = _text_matching_f1(pred_doc.texts, ref_doc.texts)

    total = 100.0 * (0.40 * prim_f1 + 0.30 * sem_macro + 0.20 * render_metrics.tol_coverage_f1 + 0.10 * txt_f1)
    return TianchiProxyScore(
        total_score=total,
        primitive_f1=prim_f1,
        semantic_macro_f1=sem_macro,
        render_f1=render_metrics.tol_coverage_f1,
        text_f1=txt_f1,
        per_class_f1=per_class,
        pred_primitive_count=len(pred_prims),
        ref_primitive_count=len(ref_prims),
    )
