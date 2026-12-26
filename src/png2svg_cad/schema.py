"""Canonical CAD primitive schema and Tianchi 532537 compliant SVG serialization."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape

# Official 30 target engineering object classes from Tianchi 532537.
SEMANTIC_CLASSES: Tuple[str, ...] = (
    "grid",
    "single_leaf_door",
    "double_leaf_door",
    "unequal_leaf_double_door",
    "other_door",
    "elevator",
    "stairs",
    "sink",
    "urinal",
    "toilet",
    "bathtub",
    "squat_toilet",
    "other_plumbing_fixture",
    "drain",
    "table",
    "chair",
    "bed",
    "sofa",
    "opening",
    "glass",
    "wall",
    "concrete_column",
    "steel_column",
    "concrete_beam",
    "steel_beam",
    "parking_space",
    "foundation",
    "pile",
    "rebar",
    "fire_hydrant",
)

ANNOTATION_CLASS = "annotation"
ALL_VALID_SEMANTIC_NAMES = frozenset(SEMANTIC_CLASSES) | {ANNOTATION_CLASS}

# Visualization palette (used only when colorize=True for HTML previews, never default submissions).
SEMANTIC_COLORS: Dict[str, str] = {
    "wall": "#1f2937",
    "concrete_column": "#dc2626",
    "steel_column": "#b91c1c",
    "concrete_beam": "#ea580c",
    "steel_beam": "#c2410c",
    "grid": "#64748b",
    "single_leaf_door": "#16a34a",
    "double_leaf_door": "#15803d",
    "unequal_leaf_double_door": "#059669",
    "other_door": "#0d9488",
    "glass": "#0284c7",
    "opening": "#38bdf8",
    "stairs": "#7c3aed",
    "elevator": "#6d28d9",
    "annotation": "#2563eb",
    "foundation": "#78350f",
    "pile": "#92400e",
    "rebar": "#be123c",
    "fire_hydrant": "#e11d48",
    "parking_space": "#4f46e5",
    "sink": "#0891b2",
    "toilet": "#0e7490",
    "urinal": "#06b6d4",
    "bathtub": "#22d3ee",
    "squat_toilet": "#14b8a6",
    "other_plumbing_fixture": "#2dd4bf",
    "drain": "#0f766e",
    "table": "#a16207",
    "chair": "#ca8a04",
    "bed": "#854d0e",
    "sofa": "#b45309",
}

LAYER_ORDER: Tuple[str, ...] = (
    "grid",
    "foundation",
    "pile",
    "wall",
    "concrete_column",
    "steel_column",
    "concrete_beam",
    "steel_beam",
    "opening",
    "glass",
    "single_leaf_door",
    "double_leaf_door",
    "unequal_leaf_double_door",
    "other_door",
    "stairs",
    "elevator",
    "rebar",
    "parking_space",
    "fire_hydrant",
    "sink",
    "toilet",
    "urinal",
    "bathtub",
    "squat_toilet",
    "other_plumbing_fixture",
    "drain",
    "table",
    "chair",
    "bed",
    "sofa",
    "annotation",
)

_REBAR_EQUIV_RE = re.compile(r"(?<=\d)[ΦφϕΦ⌀Øø](?=\d)")


def fmt_num(val: float, decimals: int = 2) -> str:
    """Format coordinate concisely without trailing zeros or -0."""
    rounded = round(float(val), decimals)
    if abs(rounded) < 10 ** (-decimals - 1):
        rounded = 0.0
    text = f"{rounded:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text if text != "-0" else "0"


def normalize_rebar_text(text: str) -> str:
    """Normalize equivalent CAD characters (e.g. 6Φ25 -> 6B25, fullwidth digits/space)."""
    if not text:
        return ""
    out_chars: List[str] = []
    for ch in text.strip():
        code = ord(ch)
        if 0xFF01 <= code <= 0xFF5E:
            out_chars.append(chr(code - 0xFEE0))
        elif code == 0x3000:
            out_chars.append(" ")
        else:
            out_chars.append(ch)
    norm = "".join(out_chars)
    norm = norm.replace("×", "x").replace("X", "x")
    norm = _REBAR_EQUIV_RE.sub("B", norm)
    # Also normalize lowercase rebar grade letter 'b' between digits.
    norm = re.sub(r"(?<=\d)b(?=\d)", "B", norm)
    norm = re.sub(r"\s+", " ", norm)
    return norm.upper().replace("X", "x")


@dataclass
class LinePrimitive:
    x1: float
    y1: float
    x2: float
    y2: float
    stroke_width: float = 1.5
    is_dashed: bool = False
    dash_pattern: Optional[str] = None
    semantic_name: Optional[str] = None
    color_hint: Optional[str] = None
    confidence: float = 1.0

    @property
    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)

    @property
    def angle_deg(self) -> float:
        """Line orientation normalized to [0, 180)."""
        ang = math.degrees(math.atan2(self.y2 - self.y1, self.x2 - self.x1)) % 180.0
        return ang if ang < 180.0 else 0.0

    @property
    def midpoint(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


@dataclass
class ArcPrimitive:
    """Single equal-radius circular arc matching SVG M x1 y1 A r r 0 large sweep x2 y2."""

    x1: float
    y1: float
    x2: float
    y2: float
    r: float
    large_arc: int
    sweep: int
    cx: float
    cy: float
    start_deg: float
    end_deg: float
    span_deg: float
    stroke_width: float = 1.5
    is_dashed: bool = False
    dash_pattern: Optional[str] = None
    semantic_name: Optional[str] = None
    color_hint: Optional[str] = None
    confidence: float = 1.0

    @property
    def arc_length(self) -> float:
        return self.r * math.radians(abs(self.span_deg))


@dataclass
class CirclePrimitive:
    cx: float
    cy: float
    r: float
    stroke_width: float = 1.5
    is_dashed: bool = False
    dash_pattern: Optional[str] = None
    semantic_name: Optional[str] = None
    color_hint: Optional[str] = None
    confidence: float = 1.0


@dataclass
class TextPrimitive:
    text: str
    x: float
    y: float
    font_size: float = 20.0
    angle_deg: float = 0.0
    anchor: str = "start"
    confidence: float = 1.0
    source: str = "ocr"


@dataclass
class VectorDocument:
    width: int
    height: int
    lines: List[LinePrimitive] = field(default_factory=list)
    arcs: List[ArcPrimitive] = field(default_factory=list)
    circles: List[CirclePrimitive] = field(default_factory=list)
    texts: List[TextPrimitive] = field(default_factory=list)
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def primitive_count(self) -> int:
        return len(self.lines) + len(self.arcs) + len(self.circles)

    @property
    def semantic_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for item in (*self.lines, *self.arcs, *self.circles):
            key = item.semantic_name or "auxiliary"
            counts[key] = counts.get(key, 0) + 1
        return counts


def arc_from_center(
    cx: float,
    cy: float,
    r: float,
    start_deg: float,
    end_deg: float,
    sweep: int = 1,
    stroke_width: float = 1.5,
    semantic_name: Optional[str] = None,
    color_hint: Optional[str] = None,
    confidence: float = 1.0,
) -> ArcPrimitive:
    """Build an ArcPrimitive from center, radius, angles (screen coords, Y down)."""
    s_rad = math.radians(start_deg)
    e_rad = math.radians(end_deg)
    x1 = cx + r * math.cos(s_rad)
    y1 = cy + r * math.sin(s_rad)
    x2 = cx + r * math.cos(e_rad)
    y2 = cy + r * math.sin(e_rad)
    if sweep == 1:
        span = (end_deg - start_deg) % 360.0
    else:
        span = (start_deg - end_deg) % 360.0
    if span == 0.0:
        span = 360.0
    large_arc = 1 if span > 180.0 else 0
    sd = start_deg % 360.0
    ed = end_deg % 360.0
    return ArcPrimitive(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        r=r,
        large_arc=large_arc,
        sweep=sweep,
        cx=cx,
        cy=cy,
        start_deg=0.0 if sd >= 360.0 else sd,
        end_deg=0.0 if ed >= 360.0 else ed,
        span_deg=span,
        stroke_width=stroke_width,
        semantic_name=semantic_name,
        color_hint=color_hint,
        confidence=confidence,
    )


def svg_arc_to_center(
    x1: float,
    y1: float,
    rx: float,
    ry: float,
    large_arc: int,
    sweep: int,
    x2: float,
    y2: float,
) -> Optional[Tuple[float, float, float, float, float, float]]:
    """SVG endpoint-to-center arc conversion for circular arcs (returns cx, cy, r, start_deg, end_deg, span_deg)."""
    if rx <= 0 or ry <= 0:
        return None
    r = 0.5 * (abs(rx) + abs(ry))
    dx = 0.5 * (x1 - x2)
    dy = 0.5 * (y1 - y2)
    d2 = dx * dx + dy * dy
    if d2 < 1e-12:
        return None
    r2 = r * r
    if d2 > r2:
        r = math.sqrt(d2)
        r2 = r * r
    coef = math.sqrt(max(0.0, (r2 - d2) / d2))
    if bool(large_arc) == bool(sweep):
        coef = -coef
    cxp = coef * dy
    cyp = -coef * dx
    cx = cxp + 0.5 * (x1 + x2)
    cy = cyp + 0.5 * (y1 + y2)
    start_deg = math.degrees(math.atan2(y1 - cy, x1 - cx)) % 360.0
    end_deg = math.degrees(math.atan2(y2 - cy, x2 - cx)) % 360.0
    if start_deg >= 360.0 - 1e-9:
        start_deg = 0.0
    if end_deg >= 360.0 - 1e-9:
        end_deg = 0.0
    if sweep:
        span_deg = (end_deg - start_deg) % 360.0
    else:
        span_deg = (start_deg - end_deg) % 360.0
    if span_deg < 1e-6:
        span_deg = 360.0
    return (cx, cy, r, start_deg, end_deg, span_deg)


def _format_semantic_attr(name: Optional[str]) -> str:
    if name and name in ALL_VALID_SEMANTIC_NAMES:
        return f' data-semantic-name="{name}"'
    return ""


def _render_line(line: LinePrimitive, colorize: bool) -> str:
    attrs = [
        f'x1="{fmt_num(line.x1)}"',
        f'y1="{fmt_num(line.y1)}"',
        f'x2="{fmt_num(line.x2)}"',
        f'y2="{fmt_num(line.y2)}"',
    ]
    if abs(line.stroke_width - 1.5) > 0.2:
        attrs.append(f'stroke-width="{fmt_num(line.stroke_width, 1)}"')
    if line.dash_pattern:
        attrs.append(f'stroke-dasharray="{line.dash_pattern}"')
    elif line.is_dashed:
        attrs.append('stroke-dasharray="12,6"')
    if colorize:
        color = SEMANTIC_COLORS.get(line.semantic_name or "", "#475569")
        attrs.append(f'stroke="{color}"')
    sem = _format_semantic_attr(line.semantic_name)
    return f'<line {" ".join(attrs)}{sem}/>'


def _render_arc(arc: ArcPrimitive, colorize: bool) -> str:
    d = (
        f"M {fmt_num(arc.x1)} {fmt_num(arc.y1)} "
        f"A {fmt_num(arc.r)} {fmt_num(arc.r)} 0 {int(arc.large_arc)} {int(arc.sweep)} "
        f"{fmt_num(arc.x2)} {fmt_num(arc.y2)}"
    )
    attrs = [f'd="{d}"']
    if abs(arc.stroke_width - 1.5) > 0.2:
        attrs.append(f'stroke-width="{fmt_num(arc.stroke_width, 1)}"')
    if arc.dash_pattern:
        attrs.append(f'stroke-dasharray="{arc.dash_pattern}"')
    elif arc.is_dashed:
        attrs.append('stroke-dasharray="12,6"')
    if colorize:
        color = SEMANTIC_COLORS.get(arc.semantic_name or "", "#475569")
        attrs.append(f'stroke="{color}"')
    sem = _format_semantic_attr(arc.semantic_name)
    return f'<path {" ".join(attrs)}{sem}/>'


def _render_circle(circle: CirclePrimitive, colorize: bool) -> str:
    attrs = [
        f'cx="{fmt_num(circle.cx)}"',
        f'cy="{fmt_num(circle.cy)}"',
        f'r="{fmt_num(circle.r)}"',
    ]
    if abs(circle.stroke_width - 1.5) > 0.2:
        attrs.append(f'stroke-width="{fmt_num(circle.stroke_width, 1)}"')
    if circle.dash_pattern:
        attrs.append(f'stroke-dasharray="{circle.dash_pattern}"')
    elif circle.is_dashed:
        attrs.append('stroke-dasharray="12,6"')
    if colorize:
        color = SEMANTIC_COLORS.get(circle.semantic_name or "", "#475569")
        attrs.append(f'stroke="{color}"')
    sem = _format_semantic_attr(circle.semantic_name)
    return f'<circle {" ".join(attrs)}{sem}/>'


def _render_text(item: TextPrimitive, colorize: bool) -> str:
    fill = "#0f172a" if colorize else "black"
    attrs = [
        f'x="{fmt_num(item.x)}"',
        f'y="{fmt_num(item.y)}"',
        f'font-size="{fmt_num(item.font_size, 1)}"',
        'font-family="Noto Sans CJK SC, WenQuanYi Zen Hei, sans-serif"',
        f'fill="{fill}"',
        'stroke="none"',
    ]
    if item.anchor and item.anchor != "start":
        attrs.append(f'text-anchor="{item.anchor}"')
    # Tianchi 532537 requires transform directly on <text>, never in style/CSS.
    if abs(item.angle_deg) > 0.5:
        attrs.append(
            f'transform="rotate({fmt_num(item.angle_deg, 1)} {fmt_num(item.x)} {fmt_num(item.y)})"'
        )
    content = xml_escape(item.text)
    return f'<text {" ".join(attrs)}>{content}</text>'


def to_svg(
    doc: VectorDocument,
    *,
    colorize: bool = False,
    include_layer_groups: bool = True,
) -> str:
    """Serialize VectorDocument to valid Tianchi 532537 SVG XML.

    Only <line>, single-arc <path>, <circle>, and <text> are emitted.
    Layer <g> groups never carry a transform attribute.
    """
    w = int(doc.width)
    h = int(doc.height)
    header = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" stroke="black" stroke-width="1.5" fill="none">'
    )
    out: List[str] = [header]

    if not include_layer_groups:
        for line in doc.lines:
            out.append(f"  {_render_line(line, colorize)}")
        for arc in doc.arcs:
            out.append(f"  {_render_arc(arc, colorize)}")
        for circle in doc.circles:
            out.append(f"  {_render_circle(circle, colorize)}")
        for txt in doc.texts:
            out.append(f"  {_render_text(txt, colorize)}")
        out.append("</svg>")
        return "\n".join(out) + "\n"

    grouped: Dict[str, List[str]] = {}
    for line in doc.lines:
        cat = line.semantic_name if line.semantic_name in ALL_VALID_SEMANTIC_NAMES else "other"
        grouped.setdefault(cat, []).append(_render_line(line, colorize))
    for arc in doc.arcs:
        cat = arc.semantic_name if arc.semantic_name in ALL_VALID_SEMANTIC_NAMES else "other"
        grouped.setdefault(cat, []).append(_render_arc(arc, colorize))
    for circle in doc.circles:
        cat = circle.semantic_name if circle.semantic_name in ALL_VALID_SEMANTIC_NAMES else "other"
        grouped.setdefault(cat, []).append(_render_circle(circle, colorize))

    ordered_cats = [c for c in LAYER_ORDER if c in grouped]
    for c in sorted(grouped):
        if c not in ordered_cats:
            ordered_cats.append(c)

    for cat in ordered_cats:
        items = grouped[cat]
        out.append(f'  <g id="layer_{cat}" data-category="{cat}">')
        for el in items:
            out.append(f"    {el}")
        out.append("  </g>")

    if doc.texts:
        out.append('  <g id="layer_text_annotation" data-category="text_annotation">')
        for txt in doc.texts:
            out.append(f"    {_render_text(txt, colorize)}")
        out.append("  </g>")

    out.append("</svg>")
    return "\n".join(out) + "\n"
