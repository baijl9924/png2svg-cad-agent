"""Realistic synthetic Chinese architectural & structural CAD drawing generator."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .schema import (
    ArcPrimitive,
    CirclePrimitive,
    LinePrimitive,
    TextPrimitive,
    VectorDocument,
    arc_from_center,
    to_svg,
)

_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/arphic/ukai.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _find_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


@dataclass
class SyntheticCase:
    case_id: str
    title: str
    discipline: str
    ref_doc: VectorDocument
    png_array: np.ndarray  # RGB uint8
    instruction_md: str
    dark_mode: bool = False


def _add_rect_lines(
    lines: List[LinePrimitive],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    sw: float = 2.0,
    sem: Optional[str] = None,
    color: Optional[str] = None,
) -> None:
    lines.append(LinePrimitive(x0, y0, x1, y0, stroke_width=sw, semantic_name=sem, color_hint=color))
    lines.append(LinePrimitive(x1, y0, x1, y1, stroke_width=sw, semantic_name=sem, color_hint=color))
    lines.append(LinePrimitive(x1, y1, x0, y1, stroke_width=sw, semantic_name=sem, color_hint=color))
    lines.append(LinePrimitive(x0, y1, x0, y0, stroke_width=sw, semantic_name=sem, color_hint=color))


def _add_grid_axis(
    lines: List[LinePrimitive],
    circles: List[CirclePrimitive],
    texts: List[TextPrimitive],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str,
    *,
    bubble_r: float = 20.0,
) -> None:
    lines.append(
        LinePrimitive(
            x1,
            y1,
            x2,
            y2,
            stroke_width=1.5,
            is_dashed=True,
            dash_pattern="26,8,4,8",
            semantic_name="grid",
            color_hint="gray",
        )
    )
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    ux, uy = dx / max(1e-6, length), dy / max(1e-6, length)
    bx = x1 - ux * bubble_r
    by = y1 - uy * bubble_r
    circles.append(CirclePrimitive(bx, by, bubble_r, stroke_width=1.8, semantic_name="annotation"))
    texts.append(TextPrimitive(label, bx, by + 7.5, font_size=22.0, anchor="middle"))


def _add_door(
    lines: List[LinePrimitive],
    arcs: List[ArcPrimitive],
    hx: float,
    hy: float,
    r: float,
    start_deg: float,
    end_deg: float,
    sweep: int,
    *,
    leaf_deg: Optional[float] = None,
    sem: str = "single_leaf_door",
    color: Optional[str] = None,
) -> None:
    arcs.append(
        arc_from_center(hx, hy, r, start_deg, end_deg, sweep=sweep, stroke_width=2.0, semantic_name=sem, color_hint=color)
    )
    ld = end_deg if leaf_deg is None else leaf_deg
    rad = math.radians(ld)
    lines.append(
        LinePrimitive(
            hx,
            hy,
            hx + r * math.cos(rad),
            hy + r * math.sin(rad),
            stroke_width=2.4,
            semantic_name=sem,
            color_hint=color,
        )
    )


def _add_window_horiz(
    lines: List[LinePrimitive],
    x0: float,
    x1: float,
    yc: float,
    half_thick: float = 9.0,
    color: Optional[str] = None,
) -> None:
    for off in (-half_thick, -half_thick * 0.33, half_thick * 0.33, half_thick):
        lines.append(
            LinePrimitive(x0, yc + off, x1, yc + off, stroke_width=1.6, semantic_name="glass", color_hint=color)
        )


def _add_dim_horiz(
    lines: List[LinePrimitive],
    texts: List[TextPrimitive],
    x0: float,
    x1: float,
    y: float,
    y_ext_from: float,
    label: str,
) -> None:
    lines.append(LinePrimitive(x0, y, x1, y, stroke_width=1.3, semantic_name="annotation"))
    lines.append(LinePrimitive(x0, y_ext_from, x0, y + 8, stroke_width=1.2, semantic_name="annotation"))
    lines.append(LinePrimitive(x1, y_ext_from, x1, y + 8, stroke_width=1.2, semantic_name="annotation"))
    # 45-degree tick marks.
    for xt in (x0, x1):
        lines.append(LinePrimitive(xt - 7, y + 7, xt + 7, y - 7, stroke_width=1.8, semantic_name="annotation"))
    texts.append(TextPrimitive(label, 0.5 * (x0 + x1), y - 8, font_size=20.0, anchor="middle"))


def _add_dim_vert(
    lines: List[LinePrimitive],
    texts: List[TextPrimitive],
    y0: float,
    y1: float,
    x: float,
    x_ext_from: float,
    label: str,
) -> None:
    lines.append(LinePrimitive(x, y0, x, y1, stroke_width=1.3, semantic_name="annotation"))
    lines.append(LinePrimitive(x_ext_from, y0, x - 8, y0, stroke_width=1.2, semantic_name="annotation"))
    lines.append(LinePrimitive(x_ext_from, y1, x - 8, y1, stroke_width=1.2, semantic_name="annotation"))
    for yt in (y0, y1):
        lines.append(LinePrimitive(x - 7, yt + 7, x + 7, yt - 7, stroke_width=1.8, semantic_name="annotation"))
    texts.append(TextPrimitive(label, x - 12, 0.5 * (y0 + y1), font_size=20.0, angle_deg=-90.0, anchor="middle"))


def _render_synthetic_png(
    doc: VectorDocument,
    solid_col_boxes: List[Tuple[float, float, float, float]],
    *,
    dark_mode: bool = False,
    color_layers: bool = False,
    noise_sigma: float = 0.0,
    vignette: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Render synthetic drawing at 2x supersampling for crisp CAD anti-aliasing."""
    ss = 2
    w, h = doc.width, doc.height
    bg = (15, 23, 42) if dark_mode else (255, 255, 255)
    fg_default = (235, 240, 248) if dark_mode else (18, 20, 24)

    color_map_dark = {
        "wall": (248, 113, 113),
        "concrete_column": (239, 68, 68),
        "concrete_beam": (251, 146, 60),
        "glass": (56, 189, 248),
        "single_leaf_door": (74, 222, 128),
        "double_leaf_door": (74, 222, 128),
        "unequal_leaf_double_door": (52, 211, 153),
        "stairs": (196, 181, 253),
        "grid": (148, 163, 184),
        "annotation": (191, 219, 254),
    }

    img = Image.new("RGB", (w * ss, h * ss), bg)
    draw = ImageDraw.Draw(img)

    def _color_for(sem: Optional[str]) -> Tuple[int, int, int]:
        if color_layers and dark_mode and sem in color_map_dark:
            return color_map_dark[sem]
        return fg_default

    # Draw solid concrete columns first so perimeter aligns cleanly with reference lines.
    for x0, y0, x1, y1 in solid_col_boxes:
        col_fill = _color_for("concrete_column")
        draw.rectangle([x0 * ss, y0 * ss, x1 * ss, y1 * ss], fill=col_fill)

    # Lines (including dash/dash-dot rendering).
    for ln in doc.lines:
        color = _color_for(ln.semantic_name)
        lw = max(2, int(round(ln.stroke_width * ss)))
        if ln.dash_pattern:
            parts = [float(p) for p in ln.dash_pattern.split(",") if p]
            dx, dy = ln.x2 - ln.x1, ln.y2 - ln.y1
            total = math.hypot(dx, dy)
            ux, uy = dx / max(1e-6, total), dy / max(1e-6, total)
            pos = 0.0
            idx = 0
            draw_on = True
            while pos < total:
                seg = parts[idx % len(parts)]
                end = min(total, pos + seg)
                if draw_on:
                    draw.line(
                        [
                            ((ln.x1 + ux * pos) * ss, (ln.y1 + uy * pos) * ss),
                            ((ln.x1 + ux * end) * ss, (ln.y1 + uy * end) * ss),
                        ],
                        fill=color,
                        width=lw,
                    )
                pos = end
                idx += 1
                draw_on = not draw_on
        else:
            draw.line(
                [(ln.x1 * ss, ln.y1 * ss), (ln.x2 * ss, ln.y2 * ss)],
                fill=color,
                width=lw,
            )

    # Arcs.
    for arc in doc.arcs:
        color = _color_for(arc.semantic_name)
        lw = max(2, int(round(arc.stroke_width * ss)))
        steps = max(24, int(math.ceil(abs(arc.span_deg) / 2.0)))
        sign = 1.0 if arc.sweep else -1.0
        pts = []
        for s in range(steps + 1):
            ang = math.radians(arc.start_deg + sign * arc.span_deg * (s / steps))
            pts.append(((arc.cx + arc.r * math.cos(ang)) * ss, (arc.cy + arc.r * math.sin(ang)) * ss))
        draw.line(pts, fill=color, width=lw)

    # Circles.
    for c in doc.circles:
        color = _color_for(c.semantic_name)
        lw = max(2, int(round(c.stroke_width * ss)))
        draw.ellipse(
            [(c.cx - c.r) * ss, (c.cy - c.r) * ss, (c.cx + c.r) * ss, (c.cy + c.r) * ss],
            outline=color,
            width=lw,
        )

    # Texts (with rotation support).
    for txt in doc.texts:
        font = _find_cjk_font(max(12, int(round(txt.font_size * ss))))
        color = fg_default if not (color_layers and dark_mode) else (226, 232, 240)
        if abs(txt.angle_deg) <= 0.5:
            bbox = draw.textbbox((0, 0), txt.text, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            tx = txt.x * ss
            if txt.anchor == "middle":
                tx -= tw * 0.5
            elif txt.anchor == "end":
                tx -= tw
            ty = txt.y * ss - th * 0.85
            draw.text((tx, ty), txt.text, fill=color, font=font)
        else:
            tmp = Image.new("RGBA", (360 * ss, 80 * ss), (0, 0, 0, 0))
            td = ImageDraw.Draw(tmp)
            bbox = td.textbbox((0, 0), txt.text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            td.text((180 * ss - tw * 0.5, 40 * ss - th * 0.5), txt.text, fill=color + (255,), font=font)
            rot = tmp.rotate(-txt.angle_deg, resample=Image.BICUBIC, expand=True)
            px = int(round(txt.x * ss - rot.width * 0.5))
            py = int(round(txt.y * ss - rot.height * 0.5))
            img.paste(rot, (px, py), rot)

    out = img.resize((w, h), resample=Image.LANCZOS)
    arr = np.asarray(out, dtype=np.float32)

    if vignette > 0.0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * 0.5, h * 0.5
        r2 = ((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2
        if dark_mode:
            arr = arr + vignette * 22.0 * r2[:, :, None]
        else:
            arr = arr - vignette * 38.0 * r2[:, :, None]

    if noise_sigma > 0.0:
        rng = np.random.default_rng(seed)
        arr = arr + rng.normal(0.0, noise_sigma, size=arr.shape)

    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def build_arch_floorplan(
    case_id: str = "001",
    *,
    dark_mode: bool = False,
    color_layers: bool = False,
    noise_sigma: float = 0.0,
    vignette: float = 0.0,
) -> SyntheticCase:
    """Build a realistic 1600x1100 Chinese architectural floor plan."""
    w, h = 1600, 1100
    lines: List[LinePrimitive] = []
    arcs: List[ArcPrimitive] = []
    circles: List[CirclePrimitive] = []
    texts: List[TextPrimitive] = []
    solid_cols: List[Tuple[float, float, float, float]] = []

    # Outer auxiliary drawing frame (unlabeled per Tianchi 532537).
    _add_rect_lines(lines, 32, 32, w - 32, h - 32, sw=2.0, sem=None)

    # Axis grids (1-4 vertical, A-C horizontal).
    xs = [250.0, 620.0, 990.0, 1340.0]
    ys = [240.0, 560.0, 860.0]
    for xi, lbl in zip(xs, ("1", "2", "3", "4")):
        _add_grid_axis(lines, circles, texts, xi, 145.0, xi, 945.0, lbl)
    for yi, lbl in zip(ys, ("C", "B", "A")):
        _add_grid_axis(lines, circles, texts, 145.0, yi, 1430.0, yi, lbl)

    # Solid concrete columns at grid intersections.
    col_half = 18.0
    for xi in xs:
        for yi in ys:
            box = (xi - col_half, yi - col_half, xi + col_half, yi + col_half)
            solid_cols.append(box)
            _add_rect_lines(lines, *box, sw=2.4, sem="concrete_column")

    # Outer double-line structural walls with window/door gaps.
    wt = 10.0  # half wall thickness -> 20px wall band.
    # Top wall (C axis) with two windows between 1-2 and 2-3.
    for x0, x1 in ((268, 360), (500, 602), (638, 720), (880, 972), (1008, 1322)):
        lines.append(LinePrimitive(x0, ys[0] - wt, x1, ys[0] - wt, stroke_width=2.8, semantic_name="wall"))
        lines.append(LinePrimitive(x0, ys[0] + wt, x1, ys[0] + wt, stroke_width=2.8, semantic_name="wall"))
    _add_window_horiz(lines, 360, 500, ys[0])
    _add_window_horiz(lines, 720, 880, ys[0])

    # Bottom wall (A axis) with double-leaf entrance door (1-2) and window (2-3).
    for x0, x1 in ((268, 365), (505, 602), (638, 730), (870, 972), (1008, 1130), (1250, 1322)):
        lines.append(LinePrimitive(x0, ys[2] - wt, x1, ys[2] - wt, stroke_width=2.8, semantic_name="wall"))
        lines.append(LinePrimitive(x0, ys[2] + wt, x1, ys[2] + wt, stroke_width=2.8, semantic_name="wall"))
    _add_window_horiz(lines, 730, 870, ys[2])

    # Left & Right exterior walls.
    for y0, y1 in ((258, 542), (578, 842)):
        lines.append(LinePrimitive(xs[0] - wt, y0, xs[0] - wt, y1, stroke_width=2.8, semantic_name="wall"))
        lines.append(LinePrimitive(xs[0] + wt, y0, xs[0] + wt, y1, stroke_width=2.8, semantic_name="wall"))
        lines.append(LinePrimitive(xs[3] - wt, y0, xs[3] - wt, y1, stroke_width=2.8, semantic_name="wall"))
        lines.append(LinePrimitive(xs[3] + wt, y0, xs[3] + wt, y1, stroke_width=2.8, semantic_name="wall"))

    # Interior partition walls along B axis and grid 2 / 3 with door openings.
    for x0, x1 in ((268, 430), (500, 602), (638, 770), (840, 972)):
        lines.append(LinePrimitive(x0, ys[1] - 8, x1, ys[1] - 8, stroke_width=2.2, semantic_name="wall"))
        lines.append(LinePrimitive(x0, ys[1] + 8, x1, ys[1] + 8, stroke_width=2.2, semantic_name="wall"))
    for y0, y1 in ((258, 360), (435, 542), (578, 842)):
        lines.append(LinePrimitive(xs[1] - 8, y0, xs[1] - 8, y1, stroke_width=2.2, semantic_name="wall"))
        lines.append(LinePrimitive(xs[1] + 8, y0, xs[1] + 8, y1, stroke_width=2.2, semantic_name="wall"))
    for y0, y1 in ((258, 542), (578, 842)):
        lines.append(LinePrimitive(xs[2] - 8, y0, xs[2] - 8, y1, stroke_width=2.2, semantic_name="wall"))
        lines.append(LinePrimitive(xs[2] + 8, y0, xs[2] + 8, y1, stroke_width=2.2, semantic_name="wall"))

    # Double-leaf entrance door at bottom bay (1-2): symmetric 70px + 70px quarter arcs.
    _add_door(lines, arcs, 365.0, ys[2] - wt, 70.0, 270.0, 360.0, 1, leaf_deg=270.0, sem="double_leaf_door")
    _add_door(lines, arcs, 505.0, ys[2] - wt, 70.0, 180.0, 270.0, 1, leaf_deg=270.0, sem="double_leaf_door")

    # Unequal-leaf double door (子母门) at bottom bay (3-4): 80px + 40px.
    _add_door(lines, arcs, 1130.0, ys[2] - wt, 80.0, 270.0, 360.0, 1, leaf_deg=270.0, sem="unequal_leaf_double_door")
    _add_door(lines, arcs, 1250.0, ys[2] - wt, 40.0, 180.0, 270.0, 1, leaf_deg=270.0, sem="unequal_leaf_double_door")

    # Two single-leaf interior doors.
    _add_door(lines, arcs, 430.0, ys[1] - 8, 70.0, 270.0, 360.0, 1, leaf_deg=270.0, sem="single_leaf_door")
    _add_door(lines, arcs, 770.0, ys[1] - 8, 70.0, 270.0, 360.0, 1, leaf_deg=270.0, sem="single_leaf_door")
    _add_door(lines, arcs, xs[1] + 8, 360.0, 75.0, 0.0, 90.0, 1, leaf_deg=0.0, sem="single_leaf_door")

    # Staircase inside bay 3-4 (left flight, uniform horizontal treads + stringers).
    st_x0, st_x1 = 1035.0, 1165.0
    st_y0, st_y1 = 300.0, 520.0
    lines.append(LinePrimitive(st_x0, st_y0, st_x0, st_y1, stroke_width=2.0, semantic_name="stairs"))
    lines.append(LinePrimitive(st_x1, st_y0, st_x1, st_y1, stroke_width=2.0, semantic_name="stairs"))
    for k in range(10):
        yt = st_y0 + k * 24.0
        lines.append(LinePrimitive(st_x0, yt, st_x1, yt, stroke_width=1.6, semantic_name="stairs"))

    # Dimensions.
    _add_dim_horiz(lines, texts, xs[0], xs[1], 995.0, ys[2] + wt + 8, "3700")
    _add_dim_horiz(lines, texts, xs[1], xs[2], 995.0, ys[2] + wt + 8, "3700")
    _add_dim_horiz(lines, texts, xs[2], xs[3], 995.0, ys[2] + wt + 8, "3500")
    _add_dim_vert(lines, texts, ys[0], ys[1], 78.0, xs[0] - wt - 10, "3200")
    _add_dim_vert(lines, texts, ys[1], ys[2], 78.0, xs[0] - wt - 10, "3000")

    # Chinese labels.
    texts.extend(
        [
            TextPrimitive("主卧", 435.0, 400.0, font_size=26.0, anchor="middle"),
            TextPrimitive("次卧", 805.0, 400.0, font_size=26.0, anchor="middle"),
            TextPrimitive("客厅", 805.0, 725.0, font_size=28.0, anchor="middle"),
            TextPrimitive("楼梯间", 1250.0, 415.0, font_size=24.0, anchor="middle"),
            TextPrimitive("门厅", 435.0, 725.0, font_size=24.0, anchor="middle"),
            TextPrimitive("一层建筑平面图  1:100", 800.0, 1052.0, font_size=26.0, anchor="middle"),
        ]
    )

    ref_doc = VectorDocument(width=w, height=h, lines=lines, arcs=arcs, circles=circles, texts=texts)
    png_arr = _render_synthetic_png(
        ref_doc,
        solid_cols,
        dark_mode=dark_mode,
        color_layers=color_layers,
        noise_sigma=noise_sigma,
        vignette=vignette,
        seed=101 if not dark_mode else 303,
    )
    instr = (
        f"# 样题 {case_id} 说明\n\n"
        f"图纸类型：建筑施工图（一层平面图）\n"
        f"图像尺寸：{w} x {h}\n"
        "请输出符合规范的 SVG 矢量图纸，仅使用 line、单段圆弧 path、circle 和 text。\n"
    )
    return SyntheticCase(
        case_id=case_id,
        title="Dark CAD Colored Floor Plan" if dark_mode else "Architectural Floor Plan (一层建筑平面图)",
        discipline="architectural",
        ref_doc=ref_doc,
        png_array=png_arr,
        instruction_md=instr,
        dark_mode=dark_mode,
    )


def build_struct_framing(case_id: str = "002") -> SyntheticCase:
    """Build a noisy, slightly unevenly lit 1600x1100 Chinese structural framing drawing."""
    w, h = 1600, 1100
    lines: List[LinePrimitive] = []
    arcs: List[ArcPrimitive] = []
    circles: List[CirclePrimitive] = []
    texts: List[TextPrimitive] = []
    solid_cols: List[Tuple[float, float, float, float]] = []

    _add_rect_lines(lines, 32, 32, w - 32, h - 32, sw=2.0, sem=None)

    xs = [280.0, 680.0, 1080.0, 1380.0]
    ys = [240.0, 560.0, 840.0]
    for xi, lbl in zip(xs, ("1", "2", "3", "4")):
        _add_grid_axis(lines, circles, texts, xi, 145.0, xi, 925.0, lbl)
    for yi, lbl in zip(ys, ("C", "B", "A")):
        _add_grid_axis(lines, circles, texts, 165.0, yi, 1465.0, yi, lbl)

    col_half = 22.0
    for xi in xs:
        for yi in ys:
            box = (xi - col_half, yi - col_half, xi + col_half, yi + col_half)
            solid_cols.append(box)
            _add_rect_lines(lines, *box, sw=2.6, sem="concrete_column")

    # Concrete frame beams connecting column pairs (double lines, 14px separation).
    bt = 7.0
    for yi in ys:
        for x0, x1 in ((xs[0] + col_half, xs[1] - col_half), (xs[1] + col_half, xs[2] - col_half), (xs[2] + col_half, xs[3] - col_half)):
            lines.append(LinePrimitive(x0, yi - bt, x1, yi - bt, stroke_width=2.0, semantic_name="concrete_beam"))
            lines.append(LinePrimitive(x0, yi + bt, x1, yi + bt, stroke_width=2.0, semantic_name="concrete_beam"))
    for xi in xs:
        for y0, y1 in ((ys[0] + col_half, ys[1] - col_half), (ys[1] + col_half, ys[2] - col_half)):
            lines.append(LinePrimitive(xi - bt, y0, xi - bt, y1, stroke_width=2.0, semantic_name="concrete_beam"))
            lines.append(LinePrimitive(xi + bt, y0, xi + bt, y1, stroke_width=2.0, semantic_name="concrete_beam"))

    _add_dim_horiz(lines, texts, xs[0], xs[1], 975.0, ys[2] + col_half + 10, "4000")
    _add_dim_horiz(lines, texts, xs[1], xs[2], 975.0, ys[2] + col_half + 10, "4000")
    _add_dim_horiz(lines, texts, xs[2], xs[3], 975.0, ys[2] + col_half + 10, "3000")
    _add_dim_vert(lines, texts, ys[0], ys[1], 88.0, xs[0] - col_half - 10, "3200")
    _add_dim_vert(lines, texts, ys[1], ys[2], 88.0, xs[0] - col_half - 10, "2800")

    texts.extend(
        [
            TextPrimitive("KL1(2) 250x600", 480.0, 212.0, font_size=20.0, anchor="middle"),
            TextPrimitive("6Φ25", 480.0, 278.0, font_size=20.0, anchor="middle"),
            TextPrimitive("KZ1 500x500", 735.0, 610.0, font_size=18.0, anchor="start"),
            TextPrimitive("KL2(1) 250x550", 880.0, 532.0, font_size=20.0, anchor="middle"),
            TextPrimitive("6B25", 880.0, 598.0, font_size=20.0, anchor="middle"),
            TextPrimitive("二层结构梁配筋图  1:100", 800.0, 1048.0, font_size=26.0, anchor="middle"),
        ]
    )

    ref_doc = VectorDocument(width=w, height=h, lines=lines, arcs=arcs, circles=circles, texts=texts)
    png_arr = _render_synthetic_png(
        ref_doc,
        solid_cols,
        dark_mode=False,
        color_layers=False,
        noise_sigma=6.5,
        vignette=0.65,
        seed=202,
    )
    instr = (
        f"# 样题 {case_id} 说明\n\n"
        "图纸类型：结构施工图（柱梁配筋平面图，含轻度扫描阴影与噪点）\n"
        f"图像尺寸：{w} x {h}\n"
        "注：结构配筋 6Φ25 与 6B25 等价。\n"
    )
    return SyntheticCase(
        case_id=case_id,
        title="Structural Framing Plan (结构柱梁图, Noisy Scan)",
        discipline="structural",
        ref_doc=ref_doc,
        png_array=png_arr,
        instruction_md=instr,
    )


def generate_synthetic_suite(out_dir: str | Path) -> List[SyntheticCase]:
    """Create the 3-case synthetic benchmark suite in Tianchi 532537 directory format."""
    cases = [
        build_arch_floorplan("001", dark_mode=False, color_layers=False, noise_sigma=0.0, vignette=0.0),
        build_struct_framing("002"),
        build_arch_floorplan("003", dark_mode=True, color_layers=True, noise_sigma=1.5, vignette=0.15),
    ]
    base = Path(out_dir)
    for case in cases:
        case_dir = base / case.case_id
        (case_dir / "input").mkdir(parents=True, exist_ok=True)
        Image.fromarray(case.png_array).save(case_dir / "input" / "drawing.png")
        (case_dir / "reference.svg").write_text(to_svg(case.ref_doc, colorize=False), encoding="utf-8")
        (case_dir / "instruction.md").write_text(case.instruction_md, encoding="utf-8")
        # Save ground-truth OCR JSON separately to demonstrate pluggable external OCR mode.
        ocr_entries = [
            {
                "text": t.text,
                "x": round(t.x, 2),
                "y": round(t.y, 2),
                "font_size": round(t.font_size, 2),
                "angle_deg": round(t.angle_deg, 2),
                "anchor": t.anchor,
            }
            for t in case.ref_doc.texts
        ]
        (case_dir / "ocr_hint.json").write_text(
            json.dumps(ocr_entries, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return cases
