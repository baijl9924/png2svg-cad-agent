"""Conservative, high-precision engineering semantic classifier for Tianchi 532537."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Protocol, Sequence, Set, Tuple

import numpy as np

from .preprocess import PreprocessOutput
from .schema import ArcPrimitive, CirclePrimitive, LinePrimitive, VectorDocument


class SemanticRefiner(Protocol):
    """Optional hook for plugging in an intranet VLM/LLM refiner (e.g. Tianchi semifinal)."""

    def refine(self, doc: VectorDocument, image_gray: np.ndarray) -> VectorDocument:
        ...


def _is_horiz(ln: LinePrimitive, tol_deg: float = 5.0) -> bool:
    ang = ln.angle_deg
    return ang <= tol_deg or ang >= 180.0 - tol_deg


def _is_vert(ln: LinePrimitive, tol_deg: float = 5.0) -> bool:
    return abs(ln.angle_deg - 90.0) <= tol_deg


def _is_hv(ln: LinePrimitive, tol_deg: float = 5.0) -> bool:
    return _is_horiz(ln, tol_deg) or _is_vert(ln, tol_deg)


def _line_span_hv(ln: LinePrimitive) -> Tuple[float, float, float]:
    """Return (axis_coord, min_pos, max_pos) for H or V line."""
    if _is_horiz(ln):
        return (0.5 * (ln.y1 + ln.y2), min(ln.x1, ln.x2), max(ln.x1, ln.x2))
    return (0.5 * (ln.x1 + ln.x2), min(ln.y1, ln.y2), max(ln.y1, ln.y2))


def _angle_diff_360(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


def _overlap_1d(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _classify_sheet_frame(lines: Sequence[LinePrimitive], w: int, h: int) -> Set[int]:
    """Detect outer drawing frame / border lines (unlabeled auxiliary per Tianchi 532537)."""
    frame_idx: Set[int] = set()
    margin_x = w * 0.08
    margin_y = h * 0.08
    for i, ln in enumerate(lines):
        if _is_horiz(ln) and ln.length >= 0.78 * w:
            yc = 0.5 * (ln.y1 + ln.y2)
            if yc <= margin_y or yc >= h - margin_y:
                frame_idx.add(i)
        elif _is_vert(ln) and ln.length >= 0.78 * h:
            xc = 0.5 * (ln.x1 + ln.x2)
            if xc <= margin_x or xc >= w - margin_x:
                frame_idx.add(i)
    return frame_idx


def _find_grid_and_bubbles(
    lines: Sequence[LinePrimitive],
    circles: Sequence[CirclePrimitive],
    frame_idx: Set[int],
    w: int,
    h: int,
    scale: float,
) -> Tuple[Set[int], Set[int]]:
    """Identify dashed/centerline axis grids and terminal axis-bubble annotation circles."""
    grid_lines: Set[int] = set()
    bubble_circles: Set[int] = set()
    min_grid_len = 0.24 * min(w, h)
    r_min = max(9.0, 9.0 * min(scale, 1.8))
    r_max = max(42.0, 42.0 * min(scale, 2.2))

    candidate_bubbles = [ci for ci, c in enumerate(circles) if r_min <= c.r <= r_max]

    for li, ln in enumerate(lines):
        if li in frame_idx or not _is_hv(ln):
            continue
        if ln.length < min_grid_len:
            continue
        # Check whether either endpoint touches or nearly touches a candidate axis bubble.
        attached_bubbles: List[int] = []
        for ci in candidate_bubbles:
            c = circles[ci]
            d1 = math.hypot(ln.x1 - c.cx, ln.y1 - c.cy)
            d2 = math.hypot(ln.x2 - c.cx, ln.y2 - c.cy)
            if min(d1, d2) <= c.r + max(24.0, 26.0 * scale):
                # Also verify bubble center is aligned with grid line axis.
                if _is_horiz(ln) and abs(c.cy - 0.5 * (ln.y1 + ln.y2)) <= c.r * 0.65:
                    attached_bubbles.append(ci)
                elif _is_vert(ln) and abs(c.cx - 0.5 * (ln.x1 + ln.x2)) <= c.r * 0.65:
                    attached_bubbles.append(ci)

        if attached_bubbles:
            grid_lines.add(li)
            bubble_circles.update(attached_bubbles)
        elif ln.is_dashed and ln.dash_pattern and "," in ln.dash_pattern:
            # Dash-dot centerline or long dashed axis line spanning >= 32% of min side.
            parts = ln.dash_pattern.split(",")
            if len(parts) >= 4 or ln.length >= 0.36 * min(w, h):
                grid_lines.add(li)

    return grid_lines, bubble_circles


def _find_solid_columns(
    lines: Sequence[LinePrimitive],
    frame_idx: Set[int],
    grid_idx: Set[int],
    solid_fill_mask: np.ndarray,
    scale: float,
) -> Tuple[Set[int], List[Tuple[float, float, float, float]]]:
    """Detect closed rectangular concrete columns (filled or compactly framed on grid)."""
    h_idxs = [i for i, ln in enumerate(lines) if i not in frame_idx and i not in grid_idx and _is_horiz(ln) and not ln.is_dashed]
    v_idxs = [i for i, ln in enumerate(lines) if i not in frame_idx and i not in grid_idx and _is_vert(ln) and not ln.is_dashed]

    min_side = max(12.0, 12.0 * min(scale, 2.0))
    max_side = max(92.0, 92.0 * min(scale, 2.0))
    tol = max(5.5, 5.5 * min(scale, 1.5))

    col_lines: Set[int] = set()
    col_boxes: List[Tuple[float, float, float, float]] = []

    h_info = {i: _line_span_hv(lines[i]) for i in h_idxs}
    v_info = {i: _line_span_hv(lines[i]) for i in v_idxs}
    h_cands = [i for i in h_idxs if min_side <= (h_info[i][2] - h_info[i][1]) <= max_side]
    v_cands = [i for i in v_idxs if min_side <= (v_info[i][2] - v_info[i][1]) <= max_side]

    h_img, w_img = solid_fill_mask.shape
    for i1_pos, i_top in enumerate(h_cands):
        y1, x1a, x1b = h_info[i_top]
        w1 = x1b - x1a
        for i_bot in h_cands[i1_pos + 1 :]:
            y2, x2a, x2b = h_info[i_bot]
            height = abs(y2 - y1)
            if not (min_side <= height <= max_side):
                continue
            if abs(x1a - x2a) > tol or abs(x1b - x2b) > tol:
                continue
            width = 0.5 * (w1 + (x2b - x2a))
            if max(width, height) / max(1.0, min(width, height)) > 2.3:
                continue
            yt, yb = min(y1, y2), max(y1, y2)
            xl, xr = 0.5 * (x1a + x2a), 0.5 * (x1b + x2b)

            left_match = None
            right_match = None
            for vi in v_cands:
                vx, vya, vyb = v_info[vi]
                if abs(vya - yt) <= tol and abs(vyb - yb) <= tol:
                    if abs(vx - xl) <= tol:
                        left_match = vi
                    elif abs(vx - xr) <= tol:
                        right_match = vi
            if left_match is None or right_match is None:
                continue

            # Verify interior is solid-filled (high precision against random hollow rooms/boxes).
            iy0 = max(0, int(round(yt + 2)))
            iy1 = min(h_img, int(round(yb - 2)))
            ix0 = max(0, int(round(xl + 2)))
            ix1 = min(w_img, int(round(xr - 2)))
            if iy1 <= iy0 or ix1 <= ix0:
                continue
            fill_frac = float(solid_fill_mask[iy0:iy1, ix0:ix1].mean())
            if fill_frac >= 0.60:
                col_lines.update((i_top, i_bot, left_match, right_match))
                col_boxes.append((xl, yt, xr, yb))

    return col_lines, col_boxes


def _find_doors(
    arcs: Sequence[ArcPrimitive],
    lines: Sequence[LinePrimitive],
    used_lines: Set[int],
    scale: float,
) -> Tuple[Dict[int, str], Dict[int, str]]:
    """Detect single, double, and unequal-leaf doors from swing quarter-arcs paired with leaves."""
    min_r = max(26.0, 26.0 * min(scale, 1.8))
    max_r = max(170.0, 170.0 * min(scale, 2.2))

    # Map arc index -> (leaf_line_index, hinge_x, hinge_y, r)
    door_units: List[Tuple[int, int, float, float, float]] = []
    claimed_leaves: Set[int] = set()

    for ai, arc in enumerate(arcs):
        if not (65.0 <= abs(arc.span_deg) <= 115.0):
            continue
        if not (min_r <= arc.r <= max_r):
            continue
        best_leaf: Optional[int] = None
        best_err = 1e9
        for li, ln in enumerate(lines):
            if li in used_lines or li in claimed_leaves or ln.is_dashed:
                continue
            if not (0.65 * arc.r <= ln.length <= 1.35 * arc.r):
                continue
            d1 = math.hypot(ln.x1 - arc.cx, ln.y1 - arc.cy)
            d2 = math.hypot(ln.x2 - arc.cx, ln.y2 - arc.cy)
            d_hinge = min(d1, d2)
            if d_hinge > max(8.0, 0.22 * arc.r):
                continue
            # Check tip lies near either start or end endpoint of the swing arc.
            tx, ty = (ln.x2, ln.y2) if d1 <= d2 else (ln.x1, ln.y1)
            tip_ang = math.degrees(math.atan2(ty - arc.cy, tx - arc.cx)) % 360.0
            ang_err = min(_angle_diff_360(tip_ang, arc.start_deg), _angle_diff_360(tip_ang, arc.end_deg))
            # Or perpendicular leaf (when arc starts at 0 and leaf is at 90).
            if ang_err <= 24.0:
                score = d_hinge + ang_err * 0.5
                if score < best_err:
                    best_err = score
                    best_leaf = li
        if best_leaf is not None:
            claimed_leaves.add(best_leaf)
            door_units.append((ai, best_leaf, arc.cx, arc.cy, arc.r))

    arc_labels: Dict[int, str] = {}
    line_labels: Dict[int, str] = {}
    paired: Set[int] = set()

    for i in range(len(door_units)):
        if i in paired:
            continue
        ai1, li1, cx1, cy1, r1 = door_units[i]
        best_pair: Optional[int] = None
        best_dist = 1e9
        for j in range(i + 1, len(door_units)):
            if j in paired:
                continue
            ai2, li2, cx2, cy2, r2 = door_units[j]
            dist = math.hypot(cx1 - cx2, cy1 - cy2)
            r_sum = r1 + r2
            # Hinges aligned along horizontal or vertical wall opening, separated by ~r1+r2.
            aligned = min(abs(cx1 - cx2), abs(cy1 - cy2)) <= max(12.0, 0.22 * max(r1, r2))
            if aligned and 0.72 * r_sum <= dist <= 1.28 * r_sum:
                if dist < best_dist:
                    best_dist = dist
                    best_pair = j
        if best_pair is not None:
            ai2, li2, _, _, r2 = door_units[best_pair]
            ratio = min(r1, r2) / max(1e-6, max(r1, r2))
            cls_name = "double_leaf_door" if ratio >= 0.80 else "unequal_leaf_double_door"
            arc_labels[ai1] = cls_name
            arc_labels[ai2] = cls_name
            line_labels[li1] = cls_name
            line_labels[li2] = cls_name
            paired.add(i)
            paired.add(best_pair)
        else:
            arc_labels[ai1] = "single_leaf_door"
            line_labels[li1] = "single_leaf_door"

    return arc_labels, line_labels


def _find_stairs(
    lines: Sequence[LinePrimitive],
    used_lines: Set[int],
    scale: float,
) -> Set[int]:
    """Detect flights of stairs from >= 4 evenly spaced parallel tread lines."""
    stair_lines: Set[int] = set()
    for is_h in (True, False):
        cands = []
        for i, ln in enumerate(lines):
            if i in used_lines or ln.is_dashed:
                continue
            if (is_h and _is_horiz(ln)) or (not is_h and _is_vert(ln)):
                if 28.0 * min(scale, 1.8) <= ln.length <= 220.0 * min(scale, 2.0):
                    axis, p0, p1 = _line_span_hv(ln)
                    cands.append((axis, p0, p1, ln.length, i))
        cands.sort(key=lambda t: t[0])

        visited: Set[int] = set()
        for start in range(len(cands)):
            _, p0, p1, length, idx = cands[start]
            if idx in visited:
                continue
            group = [cands[start]]
            for nxt in range(start + 1, len(cands)):
                ax_n, np0, np1, nlen, nidx = cands[nxt]
                if nidx in visited:
                    continue
                if abs(ax_n - group[-1][0]) > 46.0 * min(scale, 1.8):
                    break
                if abs(ax_n - group[-1][0]) < 6.0 * min(scale, 1.5):
                    continue
                if abs(np0 - p0) <= 10.0 * scale and abs(np1 - p1) <= 10.0 * scale and 0.78 <= nlen / length <= 1.25:
                    group.append(cands[nxt])
            if len(group) >= 4:
                gaps = [group[k + 1][0] - group[k][0] for k in range(len(group) - 1)]
                mean_gap = float(np.mean(gaps))
                cv = float(np.std(gaps) / max(1e-3, mean_gap))
                if 8.0 * min(scale, 1.5) <= mean_gap <= 44.0 * min(scale, 1.8) and cv <= 0.25:
                    for item in group:
                        stair_lines.add(item[4])
                        visited.add(item[4])
                    # Also include perpendicular bounding stringer rails touching the tread ends.
                    ax_min, ax_max = group[0][0], group[-1][0]
                    for li, ln in enumerate(lines):
                        if li in used_lines or ln.is_dashed:
                            continue
                        if (is_h and _is_vert(ln)) or (not is_h and _is_horiz(ln)):
                            l_ax, lp0, lp1 = _line_span_hv(ln)
                            if (abs(l_ax - p0) <= 8.0 * scale or abs(l_ax - p1) <= 8.0 * scale) and (
                                _overlap_1d(lp0, lp1, ax_min - 8.0, ax_max + 8.0) >= 0.75 * (ax_max - ax_min)
                            ):
                                stair_lines.add(li)
    return stair_lines


def _find_windows_glass(
    lines: List[LinePrimitive],
    used_lines: Set[int],
    scale: float,
) -> Set[int]:
    """Detect windows/glazing from tight bundles of 3-5 parallel lines OR 2 inner glazing lines inside a wall band.

    When outer wall lines ran straight across a window opening, splits the enclosing outer wall
    lines cleanly at the glazing jambs into [wall, glass, wall] segments.
    """
    glass_lines: Set[int] = set()
    to_split_add: List[LinePrimitive] = []
    split_new_glass: List[int] = []

    for is_h in (True, False):
        cands = []
        for i, ln in enumerate(lines):
            if i in used_lines or ln.is_dashed:
                continue
            if (is_h and _is_horiz(ln)) or (not is_h and _is_vert(ln)):
                if 28.0 * min(scale, 1.8) <= ln.length <= 320.0 * min(scale, 2.2):
                    axis, p0, p1 = _line_span_hv(ln)
                    cands.append((axis, p0, p1, ln.length, i))
        cands.sort(key=lambda t: t[0])

        used_local: Set[int] = set()
        for k in range(len(cands)):
            ax0, p0, p1, length, idx = cands[k]
            if idx in used_local:
                continue
            bundle = [cands[k]]
            for m in range(k + 1, len(cands)):
                ax_m, mp0, mp1, mlen, midx = cands[m]
                if midx in used_local:
                    continue
                if ax_m - bundle[-1][0] > 11.5 * min(scale, 1.8):
                    break
                if ax_m - bundle[-1][0] < 2.2:
                    continue
                ov = _overlap_1d(p0, p1, mp0, mp1)
                if ov >= 0.78 * min(length, mlen) and 0.80 <= mlen / length <= 1.25:
                    bundle.append(cands[m])
            if 3 <= len(bundle) <= 5:
                band_w = bundle[-1][0] - bundle[0][0]
                if 5.5 * min(scale, 1.5) <= band_w <= 34.0 * min(scale, 2.0):
                    for item in bundle:
                        glass_lines.add(item[4])
                        used_local.add(item[4])
            elif len(bundle) == 2:
                i_a, i_b = bundle[0][4], bundle[1][4]
                ax_a, ax_b = bundle[0][0], bundle[1][0]
                w_sep_in = ax_b - ax_a
                mid_ax = 0.5 * (ax_a + ax_b)
                wp0 = max(bundle[0][1], bundle[1][1])
                wp1 = min(bundle[0][2], bundle[1][2])
                matched_bracket = False
                # Check first if bracketed symmetrically by two outer wall lines (merged across the window jambs).
                if 2.5 <= w_sep_in <= 12.0 * min(scale, 1.8):
                    top_host = None
                    bot_host = None
                    for hi, hln in enumerate(lines):
                        if hi in used_lines or hi in (i_a, i_b) or hln.is_dashed:
                            continue
                        if (is_h and not _is_horiz(hln)) or (not is_h and not _is_vert(hln)):
                            continue
                        hax, hp0, hp1 = _line_span_hv(hln)
                        if hp0 <= wp0 + 6.0 and hp1 >= wp1 - 6.0:
                            if 3.0 <= mid_ax - hax <= 18.0 * min(scale, 1.8):
                                if top_host is None or (mid_ax - hax) < (mid_ax - _line_span_hv(lines[top_host])[0]):
                                    top_host = hi
                            elif 3.0 <= hax - mid_ax <= 18.0 * min(scale, 1.8):
                                if bot_host is None or (hax - mid_ax) < (_line_span_hv(lines[bot_host])[0] - mid_ax):
                                    bot_host = hi
                    if top_host is not None and bot_host is not None:
                        t_ax = _line_span_hv(lines[top_host])[0]
                        b_ax = _line_span_hv(lines[bot_host])[0]
                        if abs(0.5 * (t_ax + b_ax) - mid_ax) <= 3.5 * min(scale, 1.5) and (b_ax - t_ax) <= 34.0 * min(scale, 1.8):
                            matched_bracket = True
                            glass_lines.update((i_a, i_b))
                            used_local.update((i_a, i_b))
                            for host_i in (top_host, bot_host):
                                hln = lines[host_i]
                                hax, hp0, hp1 = _line_span_hv(hln)
                                if is_h:
                                    g_seg = LinePrimitive(wp0, hax, wp1, hax, stroke_width=hln.stroke_width, semantic_name="glass", color_hint=hln.color_hint)
                                else:
                                    g_seg = LinePrimitive(hax, wp0, hax, wp1, stroke_width=hln.stroke_width, semantic_name="glass", color_hint=hln.color_hint)
                                to_split_add.append(g_seg)
                                split_new_glass.append(len(lines) + len(to_split_add) - 1)
                                pieces: List[Tuple[float, float]] = []
                                if wp0 - hp0 > 6.0:
                                    pieces.append((hp0, wp0))
                                if hp1 - wp1 > 6.0:
                                    pieces.append((wp1, hp1))
                                if pieces:
                                    a0, a1 = pieces[0]
                                    if is_h:
                                        hln.x1, hln.y1, hln.x2, hln.y2 = a0, hax, a1, hax
                                    else:
                                        hln.x1, hln.y1, hln.x2, hln.y2 = hax, a0, hax, a1
                                    for b0, b1 in pieces[1:]:
                                        if is_h:
                                            to_split_add.append(LinePrimitive(b0, hax, b1, hax, stroke_width=hln.stroke_width, color_hint=hln.color_hint))
                                        else:
                                            to_split_add.append(LinePrimitive(hax, b0, hax, b1, stroke_width=hln.stroke_width, color_hint=hln.color_hint))
                if not matched_bracket and lines[i_a].color_hint in ("cyan", "blue") and lines[i_b].color_hint in ("cyan", "blue"):
                    glass_lines.update((i_a, i_b))
                    used_local.update((i_a, i_b))
    if to_split_add:
        lines.extend(to_split_add)
    glass_lines.update(split_new_glass)
    return glass_lines


def _find_dimensions(
    lines: Sequence[LinePrimitive],
    used_lines: Set[int],
    scale: float,
) -> Set[int]:
    """Identify dimension tick marks (45-deg short slashes) and associated thin dimension lines."""
    dim_lines: Set[int] = set()
    ticks: List[int] = []
    for i, ln in enumerate(lines):
        if i in used_lines or ln.is_dashed:
            continue
        ang = ln.angle_deg
        if 35.0 <= ang <= 55.0 or 125.0 <= ang <= 145.0:
            if 5.0 * min(scale, 1.5) <= ln.length <= 24.0 * min(scale, 1.8):
                ticks.append(i)

    if len(ticks) < 2:
        return dim_lines

    for i, ln in enumerate(lines):
        if i in used_lines or ln.is_dashed or not _is_hv(ln):
            continue
        if ln.length < 40.0 * min(scale, 1.5):
            continue
        axis, p0, p1 = _line_span_hv(ln)
        near_ticks: List[int] = []
        for ti in ticks:
            mx, my = lines[ti].midpoint
            if _is_horiz(ln):
                if abs(my - axis) <= 8.0 * scale and p0 - 10.0 <= mx <= p1 + 10.0:
                    near_ticks.append(ti)
            else:
                if abs(mx - axis) <= 8.0 * scale and p0 - 10.0 <= my <= p1 + 10.0:
                    near_ticks.append(ti)
        if len(near_ticks) >= 2:
            dim_lines.add(i)
            dim_lines.update(near_ticks)
    return dim_lines


def _find_walls(
    lines: Sequence[LinePrimitive],
    used_lines: Set[int],
    prep: PreprocessOutput,
    scale: float,
) -> Set[int]:
    """Detect architectural walls from parallel paired lines within typical wall thickness."""
    wall_lines: Set[int] = set()
    min_thick = max(6.0, 6.0 * min(scale, 1.8))
    max_thick = max(36.0, 36.0 * min(scale, 2.0))
    min_len = max(32.0, 32.0 * min(scale, 1.8))

    for is_h in (True, False):
        cands = []
        for i, ln in enumerate(lines):
            if i in used_lines or ln.is_dashed:
                continue
            if (is_h and _is_horiz(ln)) or (not is_h and _is_vert(ln)):
                if ln.length >= min_len:
                    axis, p0, p1 = _line_span_hv(ln)
                    cands.append((axis, p0, p1, ln.length, i))
        cands.sort(key=lambda t: t[0])

        for k in range(len(cands)):
            ax1, p10, p11, len1, i1 = cands[k]
            for m in range(k + 1, len(cands)):
                ax2, p20, p21, len2, i2 = cands[m]
                sep = ax2 - ax1
                if sep > max_thick:
                    break
                if sep < min_thick:
                    continue
                ov = _overlap_1d(p10, p11, p20, p21)
                if ov >= 0.45 * min(len1, len2) and ov >= min_len:
                    # Prefer genuine thick walls (either thick stroke, red hint, or solid band).
                    sw_ok = max(lines[i1].stroke_width, lines[i2].stroke_width) >= 1.8
                    color_ok = lines[i1].color_hint == "red" or lines[i2].color_hint == "red"
                    solid_ok = False
                    h_img, w_img = prep.solid_fill_mask.shape
                    if ov >= min_len:
                        mid_pos = 0.5 * (max(p10, p20) + min(p11, p21))
                        mid_ax = 0.5 * (ax1 + ax2)
                        mx, my = (int(round(mid_pos)), int(round(mid_ax))) if is_h else (int(round(mid_ax)), int(round(mid_pos)))
                        if 0 <= my < h_img and 0 <= mx < w_img:
                            if prep.solid_fill_mask[my, mx]:
                                solid_ok = True
                    # Also accept clean hollow double-line walls with substantial length.
                    if sw_ok or color_ok or solid_ok or ov >= max(80.0, 95.0 * min(scale, 1.5)):
                        wall_lines.add(i1)
                        wall_lines.add(i2)

    # Include short wall end-caps connecting paired wall lines perpendicularly.
    wall_cap_candidates = [i for i in range(len(lines)) if i not in used_lines and i not in wall_lines and not lines[i].is_dashed]
    for ci in wall_cap_candidates:
        cap = lines[ci]
        if not (min_thick * 0.7 <= cap.length <= max_thick * 1.15) or not _is_hv(cap):
            continue
        touches = 0
        for wi in wall_lines:
            wl = lines[wi]
            if _is_horiz(cap) == _is_horiz(wl):
                continue
            d1 = min(
                math.hypot(cap.x1 - wl.x1, cap.y1 - wl.y1),
                math.hypot(cap.x1 - wl.x2, cap.y1 - wl.y2),
            )
            d2 = min(
                math.hypot(cap.x2 - wl.x1, cap.y2 - wl.y1),
                math.hypot(cap.x2 - wl.x2, cap.y2 - wl.y2),
            )
            if min(d1, d2) <= max(6.0, 6.0 * scale):
                touches += 1
        if touches >= 2:
            wall_lines.add(ci)

    return wall_lines


def _find_concrete_beams(
    lines: Sequence[LinePrimitive],
    used_lines: Set[int],
    col_boxes: Sequence[Tuple[float, float, float, float]],
    scale: float,
) -> Set[int]:
    """Detect concrete beams conservatively as dashed framing lines or column-to-column parallel runs."""
    beam_lines: Set[int] = set()
    if len(col_boxes) < 2:
        return beam_lines

    def _near_col(px: float, py: float, pad: float = 16.0) -> Optional[int]:
        for idx, (x0, y0, x1, y1) in enumerate(col_boxes):
            if x0 - pad <= px <= x1 + pad and y0 - pad <= py <= y1 + pad:
                return idx
        return None

    for i, ln in enumerate(lines):
        if i in used_lines or not _is_hv(ln):
            continue
        if ln.length < 75.0 * min(scale, 1.5):
            continue
        c1 = _near_col(ln.x1, ln.y1, pad=18.0 * scale)
        c2 = _near_col(ln.x2, ln.y2, pad=18.0 * scale)
        if c1 is not None and c2 is not None and c1 != c2:
            beam_lines.add(i)
    return beam_lines


def classify_semantics(
    lines: List[LinePrimitive],
    arcs: List[ArcPrimitive],
    circles: List[CirclePrimitive],
    prep: PreprocessOutput,
) -> Dict[str, int]:
    """Assign high-precision data-semantic-name tags in place; leave uncertain auxiliary untagged."""
    scale = float(prep.thresholds.get("scale", 1.0))
    frame_idx = _classify_sheet_frame(lines, prep.width, prep.height)
    used_lines: Set[int] = set(frame_idx)

    # 1. Axis grids and bubble annotation circles.
    grid_idx, bubble_idx = _find_grid_and_bubbles(lines, circles, frame_idx, prep.width, prep.height, scale)
    for li in grid_idx:
        lines[li].semantic_name = "grid"
    for ci in bubble_idx:
        circles[ci].semantic_name = "annotation"
    used_lines.update(grid_idx)

    # 2. Solid-filled concrete columns.
    col_idx, col_boxes = _find_solid_columns(lines, frame_idx, grid_idx, prep.solid_fill_mask, scale)
    for li in col_idx:
        lines[li].semantic_name = "concrete_column"
    used_lines.update(col_idx)

    # 3. Doors (swing quarter-arcs + leaf lines).
    door_arc_labels, door_line_labels = _find_doors(arcs, lines, used_lines, scale)
    for ai, lbl in door_arc_labels.items():
        arcs[ai].semantic_name = lbl
    for li, lbl in door_line_labels.items():
        lines[li].semantic_name = lbl
    used_lines.update(door_line_labels.keys())

    # 4. Stairs (uniform parallel tread flights + bounding stringers).
    stair_idx = _find_stairs(lines, used_lines, scale)
    for li in stair_idx:
        lines[li].semantic_name = "stairs"
    used_lines.update(stair_idx)

    # 5. Windows / glazing.
    glass_idx = _find_windows_glass(lines, used_lines, scale)
    for li in glass_idx:
        lines[li].semantic_name = "glass"
    used_lines.update(glass_idx)

    # 6. Dimension lines and ticks -> annotation.
    dim_idx = _find_dimensions(lines, used_lines, scale)
    for li in dim_idx:
        lines[li].semantic_name = "annotation"
    used_lines.update(dim_idx)

    # 7. Concrete beams (structural framing drawings without doors/windows/stairs,
    # or explicitly dashed/orange beam spans between distinct columns).
    has_arch_openings = bool(door_arc_labels or stair_idx or glass_idx)
    if not has_arch_openings:
        beam_idx = _find_concrete_beams(lines, used_lines, col_boxes, scale)
        for li in beam_idx:
            lines[li].semantic_name = "concrete_beam"
        used_lines.update(beam_idx)
    else:
        dashed_beam_idx = {
            li
            for li in _find_concrete_beams(lines, used_lines, col_boxes, scale)
            if lines[li].is_dashed or lines[li].color_hint in ("orange", "yellow")
        }
        for li in dashed_beam_idx:
            lines[li].semantic_name = "concrete_beam"
        used_lines.update(dashed_beam_idx)

    # 8. Double-line / solid-band walls (and short end caps).
    wall_idx = _find_walls(lines, used_lines, prep, scale)
    for li in wall_idx:
        lines[li].semantic_name = "wall"
    used_lines.update(wall_idx)

    counts: Dict[str, int] = {}
    for item in (*lines, *arcs, *circles):
        k = item.semantic_name or "auxiliary"
        counts[k] = counts.get(k, 0) + 1
    return counts
