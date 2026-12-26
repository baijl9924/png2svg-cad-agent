"""Skeletonization, curve tracing, circle/arc fitting, snapping, collinear & dash-dot merging."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .preprocess import PreprocessOutput, dominant_color_name
from .schema import ArcPrimitive, CirclePrimitive, LinePrimitive, arc_from_center

_NBR_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
)


@dataclass
class TracedChain:
    points: np.ndarray  # shape (N, 2) float64 [x, y]
    closed: bool
    from_solid: bool = False


def zhang_suen_thin(mask: np.ndarray, max_iter: int = 80) -> np.ndarray:
    """Vectorized pure-numpy Zhang-Suen topology-preserving thinning."""
    img = mask.astype(np.uint8).copy()
    if not np.any(img):
        return img.astype(bool)

    ys_nz, xs_nz = np.nonzero(img)
    y0 = max(0, int(ys_nz.min()) - 1)
    y1 = min(img.shape[0], int(ys_nz.max()) + 2)
    x0 = max(0, int(xs_nz.min()) - 1)
    x1 = min(img.shape[1], int(xs_nz.max()) + 2)

    sub = np.pad(img[y0:y1, x0:x1], 1, mode="constant", constant_values=0)
    h, w = sub.shape
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p = sub[1 : h - 1, 1 : w - 1]
            p2 = sub[0 : h - 2, 1 : w - 1]
            p3 = sub[0 : h - 2, 2:w]
            p4 = sub[1 : h - 1, 2:w]
            p5 = sub[2:h, 2:w]
            p6 = sub[2:h, 1 : w - 1]
            p7 = sub[2:h, 0 : w - 2]
            p8 = sub[1 : h - 1, 0 : w - 2]
            p9 = sub[0 : h - 2, 0 : w - 2]

            b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            a = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (
                    (p == 1)
                    & (b >= 2)
                    & (b <= 6)
                    & (a == 1)
                    & ((p2 * p4 * p6) == 0)
                    & ((p4 * p6 * p8) == 0)
                )
            else:
                cond = (
                    (p == 1)
                    & (b >= 2)
                    & (b <= 6)
                    & (a == 1)
                    & ((p2 * p4 * p8) == 0)
                    & ((p2 * p6 * p8) == 0)
                )
            if np.any(cond):
                sub[1 : h - 1, 1 : w - 1][cond] = 0
                changed = True
        if not changed:
            break

    out = np.zeros(mask.shape, dtype=bool)
    out[y0:y1, x0:x1] = sub[1 : h - 1, 1 : w - 1] > 0
    return cleanup_skeleton_l_corners(out)


def cleanup_skeleton_l_corners(skel: np.ndarray) -> np.ndarray:
    """Remove redundant 90-degree staircase pixels from an 8-connected skeleton.

    Without this pass, diagonal arcs produce false deg>=3 pixels that shred smooth
    circles and door swing arcs into short fragments during graph tracing.
    """
    out = skel.copy()
    h, w = out.shape
    if h < 3 or w < 3:
        return out
    for pattern in (0, 1, 2, 3):
        pad = np.pad(out, 1, mode="constant", constant_values=False)
        p = pad[1 : h + 1, 1 : w + 1]
        p2 = pad[0:h, 1 : w + 1]      # N
        p3 = pad[0:h, 2 : w + 2]      # NE
        p4 = pad[1 : h + 1, 2 : w + 2]  # E
        p5 = pad[2 : h + 2, 2 : w + 2]  # SE
        p6 = pad[2 : h + 2, 1 : w + 1]  # S
        p7 = pad[2 : h + 2, 0:w]      # SW
        p8 = pad[1 : h + 1, 0:w]      # W
        p9 = pad[0:h, 0:w]            # NW
        if pattern == 0:
            rem = p & p2 & p4 & ~p6 & ~p7 & ~p8
        elif pattern == 1:
            rem = p & p4 & p6 & ~p8 & ~p9 & ~p2
        elif pattern == 2:
            rem = p & p6 & p8 & ~p2 & ~p3 & ~p4
        else:
            rem = p & p8 & p2 & ~p4 & ~p5 & ~p6
        if np.any(rem):
            # Apply in checkerboard order so adjacent pixels are never dropped simultaneously.
            ys, xs = np.nonzero(rem)
            for y, x in zip(ys.tolist(), xs.tolist()):
                # Re-verify local pattern on live array to guarantee 8-connectivity.
                n_ = out[y - 1, x] if y > 0 else False
                e_ = out[y, x + 1] if x + 1 < w else False
                s_ = out[y + 1, x] if y + 1 < h else False
                w_ = out[y, x - 1] if x > 0 else False
                ne = out[y - 1, x + 1] if y > 0 and x + 1 < w else False
                se = out[y + 1, x + 1] if y + 1 < h and x + 1 < w else False
                sw = out[y + 1, x - 1] if y + 1 < h and x > 0 else False
                nw = out[y - 1, x - 1] if y > 0 and x > 0 else False
                if pattern == 0 and n_ and e_ and not (s_ or sw or w_):
                    out[y, x] = False
                elif pattern == 1 and e_ and s_ and not (w_ or nw or n_):
                    out[y, x] = False
                elif pattern == 2 and s_ and w_ and not (n_ or ne or e_):
                    out[y, x] = False
                elif pattern == 3 and w_ and n_ and not (e_ or se or s_):
                    out[y, x] = False
    return out


def _neighbor_count(skel: np.ndarray) -> np.ndarray:
    u = skel.astype(np.uint8)
    pad = np.pad(u, 1, mode="constant", constant_values=0)
    h, w = u.shape
    return (
        pad[0:h, 0:w]
        + pad[0:h, 1 : w + 1]
        + pad[0:h, 2 : w + 2]
        + pad[1 : h + 1, 0:w]
        + pad[1 : h + 1, 2 : w + 2]
        + pad[2 : h + 2, 0:w]
        + pad[2 : h + 2, 1 : w + 1]
        + pad[2 : h + 2, 2 : w + 2]
    )


def prune_skeleton_spurs(skel: np.ndarray, max_spur: int = 5) -> np.ndarray:
    """Remove tiny dead-end whisker spurs attached to skeleton junctions."""
    out = skel.copy()
    for _ in range(max_spur):
        deg = _neighbor_count(out)
        ys, xs = np.nonzero(out & (deg == 1))
        if ys.size == 0:
            break
        h, w = out.shape
        removed = False
        for y, x in zip(ys.tolist(), xs.tolist()):
            # Only prune endpoint if it connects directly to a junction or within short chain.
            cur_y, cur_x = y, x
            path = [(cur_y, cur_x)]
            prev = None
            hit_junction = False
            for _step in range(max_spur):
                nbrs = []
                for dx, dy in _NBR_OFFSETS:
                    ny, nx = cur_y + dy, cur_x + dx
                    if 0 <= ny < h and 0 <= nx < w and out[ny, nx]:
                        if prev is None or (ny, nx) != prev:
                            nbrs.append((ny, nx))
                if not nbrs:
                    break
                if len(nbrs) >= 2:
                    hit_junction = True
                    break
                ny, nx = nbrs[0]
                if deg[ny, nx] >= 3:
                    hit_junction = True
                    break
                prev = (cur_y, cur_x)
                cur_y, cur_x = ny, nx
                path.append((cur_y, cur_x))
            if hit_junction and len(path) <= max_spur:
                for py, px in path:
                    out[py, px] = False
                removed = True
        if not removed:
            break
    return out


def _edge_key(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    return (a, b) if a <= b else (b, a)


def trace_skeleton_chains(
    skel: np.ndarray,
    *,
    from_solid: bool = False,
    min_pixels: int = 3,
) -> List[TracedChain]:
    """Trace 8-connected skeleton pixels into open chains between nodes and closed loops."""
    if not np.any(skel):
        return []
    h, w = skel.shape
    deg = _neighbor_count(skel)

    # Precompute adjacency list only for active skeleton pixels.
    ys, xs = np.nonzero(skel)
    active = set(zip(xs.tolist(), ys.tolist()))
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for x, y in active:
        nbrs = []
        # Prefer cardinal neighbors first to reduce staircase zigzags.
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and (nx, ny) in active:
                nbrs.append((nx, ny))
        adj[(x, y)] = nbrs

    # Nodes are endpoints (deg == 1) and junctions (deg >= 3).
    # In solid-boundary mode, loops are cleanly closed with deg == 2 almost everywhere.
    node_set = {(x, y) for (x, y) in active if deg[y, x] != 2}
    visited_edges: set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    chains: List[TracedChain] = []

    def _walk(start: Tuple[int, int], nxt: Tuple[int, int]) -> TracedChain:
        pts: List[Tuple[int, int]] = [start, nxt]
        visited_edges.add(_edge_key(start, nxt))
        prev, cur = start, nxt
        closed = False
        while True:
            if cur in node_set:
                break
            c_nbrs = [p for p in adj[cur] if p != prev]
            if not c_nbrs:
                break
            # Pick unvisited neighbor closest to straight continuation.
            candidates = [p for p in c_nbrs if _edge_key(cur, p) not in visited_edges]
            if not candidates:
                if cur == start:
                    closed = True
                break
            vx, vy = cur[0] - prev[0], cur[1] - prev[1]
            best = max(
                candidates,
                key=lambda p: (p[0] - cur[0]) * vx + (p[1] - cur[1]) * vy,
            )
            visited_edges.add(_edge_key(cur, best))
            pts.append(best)
            prev, cur = cur, best
            if cur == start:
                closed = True
                break
        if len(pts) >= 3 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1.5:
            closed = True
        return TracedChain(points=np.asarray(pts, dtype=np.float64), closed=closed, from_solid=from_solid)

    # First trace every chain leaving a node (endpoint or junction).
    for node in sorted(node_set):
        for nb in adj[node]:
            ek = _edge_key(node, nb)
            if ek in visited_edges:
                continue
            ch = _walk(node, nb)
            if len(ch.points) >= min_pixels:
                chains.append(ch)

    # Then trace pure closed loops (circles, standalone rectangular frames, solid column boxes).
    for pt in sorted(active):
        for nb in adj[pt]:
            ek = _edge_key(pt, nb)
            if ek in visited_edges:
                continue
            ch = _walk(pt, nb)
            if len(ch.points) >= min_pixels:
                chains.append(ch)

    return chains


def rdp_simplify(points: np.ndarray, epsilon: float = 1.6) -> np.ndarray:
    """Iterative Ramer-Douglas-Peucker polyline simplification."""
    n = points.shape[0]
    if n <= 2:
        return points.copy()
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[n - 1] = True
    stack: List[Tuple[int, int]] = [(0, n - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        p0 = points[i0]
        p1 = points[i1]
        seg = p1 - p0
        seg_len = float(np.hypot(seg[0], seg[1]))
        inner = points[i0 + 1 : i1]
        if seg_len < 1e-9:
            dists = np.hypot(inner[:, 0] - p0[0], inner[:, 1] - p0[1])
        else:
            dists = np.abs(seg[0] * (p0[1] - inner[:, 1]) - seg[1] * (p0[0] - inner[:, 0])) / seg_len
        idx_rel = int(np.argmax(dists))
        dmax = float(dists[idx_rel])
        if dmax > epsilon:
            split = i0 + 1 + idx_rel
            keep[split] = True
            stack.append((i0, split))
            stack.append((split, i1))
    return points[keep]


def fit_circle_kasa(points: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    """Algebraic Kåsa circle fit returning (cx, cy, r, radial_rmse)."""
    if points.shape[0] < 5:
        return None
    x = points[:, 0]
    y = points[:, 1]
    xm = float(x.mean())
    ym = float(y.mean())
    u = x - xm
    v = y - ym
    a_mat = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
    b_vec = u * u + v * v
    try:
        sol, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    except np.linalg.LinAlgError:
        return None
    uc, vc, c0 = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = uc * uc + vc * vc + c0
    if not math.isfinite(r2) or r2 <= 4.0:
        return None
    r = math.sqrt(r2)
    cx = uc + xm
    cy = vc + ym
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(r)):
        return None
    dists = np.hypot(x - cx, y - cy)
    rmse = float(np.sqrt(np.mean((dists - r) ** 2)))
    return (cx, cy, r, rmse)


def _angular_span_and_direction(
    points: np.ndarray,
    cx: float,
    cy: float,
) -> Tuple[float, float, float, int]:
    """Return (start_deg, end_deg, total_span_deg, sweep) for ordered arc points."""
    angles = np.degrees(np.arctan2(points[:, 1] - cy, points[:, 0] - cx))
    unwrapped = np.unwrap(np.radians(angles))
    diffs = np.diff(unwrapped)
    total_rad = float(np.sum(diffs))
    sweep = 1 if total_rad >= 0.0 else 0
    span_deg = float(abs(np.degrees(total_rad)))
    start_deg = float(angles[0]) % 360.0
    end_deg = float(angles[-1]) % 360.0
    return start_deg, end_deg, span_deg, sweep


def _max_line_deviation(points: np.ndarray) -> float:
    if points.shape[0] <= 2:
        return 0.0
    p0 = points[0]
    p1 = points[-1]
    seg = p1 - p0
    seg_len = float(np.hypot(seg[0], seg[1]))
    if seg_len < 1e-6:
        return float(np.max(np.hypot(points[:, 0] - p0[0], points[:, 1] - p0[1])))
    return float(
        np.max(np.abs(seg[0] * (p0[1] - points[:, 1]) - seg[1] * (p0[0] - points[:, 0])) / seg_len)
    )


def _is_monotonic_angle(points: np.ndarray, cx: float, cy: float) -> bool:
    angles = np.unwrap(np.arctan2(points[:, 1] - cy, points[:, 0] - cx))
    diffs = np.diff(angles)
    if diffs.size == 0:
        return False
    pos = np.sum(diffs > 1e-4)
    neg = np.sum(diffs < -1e-4)
    dominant = max(pos, neg)
    return dominant >= 0.85 * (pos + neg)


def _estimate_stroke_width(
    stroke_width_map: np.ndarray,
    points: np.ndarray,
    from_solid: bool = False,
) -> float:
    if from_solid:
        return 2.4
    h, w = stroke_width_map.shape
    xi = np.clip(np.round(points[:, 0]).astype(np.int32), 0, w - 1)
    yi = np.clip(np.round(points[:, 1]).astype(np.int32), 0, h - 1)
    vals = stroke_width_map[yi, xi]
    if vals.size == 0:
        return 1.5
    return float(np.clip(np.median(vals), 1.0, 6.0))


def _split_at_sharp_corners(points: np.ndarray, angle_deg_thresh: float = 48.0, step: int = 6) -> List[np.ndarray]:
    """Split a traced pixel chain at sharp curvature peaks (preserving smooth circles)."""
    n = points.shape[0]
    if n < 2 * step + 4:
        return [points]
    turns = np.zeros(n, dtype=np.float64)
    for i in range(step, n - step):
        v1 = points[i] - points[i - step]
        v2 = points[i + step] - points[i]
        l1 = float(np.hypot(v1[0], v1[1]))
        l2 = float(np.hypot(v2[0], v2[1]))
        if l1 < 2.0 or l2 < 2.0:
            continue
        cos_ang = float(np.clip((v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2), -1.0, 1.0))
        turns[i] = math.degrees(math.acos(cos_ang))

    splits = [0]
    last_split = 0
    for i in range(step, n - step):
        if turns[i] < angle_deg_thresh or i - last_split < max(7, step):
            continue
        # Peak pick and prominence test: smooth circles have uniform curvature, corners spike sharply.
        lo = max(step, i - step // 2)
        hi = min(n - step, i + step // 2 + 1)
        win_lo = max(step, i - 14)
        win_hi = min(n - step, i + 15)
        local_med = float(np.median(turns[win_lo:win_hi])) if win_hi > win_lo else 0.0
        if turns[i] >= float(np.max(turns[lo:hi])) and turns[i] >= max(angle_deg_thresh, local_med * 1.45):
            splits.append(i)
            last_split = i
    splits.append(n - 1)
    if len(splits) <= 2:
        return [points]
    segs: List[np.ndarray] = []
    for k in range(len(splits) - 1):
        a, b = splits[k], splits[k + 1]
        if b - a >= 2:
            segs.append(points[a : b + 1])
    return segs if segs else [points]


def _try_fit_arc_or_circle(
    pts: np.ndarray,
    closed: bool,
    min_r: float,
    max_r: float,
    sw: float,
    color: Optional[str],
) -> Optional[CirclePrimitive | ArcPrimitive]:
    if pts.shape[0] < 8:
        return None
    fit = fit_circle_kasa(pts)
    if fit is None:
        return None
    cx, cy, r, rmse = fit
    if not (min_r <= r <= max_r):
        return None
    tol = max(1.6, min(3.2, 0.065 * r))
    if rmse > tol:
        return None

    # Closed shapes: check circularity carefully so squares aren't misfit as circles!
    if closed:
        dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        max_err = float(np.max(np.abs(dists - r)))
        if max_err > max(2.6, 0.11 * r):
            return None
        angles = np.degrees(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)) % 360.0
        # Require uniform coverage around full circle (at least 10 of 12 30-degree sectors).
        sectors = np.unique((angles / 30.0).astype(np.int32) % 12)
        if sectors.size >= 10:
            return CirclePrimitive(cx=cx, cy=cy, r=r, stroke_width=sw, color_hint=color)
        return None

    # Open arc: must curve meaningfully away from its chord and turn monotonically.
    if _max_line_deviation(pts) < max(3.0, 0.06 * r):
        return None
    if not _is_monotonic_angle(pts, cx, cy):
        return None
    start_deg, end_deg, span_deg, sweep = _angular_span_and_direction(pts, cx, cy)
    if span_deg >= 325.0:
        return CirclePrimitive(cx=cx, cy=cy, r=r, stroke_width=sw, color_hint=color)
    if 42.0 <= span_deg < 325.0:
        # Reject huge-radius near-straight curves.
        chord = float(np.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1]))
        if chord > 4.0 and span_deg >= 50.0:
            return arc_from_center(
                cx=cx,
                cy=cy,
                r=r,
                start_deg=start_deg,
                end_deg=end_deg,
                sweep=sweep,
                stroke_width=sw,
                color_hint=color,
            )
    return None


def _snap_angle(line: LinePrimitive, ortho_tol_deg: float = 3.0, diag_tol_deg: float = 2.5) -> None:
    """Snap near-orthogonal and near-45-degree segments cleanly about their midpoint."""
    dx = line.x2 - line.x1
    dy = line.y2 - line.y1
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return
    ang = math.degrees(math.atan2(dy, dx))
    mx, my = (line.x1 + line.x2) * 0.5, (line.y1 + line.y2) * 0.5
    half = length * 0.5

    def _diff(a: float, target: float) -> float:
        d = (a - target + 180.0) % 360.0 - 180.0
        return abs(d)

    for target in (0.0, 90.0, -90.0, 180.0, -180.0):
        if _diff(ang, target) <= ortho_tol_deg:
            if abs(target) in (0.0, 180.0):
                line.y1 = my
                line.y2 = my
            else:
                line.x1 = mx
                line.x2 = mx
            return

    for target in (45.0, -45.0, 135.0, -135.0):
        if _diff(ang, target) <= diag_tol_deg:
            rad = math.radians(target)
            ux, uy = math.cos(rad) * half, math.sin(rad) * half
            line.x1 = mx - ux
            line.y1 = my - uy
            line.x2 = mx + ux
            line.y2 = my + uy
            return


def _angle_diff_180(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _point_line_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return math.hypot(px - x1, py - y1)
    return abs(dx * (y1 - py) - dy * (x1 - px)) / length


def merge_collinear_lines(
    lines: Sequence[LinePrimitive],
    angle_tol_deg: float = 2.0,
    perp_tol_px: float = 2.2,
    gap_tol_px: float = 3.2,
) -> List[LinePrimitive]:
    """Merge overlapping or near-touching collinear solid line segments."""
    if not lines:
        return []
    # Sort longest first so host direction stays stable.
    pool = sorted(
        [LinePrimitive(**ln.__dict__) for ln in lines if ln.length >= 2.0],
        key=lambda ln: ln.length,
        reverse=True,
    )
    used = [False] * len(pool)
    merged: List[LinePrimitive] = []

    for i, base in enumerate(pool):
        if used[i]:
            continue
        used[i] = True
        ang = base.angle_deg
        rad = math.radians(ang)
        ux, uy = math.cos(rad), math.sin(rad)
        nx, ny = -uy, ux
        mx, my = base.midpoint
        ox = nx * mx + ny * my
        t_min = ux * base.x1 + uy * base.y1
        t_max = ux * base.x2 + uy * base.y2
        if t_min > t_max:
            t_min, t_max = t_max, t_min
        sw_sum = base.stroke_width * base.length
        len_sum = base.length
        color = base.color_hint

        changed = True
        while changed:
            changed = False
            for j, cand in enumerate(pool):
                if used[j]:
                    continue
                if base.is_dashed != cand.is_dashed:
                    continue
                if _angle_diff_180(ang, cand.angle_deg) > angle_tol_deg:
                    continue
                cmx, cmy = cand.midpoint
                if abs((nx * cmx + ny * cmy) - ox) > perp_tol_px:
                    continue
                # Check endpoints are also close to line normal.
                if abs((nx * cand.x1 + ny * cand.y1) - ox) > perp_tol_px * 1.4:
                    continue
                if abs((nx * cand.x2 + ny * cand.y2) - ox) > perp_tol_px * 1.4:
                    continue
                ct1 = ux * cand.x1 + uy * cand.y1
                ct2 = ux * cand.x2 + uy * cand.y2
                c_min, c_max = min(ct1, ct2), max(ct1, ct2)
                gap = max(0.0, max(t_min, c_min) - min(t_max, c_max))
                if gap <= gap_tol_px:
                    t_min = min(t_min, c_min)
                    t_max = max(t_max, c_max)
                    sw_sum += cand.stroke_width * cand.length
                    len_sum += cand.length
                    if color is None and cand.color_hint is not None:
                        color = cand.color_hint
                    used[j] = True
                    changed = True

        x1 = ux * t_min + nx * ox
        y1 = uy * t_min + ny * ox
        x2 = ux * t_max + nx * ox
        y2 = uy * t_max + ny * ox
        out_line = LinePrimitive(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            stroke_width=sw_sum / max(1e-6, len_sum),
            is_dashed=base.is_dashed,
            dash_pattern=base.dash_pattern,
            color_hint=color,
        )
        _snap_angle(out_line, ortho_tol_deg=2.0, diag_tol_deg=1.5)
        merged.append(out_line)
    return merged


def reconstruct_dashed_lines(
    lines: Sequence[LinePrimitive],
    *,
    max_dash_len: float = 55.0,
    perp_tol_px: float = 2.4,
    angle_tol_deg: float = 2.5,
) -> List[LinePrimitive]:
    """Collapse collinear periodic dash / dash-dot sequences into single dashed <line> primitives."""
    if len(lines) < 3:
        return list(lines)

    short_idx = [
        i
        for i, ln in enumerate(lines)
        if not ln.is_dashed and 2.0 <= ln.length <= max_dash_len
    ]
    if len(short_idx) < 3:
        return list(lines)

    consumed: set[int] = set()
    new_dashed: List[LinePrimitive] = []
    # Sort longest dash first so dash direction is cleaner than dot direction.
    short_idx.sort(key=lambda i: lines[i].length, reverse=True)

    for seed_i in short_idx:
        if seed_i in consumed:
            continue
        seed = lines[seed_i]
        if seed.length < 6.0:
            continue
        ang = seed.angle_deg
        rad = math.radians(ang)
        ux, uy = math.cos(rad), math.sin(rad)
        nx, ny = -uy, ux
        smx, smy = seed.midpoint
        ox = nx * smx + ny * smy

        group: List[Tuple[float, float, int]] = []
        for cand_i in short_idx:
            if cand_i in consumed:
                continue
            cand = lines[cand_i]
            # Allow tiny dots (length <= 5 px) regardless of orientation.
            if cand.length > 5.0 and _angle_diff_180(ang, cand.angle_deg) > angle_tol_deg:
                continue
            cmx, cmy = cand.midpoint
            if abs((nx * cmx + ny * cmy) - ox) > perp_tol_px:
                continue
            if abs((nx * cand.x1 + ny * cand.y1) - ox) > perp_tol_px * 1.4:
                continue
            if abs((nx * cand.x2 + ny * cand.y2) - ox) > perp_tol_px * 1.4:
                continue
            ct1 = ux * cand.x1 + uy * cand.y1
            ct2 = ux * cand.x2 + uy * cand.y2
            group.append((min(ct1, ct2), max(ct1, ct2), cand_i))

        if len(group) < 3:
            continue
        group.sort(key=lambda item: item[0])

        # Split into contiguous periodic runs (large empty gap separates distinct dashed lines).
        runs: List[List[Tuple[float, float, int]]] = [[group[0]]]
        for item in group[1:]:
            prev_max = runs[-1][-1][1]
            gap = item[0] - prev_max
            ref_dash = max(seed.length, runs[-1][-1][1] - runs[-1][-1][0], 8.0)
            if gap > max(95.0, ref_dash * 3.5):
                runs.append([item])
            else:
                runs[-1].append(item)

        for run in runs:
            if len(run) < 3:
                continue
            gaps = [run[k + 1][0] - run[k][1] for k in range(len(run) - 1)]
            pos_gaps = [g for g in gaps if g > 2.0]
            if len(pos_gaps) < 2:
                continue
            med_gap = float(np.median(pos_gaps))
            # Filter out occasional wide gaps caused by intersecting walls/columns before CV check.
            regular_gaps = [g for g in pos_gaps if g <= max(38.0, med_gap * 2.2)]
            if len(regular_gaps) < 2:
                continue
            gap_cv = float(np.std(regular_gaps) / max(1e-3, float(np.mean(regular_gaps))))
            span = run[-1][1] - run[0][0]
            if span < 60.0 or gap_cv > 0.65 or med_gap > 55.0:
                continue

            # Classify dash vs dot lengths for clean SVG stroke-dasharray.
            seg_lens = [item[1] - item[0] for item in run]
            long_lens = [sl for sl in seg_lens if sl >= 7.0]
            dot_lens = [sl for sl in seg_lens if sl < 7.0]
            if not long_lens:
                continue
            med_dash = float(np.median(long_lens))
            if len(dot_lens) >= max(2, int(0.4 * len(long_lens))):
                med_dot = max(1.5, float(np.median(dot_lens)))
                pattern = f"{med_dash:.1f},{med_gap:.1f},{med_dot:.1f},{med_gap:.1f}"
            else:
                pattern = f"{med_dash:.1f},{med_gap:.1f}"

            t_start = run[0][0]
            t_end = run[-1][1]
            # Refine normal offset by weighted centroid.
            w_total = sum(lines[idx].length for _, _, idx in run)
            ox_mean = (
                sum((nx * lines[idx].midpoint[0] + ny * lines[idx].midpoint[1]) * lines[idx].length for _, _, idx in run)
                / max(1e-6, w_total)
            )
            sw_mean = sum(lines[idx].stroke_width * lines[idx].length for _, _, idx in run) / max(1e-6, w_total)
            colors = [lines[idx].color_hint for _, _, idx in run if lines[idx].color_hint]
            color = colors[0] if colors else None

            out_ln = LinePrimitive(
                x1=ux * t_start + nx * ox_mean,
                y1=uy * t_start + ny * ox_mean,
                x2=ux * t_end + nx * ox_mean,
                y2=uy * t_end + ny * ox_mean,
                stroke_width=sw_mean,
                is_dashed=True,
                dash_pattern=pattern,
                color_hint=color,
            )
            _snap_angle(out_ln, ortho_tol_deg=2.5, diag_tol_deg=2.0)
            new_dashed.append(out_ln)
            for _, _, idx in run:
                consumed.add(idx)

    remaining = [ln for i, ln in enumerate(lines) if i not in consumed]
    # Also merge collinear dashed runs broken by solid columns/walls along the same axis line.
    if len(new_dashed) >= 2:
        new_dashed = merge_collinear_lines(
            new_dashed,
            angle_tol_deg=2.2,
            perp_tol_px=3.2,
            gap_tol_px=120.0,
        )
    return remaining + new_dashed


def snap_endpoints_and_junctions(
    lines: List[LinePrimitive],
    snap_radius: float = 3.5,
) -> List[LinePrimitive]:
    """Cluster close endpoints to exact shared CAD corners and snap near-miss T-junctions."""
    if not lines:
        return lines

    # Step 1: endpoint-to-endpoint clustering (union-find by distance).
    pts: List[Tuple[float, float]] = []
    for ln in lines:
        pts.append((ln.x1, ln.y1))
        pts.append((ln.x2, ln.y2))
    n = len(pts)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Spatial grid bucketing for O(n) clustering.
    cell = max(snap_radius, 1.0)
    buckets: Dict[Tuple[int, int], List[int]] = {}
    for i, (px, py) in enumerate(pts):
        key = (int(px // cell), int(py // cell))
        buckets.setdefault(key, []).append(i)
    r2 = snap_radius * snap_radius
    for (gx, gy), idxs in buckets.items():
        neighbors: List[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                neighbors.extend(buckets.get((gx + dx, gy + dy), ()))
        for i in idxs:
            ix, iy = pts[i]
            for j in neighbors:
                if j <= i:
                    continue
                jx, jy = pts[j]
                if (ix - jx) ** 2 + (iy - jy) ** 2 <= r2:
                    union(i, j)

    clusters: Dict[int, List[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)
    snapped_pts = list(pts)
    for idxs in clusters.values():
        if len(idxs) < 2:
            continue
        cx = sum(pts[i][0] for i in idxs) / len(idxs)
        cy = sum(pts[i][1] for i in idxs) / len(idxs)
        for i in idxs:
            snapped_pts[i] = (cx, cy)

    for li, ln in enumerate(lines):
        # Preserve exact H/V alignment if cluster shift is tiny.
        was_h = abs(ln.y1 - ln.y2) < 1e-4
        was_v = abs(ln.x1 - ln.x2) < 1e-4
        x1, y1 = snapped_pts[2 * li]
        x2, y2 = snapped_pts[2 * li + 1]
        if was_h and abs(y1 - y2) <= 1.2:
            ym = 0.5 * (y1 + y2)
            y1, y2 = ym, ym
        if was_v and abs(x1 - x2) <= 1.2:
            xm = 0.5 * (x1 + x2)
            x1, x2 = xm, xm
        ln.x1, ln.y1, ln.x2, ln.y2 = x1, y1, x2, y2

    # Step 2: snap near-miss T-junction endpoints onto nearby host segments.
    for i, ln in enumerate(lines):
        for end in (0, 1):
            px, py = (ln.x1, ln.y1) if end == 0 else (ln.x2, ln.y2)
            best_dist = snap_radius
            best_proj: Optional[Tuple[float, float]] = None
            for j, host in enumerate(lines):
                if i == j or host.is_dashed or ln.is_dashed:
                    continue
                if host.length < 10.0:
                    continue
                # Require distinct direction so parallel lines do not collapse together.
                if _angle_diff_180(ln.angle_deg, host.angle_deg) < 20.0:
                    continue
                dx, dy = host.x2 - host.x1, host.y2 - host.y1
                l2 = dx * dx + dy * dy
                t = ((px - host.x1) * dx + (py - host.y1) * dy) / max(1e-9, l2)
                if 0.0 <= t <= 1.0:
                    qx = host.x1 + t * dx
                    qy = host.y1 + t * dy
                    d = math.hypot(px - qx, py - qy)
                    if 0.25 < d < best_dist:
                        best_dist = d
                        best_proj = (qx, qy)
            if best_proj is not None:
                if end == 0:
                    ln.x1, ln.y1 = best_proj
                else:
                    ln.x2, ln.y2 = best_proj

    return [ln for ln in lines if ln.length >= 2.5]


def suppress_duplicate_lines(
    lines: Sequence[LinePrimitive],
    perp_tol_px: float = 2.0,
    angle_tol_deg: float = 2.0,
) -> List[LinePrimitive]:
    """Remove shorter duplicate segments lying fully on top of longer lines."""
    ordered = sorted(lines, key=lambda ln: ln.length, reverse=True)
    kept: List[LinePrimitive] = []
    for cand in ordered:
        duplicate = False
        for host in kept:
            if host.is_dashed != cand.is_dashed:
                continue
            if _angle_diff_180(host.angle_deg, cand.angle_deg) > angle_tol_deg:
                continue
            d1 = _point_line_dist(cand.x1, cand.y1, host.x1, host.y1, host.x2, host.y2)
            d2 = _point_line_dist(cand.x2, cand.y2, host.x1, host.y1, host.x2, host.y2)
            if d1 <= perp_tol_px and d2 <= perp_tol_px:
                dx, dy = host.x2 - host.x1, host.y2 - host.y1
                l2 = dx * dx + dy * dy
                t1 = ((cand.x1 - host.x1) * dx + (cand.y1 - host.y1) * dy) / max(1e-9, l2)
                t2 = ((cand.x2 - host.x1) * dx + (cand.y2 - host.y1) * dy) / max(1e-9, l2)
                if min(t1, t2) >= -0.04 and max(t1, t2) <= 1.04:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(cand)
    return kept


def merge_arcs_and_circles(
    arcs: Sequence[ArcPrimitive],
    circles: Sequence[CirclePrimitive],
) -> Tuple[List[ArcPrimitive], List[CirclePrimitive]]:
    """Merge duplicate circles and complementary/fragmented collinear arcs."""
    # Deduplicate concentric near-identical circles.
    out_circles: List[CirclePrimitive] = []
    for c in sorted(circles, key=lambda x: x.r, reverse=True):
        dup = any(
            math.hypot(c.cx - k.cx, c.cy - k.cy) <= 3.0 and abs(c.r - k.r) <= max(2.2, 0.08 * k.r)
            for k in out_circles
        )
        if not dup:
            out_circles.append(c)

    # Merge compatible arcs sharing center and radius.
    pool = list(arcs)
    used = [False] * len(pool)
    out_arcs: List[ArcPrimitive] = []
    for i, a in enumerate(pool):
        if used[i]:
            continue
        used[i] = True
        group = [a]
        for j in range(i + 1, len(pool)):
            if used[j]:
                continue
            b = pool[j]
            r_ref = max(a.r, b.r)
            if math.hypot(a.cx - b.cx, a.cy - b.cy) <= max(4.5, 0.18 * r_ref) and abs(a.r - b.r) <= max(
                3.2, 0.15 * r_ref
            ):
                group.append(b)
                used[j] = True
        if len(group) == 1:
            # Skip arc if already covered by an identical circle.
            covered = any(
                math.hypot(a.cx - k.cx, a.cy - k.cy) <= 3.5 and abs(a.r - k.r) <= max(2.5, 0.08 * k.r)
                for k in out_circles
            )
            if not covered:
                out_arcs.append(a)
            continue

        # Measure angular coverage across the group using 1-degree bins.
        bins = np.zeros(360, dtype=bool)
        for g in group:
            s = int(round(g.start_deg)) % 360
            span = int(round(abs(g.span_deg)))
            step = 1 if g.sweep == 1 else -1
            for k in range(span + 1):
                bins[(s + k * step) % 360] = True
        cx_m = float(np.mean([g.cx for g in group]))
        cy_m = float(np.mean([g.cy for g in group]))
        r_m = float(np.mean([g.r for g in group]))
        sw_m = float(np.mean([g.stroke_width for g in group]))
        color = next((g.color_hint for g in group if g.color_hint), None)

        if int(bins.sum()) >= 325:
            dup = any(
                math.hypot(cx_m - k.cx, cy_m - k.cy) <= 3.5 and abs(r_m - k.r) <= max(2.5, 0.08 * k.r)
                for k in out_circles
            )
            if not dup:
                out_circles.append(CirclePrimitive(cx=cx_m, cy=cy_m, r=r_m, stroke_width=sw_m, color_hint=color))
            continue

        # Extract merged contiguous spans (bridge tiny gaps <= 12 degrees).
        for deg in range(360):
            if not bins[deg]:
                # Check if gap <= 12 deg between filled bins.
                left = next((d for d in range(1, 13) if bins[(deg - d) % 360]), None)
                right = next((d for d in range(1, 13) if bins[(deg + d) % 360]), None)
                if left is not None and right is not None and left + right <= 12:
                    bins[deg] = True

        # Find contiguous runs.
        runs: List[Tuple[int, int]] = []
        idx = 0
        # Shift start to an empty bin if any.
        empty = np.where(~bins)[0]
        if empty.size == 0:
            out_circles.append(CirclePrimitive(cx=cx_m, cy=cy_m, r=r_m, stroke_width=sw_m, color_hint=color))
            continue
        offset = int(empty[0])
        in_run = False
        start_d = 0
        while idx < 360:
            d = (offset + idx) % 360
            if bins[d] and not in_run:
                in_run = True
                start_d = d
            elif not bins[d] and in_run:
                in_run = False
                runs.append((start_d, (d - 1) % 360))
            idx += 1
        if in_run:
            runs.append((start_d, (offset + 359) % 360))
        for sd, ed in runs:
            span = (ed - sd) % 360
            if span >= 35:
                out_arcs.append(
                    arc_from_center(
                        cx=cx_m,
                        cy=cy_m,
                        r=r_m,
                        start_deg=float(sd),
                        end_deg=float(ed),
                        sweep=1,
                        stroke_width=sw_m,
                        color_hint=color,
                    )
                )

    return out_arcs, out_circles


def extract_primitives(
    prep: PreprocessOutput,
    *,
    rdp_epsilon: float = 1.6,
    spur_len: int = 5,
    snap_radius: float = 3.5,
    reconstruct_dashes: bool = True,
) -> Tuple[List[LinePrimitive], List[ArcPrimitive], List[CirclePrimitive], np.ndarray]:
    """Extract regularized CAD lines, arcs, and circles from preprocessed masks."""
    scale = float(prep.thresholds.get("scale", 1.0))
    min_r = max(5.0, 5.0 * min(scale, 1.5))
    max_r = float(min(prep.width, prep.height)) * 0.42

    skel_line = zhang_suen_thin(prep.linework_mask)
    skel_line = prune_skeleton_spurs(skel_line, max_spur=max(3, int(round(spur_len * min(scale, 1.5)))))

    chains = trace_skeleton_chains(skel_line, from_solid=False, min_pixels=3)
    if np.any(prep.solid_boundary_mask):
        solid_thin = zhang_suen_thin(prep.solid_boundary_mask, max_iter=5)
        chains.extend(trace_skeleton_chains(solid_thin, from_solid=True, min_pixels=4))

    lines: List[LinePrimitive] = []
    arcs: List[ArcPrimitive] = []
    circles: List[CirclePrimitive] = []

    for ch in chains:
        pts = ch.points
        if pts.shape[0] < 2:
            continue
        sw = _estimate_stroke_width(prep.stroke_width_map, pts, from_solid=ch.from_solid)
        color = dominant_color_name(prep.color_hint_map, pts[:, 0], pts[:, 1])

        # Try full closed (or near-closed) circle fit first.
        near_closed = ch.closed or (
            pts.shape[0] >= 20
            and math.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1]) <= 6.5
        )
        if near_closed and not ch.from_solid:
            fitted = _try_fit_arc_or_circle(pts, True, min_r, max_r, sw, color)
            if isinstance(fitted, CirclePrimitive):
                circles.append(fitted)
                continue

        # Split compound chains (e.g. door leaf line + quarter-circle swing) at sharp corners.
        sub_chains = _split_at_sharp_corners(pts, angle_deg_thresh=48.0, step=6)
        for sub in sub_chains:
            if sub.shape[0] < 2:
                continue
            if not ch.from_solid and sub.shape[0] >= 8:
                fitted_sub = _try_fit_arc_or_circle(sub, False, min_r, max_r, sw, color)
                if isinstance(fitted_sub, CirclePrimitive):
                    circles.append(fitted_sub)
                    continue
                if isinstance(fitted_sub, ArcPrimitive):
                    arcs.append(fitted_sub)
                    continue

            simp = rdp_simplify(sub, epsilon=rdp_epsilon * min(scale, 1.4))
            for k in range(simp.shape[0] - 1):
                x1, y1 = float(simp[k, 0]), float(simp[k, 1])
                x2, y2 = float(simp[k + 1, 0]), float(simp[k + 1, 1])
                if math.hypot(x2 - x1, y2 - y1) < 2.2:
                    continue
                ln = LinePrimitive(x1=x1, y1=y1, x2=x2, y2=y2, stroke_width=sw, color_hint=color)
                _snap_angle(ln)
                lines.append(ln)

    # Regularize line primitives.
    lines = merge_collinear_lines(
        lines,
        angle_tol_deg=2.2,
        perp_tol_px=2.2 * min(scale, 1.3),
        gap_tol_px=3.0 * min(scale, 1.3),
    )
    if reconstruct_dashes:
        lines = reconstruct_dashed_lines(
            lines,
            max_dash_len=55.0 * min(scale, 2.0),
            perp_tol_px=2.4 * min(scale, 1.3),
        )
    lines = snap_endpoints_and_junctions(lines, snap_radius=snap_radius * min(scale, 1.25))
    lines = merge_collinear_lines(
        lines,
        angle_tol_deg=1.8,
        perp_tol_px=2.0 * min(scale, 1.25),
        gap_tol_px=2.8 * min(scale, 1.25),
    )
    lines = suppress_duplicate_lines(lines)
    arcs, circles = merge_arcs_and_circles(arcs, circles)

    # Combine skeleton for debugging/preview metrics.
    skel_all = skel_line | prep.solid_boundary_mask
    return lines, arcs, circles, skel_all


def naive_contour_baseline(binary: np.ndarray, epsilon: float = 0.8) -> List[LinePrimitive]:
    """Simple raw-contour tracing baseline (no merging, no arcs, no circles, no dash collapse)."""
    try:
        import cv2  # type: ignore[import-not-found]

        contours, _ = cv2.findContours(
            binary.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        lines: List[LinePrimitive] = []
        for cnt in contours:
            if len(cnt) < 2:
                continue
            approx = cv2.approxPolyDP(cnt, epsilon, closed=True)
            pts = approx.reshape(-1, 2)
            for i in range(len(pts)):
                x1, y1 = float(pts[i, 0]), float(pts[i, 1])
                x2, y2 = float(pts[(i + 1) % len(pts), 0]), float(pts[(i + 1) % len(pts), 1])
                if math.hypot(x2 - x1, y2 - y1) >= 1.0:
                    lines.append(LinePrimitive(x1=x1, y1=y1, x2=x2, y2=y2, stroke_width=1.0))
        return lines
    except Exception:
        # Pure-numpy fallback: run-length edge segments (still drastically unmerged).
        ys, xs = np.nonzero(binary)
        if ys.size == 0:
            return []
        lines = []
        h, w = binary.shape
        for y in range(h):
            row = binary[y]
            if not np.any(row):
                continue
            diffs = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
            starts = np.where(diffs == 1)[0]
            ends = np.where(diffs == -1)[0]
            for s, e in zip(starts.tolist(), ends.tolist()):
                if e - s >= 2:
                    lines.append(LinePrimitive(x1=float(s), y1=float(y), x2=float(e - 1), y2=float(y), stroke_width=1.0))
        return lines
