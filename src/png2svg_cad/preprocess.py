"""Adaptive preprocessing, color-hint extraction, stroke-width separation, and text-region detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .ocr import TextBoxCandidate

try:
    import cv2  # type: ignore[import-not-found]

    _HAS_CV2 = True
except Exception:
    cv2 = None  # type: ignore[assignment]
    _HAS_CV2 = False

_ndi = None  # type: ignore[assignment]
_HAS_SCIPY = False
if not _HAS_CV2:
    try:
        from scipy import ndimage as _ndi  # type: ignore[import-not-found]

        _HAS_SCIPY = True
    except Exception:
        _ndi = None  # type: ignore[assignment]
        _HAS_SCIPY = False


@dataclass
class ComponentInfo:
    label: int
    x: int
    y: int
    w: int
    h: int
    area: int
    cx: float
    cy: float
    fill_ratio: float
    mean_width: float
    color_hint: Optional[str] = None


@dataclass
class PreprocessOutput:
    width: int
    height: int
    gray_u8: np.ndarray
    rgb_u8: Optional[np.ndarray]
    binary: np.ndarray
    linework_mask: np.ndarray
    solid_boundary_mask: np.ndarray
    solid_fill_mask: np.ndarray
    text_mask: np.ndarray
    thick_mask: np.ndarray
    medium_mask: np.ndarray
    thin_mask: np.ndarray
    dist_map: np.ndarray
    stroke_width_map: np.ndarray
    color_hint_map: Optional[np.ndarray]
    inverted: bool
    is_bimodal: bool
    thresholds: Dict[str, float] = field(default_factory=dict)
    text_candidates: List[TextBoxCandidate] = field(default_factory=list)


# Color-hint integer codes for compact per-pixel array storage.
COLOR_NONE = 0
COLOR_RED = 1
COLOR_GREEN = 2
COLOR_BLUE = 3
COLOR_CYAN = 4
COLOR_YELLOW = 5
COLOR_MAGENTA = 6

COLOR_NAMES: Dict[int, Optional[str]] = {
    COLOR_NONE: None,
    COLOR_RED: "red",
    COLOR_GREEN: "green",
    COLOR_BLUE: "blue",
    COLOR_CYAN: "cyan",
    COLOR_YELLOW: "yellow",
    COLOR_MAGENTA: "magenta",
}


def load_image(path: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load PNG/image file as grayscale uint8 and RGB uint8 (if color present)."""
    with Image.open(path) as img:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        elif img.mode == "L":
            gray = np.asarray(img, dtype=np.uint8)
            return gray, None
        else:
            rgb = img.convert("RGB")
    rgb_arr = np.asarray(rgb, dtype=np.uint8)
    gray_arr = (
        0.299 * rgb_arr[:, :, 0] + 0.587 * rgb_arr[:, :, 1] + 0.114 * rgb_arr[:, :, 2]
    ).astype(np.uint8)
    return gray_arr, rgb_arr


def _extract_color_hints(rgb_u8: np.ndarray) -> np.ndarray:
    """Classify saturated CAD layer hues into compact uint8 codes."""
    r = rgb_u8[:, :, 0].astype(np.float32)
    g = rgb_u8[:, :, 1].astype(np.float32)
    b = rgb_u8[:, :, 2].astype(np.float32)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    delta = mx - mn
    sat = np.where(mx > 1.0, delta / np.maximum(mx, 1.0), 0.0)
    hints = np.zeros(rgb_u8.shape[:2], dtype=np.uint8)
    strong = (sat > 0.28) & (delta > 35.0)
    if not np.any(strong):
        return hints

    hue = np.zeros_like(mx)
    m_r = strong & (mx == r)
    m_g = strong & (mx == g) & ~m_r
    m_b = strong & (mx == b) & ~m_r & ~m_g
    hue[m_r] = (60.0 * ((g[m_r] - b[m_r]) / delta[m_r])) % 360.0
    hue[m_g] = 60.0 * (((b[m_g] - r[m_g]) / delta[m_g]) + 2.0)
    hue[m_b] = 60.0 * (((r[m_b] - g[m_b]) / delta[m_b]) + 4.0)

    hints[strong & ((hue < 25.0) | (hue >= 335.0))] = COLOR_RED
    hints[strong & (hue >= 25.0) & (hue < 75.0)] = COLOR_YELLOW
    hints[strong & (hue >= 75.0) & (hue < 160.0)] = COLOR_GREEN
    hints[strong & (hue >= 160.0) & (hue < 210.0)] = COLOR_CYAN
    hints[strong & (hue >= 210.0) & (hue < 275.0)] = COLOR_BLUE
    hints[strong & (hue >= 275.0) & (hue < 335.0)] = COLOR_MAGENTA
    return hints


def dominant_color_name(
    color_hint_map: Optional[np.ndarray],
    xs: np.ndarray,
    ys: np.ndarray,
) -> Optional[str]:
    if color_hint_map is None or xs.size == 0:
        return None
    h, w = color_hint_map.shape
    xi = np.clip(np.round(xs).astype(np.int32), 0, w - 1)
    yi = np.clip(np.round(ys).astype(np.int32), 0, h - 1)
    vals = color_hint_map[yi, xi]
    nz = vals[vals > 0]
    if nz.size == 0 or nz.size < 0.35 * vals.size:
        return None
    counts = np.bincount(nz, minlength=7)
    code = int(np.argmax(counts[1:]) + 1)
    return COLOR_NAMES.get(code)


def _detect_dark_background(gray_u8: np.ndarray) -> bool:
    """Detect dark-background CAD exports via border and global median luminance."""
    h, w = gray_u8.shape
    border = np.concatenate(
        [
            gray_u8[0, :],
            gray_u8[h - 1, :],
            gray_u8[:, 0],
            gray_u8[:, w - 1],
        ]
    )
    med_border = float(np.median(border))
    med_global = float(np.median(gray_u8))
    return med_border < 110.0 and med_global < 120.0


def otsu_threshold(gray_u8: np.ndarray) -> float:
    """Compute Otsu global threshold on uint8 image."""
    hist = np.bincount(gray_u8.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 128.0
    bins = np.arange(256, dtype=np.float64)
    sum_total = float((hist * bins).sum())
    w_bg = 0.0
    sum_bg = 0.0
    best_var = -1.0
    best_t = 128.0
    for t in range(256):
        w_bg += hist[t]
        if w_bg == 0.0:
            continue
        w_fg = total - w_bg
        if w_fg == 0.0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / w_bg
        mean_fg = (sum_total - sum_bg) / w_fg
        var_between = w_bg * w_fg * (mean_bg - mean_fg) ** 2
        if var_between > best_var:
            best_var = var_between
            best_t = float(t)
    return best_t


def _integral_box_stats(arr: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """O(H*W) local mean and std using padded integral images."""
    h, w = arr.shape
    r = max(1, window // 2)
    padded = np.pad(arr, ((r, r), (r, r)), mode="edge")
    p_sq = padded * padded

    def _box_sum(x: np.ndarray) -> np.ndarray:
        s = np.zeros((x.shape[0] + 1, x.shape[1] + 1), dtype=np.float64)
        np.cumsum(x, axis=0, out=s[1:, 1:])
        np.cumsum(s[1:, 1:], axis=1, out=s[1:, 1:])
        k = 2 * r + 1
        return s[k : k + h, k : k + w] - s[:h, k : k + w] - s[k : k + h, :w] + s[:h, :w]

    area = float((2 * r + 1) ** 2)
    mean = _box_sum(padded) / area
    mean_sq = _box_sum(p_sq) / area
    var = np.maximum(0.0, mean_sq - mean * mean)
    return mean, np.sqrt(var)


def sauvola_binarize(
    gray_u8: np.ndarray,
    window: int = 51,
    k: float = 0.22,
    r_val: float = 128.0,
) -> np.ndarray:
    """Sauvola adaptive threshold returning True for dark foreground strokes."""
    arr = gray_u8.astype(np.float64)
    mean, std = _integral_box_stats(arr, window)
    thresh = mean * (1.0 + k * (std / r_val - 1.0))
    return arr < thresh


def _is_bimodal_clean(gray_u8: np.ndarray, t_otsu: float) -> bool:
    """Identify crisp digital CAD renders where global Otsu avoids hollowing thick solids."""
    bg = gray_u8 >= t_otsu
    fg = ~bg
    bg_ratio = float(bg.mean())
    if bg_ratio < 0.60 or not np.any(fg):
        return False
    bg_vals = gray_u8[bg]
    fg_vals = gray_u8[fg]
    bg_std = float(np.std(bg_vals))
    bg_mean = float(np.mean(bg_vals))
    fg_mean = float(np.mean(fg_vals))
    return bg_std < 18.0 and (bg_mean - fg_mean) > 85.0


def binary_erode_3x3(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        padded[0:h, 0:w]
        & padded[0:h, 1 : w + 1]
        & padded[0:h, 2 : w + 2]
        & padded[1 : h + 1, 0:w]
        & padded[1 : h + 1, 1 : w + 1]
        & padded[1 : h + 1, 2 : w + 2]
        & padded[2 : h + 2, 0:w]
        & padded[2 : h + 2, 1 : w + 1]
        & padded[2 : h + 2, 2 : w + 2]
    )


def binary_dilate_3x3(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        padded[0:h, 0:w]
        | padded[0:h, 1 : w + 1]
        | padded[0:h, 2 : w + 2]
        | padded[1 : h + 1, 0:w]
        | padded[1 : h + 1, 1 : w + 1]
        | padded[1 : h + 1, 2 : w + 2]
        | padded[2 : h + 2, 0:w]
        | padded[2 : h + 2, 1 : w + 1]
        | padded[2 : h + 2, 2 : w + 2]
    )


def binary_erode_4conn(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        padded[1 : h + 1, 1 : w + 1]
        & padded[0:h, 1 : w + 1]
        & padded[2 : h + 2, 1 : w + 1]
        & padded[1 : h + 1, 0:w]
        & padded[1 : h + 1, 2 : w + 2]
    )


def binary_dilate_4conn(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        padded[1 : h + 1, 1 : w + 1]
        | padded[0:h, 1 : w + 1]
        | padded[2 : h + 2, 1 : w + 1]
        | padded[1 : h + 1, 0:w]
        | padded[1 : h + 1, 2 : w + 2]
    )


def compute_distance_transform(binary: np.ndarray) -> np.ndarray:
    """Euclidean distance to background for foreground pixels."""
    if not np.any(binary):
        return np.zeros(binary.shape, dtype=np.float32)
    if _HAS_CV2:
        return cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    if _HAS_SCIPY:
        return _ndi.distance_transform_edt(binary).astype(np.float32)
    # Pure-numpy 2-pass Chamfer 3-4 distance transform fallback.
    h, w = binary.shape
    inf = 1e6
    dist = np.where(binary, inf, 0.0).astype(np.float32)
    d1 = 1.0
    d2 = 1.35
    for y in range(h):
        row = dist[y]
        if y > 0:
            prev = dist[y - 1]
            row = np.minimum(row, prev + d1)
            if w > 1:
                row[1:] = np.minimum(row[1:], prev[:-1] + d2)
                row[:-1] = np.minimum(row[:-1], prev[1:] + d2)
        for x in range(1, w):
            v = row[x - 1] + d1
            if v < row[x]:
                row[x] = v
        dist[y] = row
    for y in range(h - 1, -1, -1):
        row = dist[y]
        if y + 1 < h:
            nxt = dist[y + 1]
            row = np.minimum(row, nxt + d1)
            if w > 1:
                row[:-1] = np.minimum(row[:-1], nxt[1:] + d2)
                row[1:] = np.minimum(row[1:], nxt[:-1] + d2)
        for x in range(w - 2, -1, -1):
            v = row[x + 1] + d1
            if v < row[x]:
                row[x] = v
        dist[y] = row
    return dist


def connected_components(
    mask: np.ndarray,
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Return (num_labels, labels, stats[N,5]=(x,y,w,h,area), centroids[N,2]=(cx,cy))."""
    if _HAS_CV2:
        return cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if _HAS_SCIPY:
        struct = np.ones((3, 3), dtype=np.int32)
        labels, n = _ndi.label(mask, structure=struct)
        stats = np.zeros((n + 1, 5), dtype=np.int32)
        centroids = np.zeros((n + 1, 2), dtype=np.float64)
        slices = _ndi.find_objects(labels)
        for idx, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            ys, xs = np.nonzero(labels[sl] == idx)
            y0, x0 = sl[0].start, sl[1].start
            y1, x1 = sl[0].stop, sl[1].stop
            area = int(xs.size)
            stats[idx] = (x0, y0, x1 - x0, y1 - y0, area)
            centroids[idx] = (x0 + float(xs.mean()), y0 + float(ys.mean()))
        return n + 1, labels.astype(np.int32), stats, centroids

    # Pure-numpy union-find fallback (compact & deterministic for 8-connectivity).
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    labels = np.zeros((h, w), dtype=np.int32)
    if ys.size == 0:
        return 1, labels, np.zeros((1, 5), dtype=np.int32), np.zeros((1, 2), dtype=np.float64)

    parent: List[int] = [0]
    next_id = 1
    for y, x in zip(ys.tolist(), xs.tolist()):
        nbrs = []
        if x > 0 and labels[y, x - 1] > 0:
            nbrs.append(int(labels[y, x - 1]))
        if y > 0:
            if x > 0 and labels[y - 1, x - 1] > 0:
                nbrs.append(int(labels[y - 1, x - 1]))
            if labels[y - 1, x] > 0:
                nbrs.append(int(labels[y - 1, x]))
            if x + 1 < w and labels[y - 1, x + 1] > 0:
                nbrs.append(int(labels[y - 1, x + 1]))
        if not nbrs:
            labels[y, x] = next_id
            parent.append(next_id)
            next_id += 1
        else:
            roots = []
            for nb in nbrs:
                r = nb
                while parent[r] != r:
                    parent[r] = parent[parent[r]]
                    r = parent[r]
                roots.append(r)
            mn = min(roots)
            labels[y, x] = mn
            for r in roots:
                if r != mn:
                    parent[r] = mn

    remap = np.zeros(next_id, dtype=np.int32)
    cur = 1
    for i in range(1, next_id):
        r = i
        while parent[r] != r:
            r = parent[r]
        if remap[r] == 0:
            remap[r] = cur
            cur += 1
        remap[i] = remap[r]
    labels = remap[labels]
    stats = np.zeros((cur, 5), dtype=np.int32)
    centroids = np.zeros((cur, 2), dtype=np.float64)
    lbl_vals = labels[ys, xs]
    for idx in range(1, cur):
        sel = lbl_vals == idx
        cx_arr = xs[sel]
        cy_arr = ys[sel]
        if cx_arr.size == 0:
            continue
        x0, x1 = int(cx_arr.min()), int(cx_arr.max())
        y0, y1 = int(cy_arr.min()), int(cy_arr.max())
        stats[idx] = (x0, y0, x1 - x0 + 1, y1 - y0 + 1, int(cx_arr.size))
        centroids[idx] = (float(cx_arr.mean()), float(cy_arr.mean()))
    return cur, labels, stats, centroids


def _remove_tiny_specks(binary: np.ndarray, min_area: int = 4) -> np.ndarray:
    num, labels, stats, _ = connected_components(binary)
    if num <= 1:
        return binary
    keep = np.ones(num, dtype=bool)
    keep[0] = False
    areas = stats[:, 4]
    keep[areas < min_area] = False
    return keep[labels]


def _separate_solid_regions(
    binary: np.ndarray,
    dist_map: np.ndarray,
    solid_half_width: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split thick solid-filled shapes (e.g. filled concrete columns) from thin linework.

    Uses morphological opening with a square structuring element so attached thin walls
    detach cleanly instead of bulging solid column corners into octagons.
    """
    k = max(5, int(round(solid_half_width * 2.0)) | 1)
    if _HAS_CV2:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        solid = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
    else:
        r = k // 2
        eroded = binary.copy()
        for _ in range(r):
            eroded = binary_erode_3x3(eroded)
        solid = eroded
        for _ in range(r):
            solid = binary_dilate_3x3(solid)

    if not np.any(solid):
        return binary.copy(), np.zeros_like(binary), np.zeros_like(binary)

    # Filter out tiny blobs; keep genuine filled columns/solid wall bands.
    num, labels, stats, _ = connected_components(solid)
    keep = np.zeros(num, dtype=bool)
    min_solid_area = max(100, int((solid_half_width * 2.0) ** 2 * 1.1))
    for i in range(1, num):
        area = int(stats[i, 4])
        bw = int(stats[i, 2])
        bh = int(stats[i, 3])
        if area >= min_solid_area and min(bw, bh) >= max(10, int(solid_half_width * 2.0)):
            keep[i] = True
    solid_clean = keep[labels]
    if not np.any(solid_clean):
        return binary.copy(), np.zeros_like(binary), np.zeros_like(binary)

    # Outer 1-px perimeter inside the solid mask.
    solid_boundary = solid_clean & ~binary_erode_4conn(solid_clean)
    linework = binary & ~solid_clean
    # Remove tiny 1-px AA fringes hugging solid boundaries.
    fringe = binary_dilate_3x3(solid_clean) & ~solid_clean
    num_l, labels_l, stats_l, _ = connected_components(linework)
    if num_l > 1:
        drop_l = np.zeros(num_l, dtype=bool)
        for i in range(1, num_l):
            if stats_l[i, 4] <= 8:
                x, y, bw, bh, _ = stats_l[i]
                sub_f = fringe[y : y + bh, x : x + bw]
                sub_l = labels_l[y : y + bh, x : x + bw] == i
                if np.any(sub_f & sub_l):
                    drop_l[i] = True
        if np.any(drop_l):
            linework = linework & ~drop_l[labels_l]
    return linework, solid_boundary, solid_clean


def _detect_text_components(
    linework: np.ndarray,
    dist_map: np.ndarray,
    w: int,
    h: int,
    scale: float,
) -> Tuple[np.ndarray, List[TextBoxCandidate]]:
    """Detect compact glyph components and group them into word/label candidates.

    Carefully protects isolated periodic dash strokes so dashed grid lines are preserved.
    """
    num, labels, stats, centroids = connected_components(linework)
    if num <= 1:
        return np.zeros_like(linework), []

    min_glyph_h = max(6, int(round(8 * scale)))
    max_glyph_h = max(28, int(round(56 * scale)))
    max_glyph_w = max(26, int(round(60 * scale)))
    max_glyph_area = int(round(1800 * scale * scale))

    glyph_ids: List[int] = []
    narrow_ids: List[int] = []
    dash_like: List[Tuple[int, float, float, int, int, int]] = []

    for i in range(1, num):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < 6 or area > max_glyph_area:
            continue
        if max(bw, bh) > max(max_glyph_w, max_glyph_h):
            continue
        if max(bw, bh) < min_glyph_h:
            continue

        aspect = bw / max(1.0, float(bh))
        inv_aspect = bh / max(1.0, float(bw))
        fill_ratio = area / max(1.0, float(bw * bh))
        cx, cy = float(centroids[i, 0]), float(centroids[i, 1])

        # Protect horizontal/vertical solid thin strokes (dashes, short ticks).
        if aspect >= 3.2 and bh <= max(5, int(round(5 * scale))) and fill_ratio >= 0.62:
            dash_like.append((i, cx, cy, x, y, bw))
            continue
        if inv_aspect >= 3.5 and bw <= max(5, int(round(5 * scale))) and fill_ratio >= 0.62:
            # Could be a vertical dash OR digit '1'/'I'; decide via neighbor grouping below.
            narrow_ids.append(i)
            continue

        # Skip hollow circles (axis bubbles, columns, symbols) even when they enclose a digit/label.
        if min(bw, bh) >= max(18, int(round(20 * scale))) and 0.72 <= aspect <= 1.38 and fill_ratio < 0.42:
            sub = labels[y : y + bh, x : x + bw] == i
            yy, xx = np.ogrid[0:bh, 0:bw]
            cy_l, cx_l = (bh - 1) * 0.5, (bw - 1) * 0.5
            rx_l, ry_l = max(1.0, bw * 0.5), max(1.0, bh * 0.5)
            rn = np.sqrt(((xx - cx_l) / rx_l) ** 2 + ((yy - cy_l) / ry_l) ** 2)
            ring_band = (rn >= 0.72) & (rn <= 1.12)
            inner_band = rn < 0.58
            if np.any(ring_band) and float(sub[ring_band].mean()) >= 0.14:
                if not np.any(inner_band) or float(sub[inner_band].mean()) < 0.25:
                    # Also check 8 angular sectors around the outer ring so circles aren't mistaken for text.
                    ang = np.degrees(np.arctan2(yy - cy_l, xx - cx_l)) % 360.0
                    ring_fg = sub & ring_band
                    if np.any(ring_fg):
                        secs = np.unique((ang[ring_fg] / 45.0).astype(np.int32) % 8)
                        if secs.size >= 6:
                            continue

        # Compact glyphs: moderate aspect ratio, reasonable stroke density.
        if 0.16 <= aspect <= 2.4 and 0.09 <= fill_ratio <= 0.85:
            # Skip diagonal thin dashes (e.g., dashed diagonal lines or ticks).
            sub_dist = dist_map[y : y + bh, x : x + bw][labels[y : y + bh, x : x + bw] == i]
            mean_sw = float(sub_dist.mean()) * 2.0 if sub_dist.size else 1.5
            # Check if it's purely a simple straight tick/diagonal stroke (small area, very low bbox fill).
            if fill_ratio < 0.22 and area < 18 * scale and min(bw, bh) > 8 * scale and mean_sw < 2.2:
                continue
            glyph_ids.append(i)

    # Reject isolated single-stroke noise that is neither near another glyph nor CJK-complex.
    boxes: Dict[int, Tuple[int, int, int, int, float, float]] = {}
    for i in glyph_ids + narrow_ids:
        x, y, bw, bh, _ = (int(v) for v in stats[i])
        boxes[i] = (x, y, bw, bh, float(centroids[i, 0]), float(centroids[i, 1]))

    confirmed: set[int] = set()
    # Keep complex CJK-like glyphs (high perimeter/area inside compact square box) even standalone.
    for i in glyph_ids:
        x, y, bw, bh, area = (int(v) for v in stats[i])
        fill_ratio = area / max(1.0, float(bw * bh))
        aspect = bw / max(1.0, float(bh))
        if min(bw, bh) >= max(10, int(round(11 * scale))) and 0.55 <= aspect <= 1.6 and fill_ratio >= 0.24:
            confirmed.add(i)

    # Pairwise adjacency confirms horizontal or vertical text strings (including '1', 'I', '3600').
    all_ids = glyph_ids + narrow_ids
    for idx_a, a in enumerate(all_ids):
        xa, ya, bwa, bha, cxa, cya = boxes[a]
        ha_ref = max(bwa, bha)
        for b in all_ids[idx_a + 1 :]:
            xb, yb, bwb, bhb, cxb, cyb = boxes[b]
            hb_ref = max(bwb, bhb)
            # Similar height/size for horizontal text line.
            if max(bha, bhb) <= 1.85 * max(1, min(bha, bhb)):
                if abs(cya - cyb) <= 0.45 * max(bha, bhb):
                    gap_x = max(0, max(xa, xb) - min(xa + bwa, xb + bwb))
                    if gap_x <= 1.6 * max(bha, bhb):
                        confirmed.add(a)
                        confirmed.add(b)
            # Vertical stacked text line.
            if max(bwa, bwb) <= 1.85 * max(1, min(bwa, bwb)):
                if abs(cxa - cxb) <= 0.45 * max(bwa, bwb):
                    gap_y = max(0, max(ya, yb) - min(ya + bha, yb + bhb))
                    if gap_y <= 1.6 * max(ha_ref, hb_ref):
                        confirmed.add(a)
                        confirmed.add(b)

    # Also confirm isolated single glyphs sitting strictly inside a hollow circular axis bubble.
    ring_candidates: List[Tuple[float, float, float]] = []
    for i in range(1, num):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if min(bw, bh) < max(18, int(round(20 * scale))) or max(bw, bh) > max(90, int(round(120 * scale))):
            continue
        aspect = bw / max(1.0, float(bh))
        if not (0.72 <= aspect <= 1.38):
            continue
        fill_ratio = area / max(1.0, float(bw * bh))
        if fill_ratio < 0.42:
            sub = labels[y : y + bh, x : x + bw] == i
            yy, xx = np.ogrid[0:bh, 0:bw]
            cy_l, cx_l = (bh - 1) * 0.5, (bw - 1) * 0.5
            rn = np.sqrt(((xx - cx_l) / max(1.0, bw * 0.5)) ** 2 + ((yy - cy_l) / max(1.0, bh * 0.5)) ** 2)
            ring_fg = sub & (rn >= 0.72) & (rn <= 1.12)
            if np.any(ring_fg):
                ang = np.degrees(np.arctan2(yy - cy_l, xx - cx_l)) % 360.0
                if np.unique((ang[ring_fg] / 45.0).astype(np.int32) % 8).size >= 6:
                    ring_candidates.append((x + bw * 0.5, y + bh * 0.5, 0.25 * (bw + bh)))

    for i in all_ids:
        if i in confirmed:
            continue
        _, _, bwa, bha, cxa, cya = boxes[i]
        for rcx, rcy, rr in ring_candidates:
            if np.hypot(cxa - rcx, cya - rcy) < 0.65 * rr and max(bwa, bha) < 1.55 * rr:
                confirmed.add(i)
                break

    if not confirmed:
        return np.zeros_like(linework), []

    # Guard: never mark a component that is part of a periodic collinear dash sequence.
    # (Mostly already excluded by aspect >= 3.2 above, this catches shorter fat dashes.)
    dash_protect: set[int] = set()
    for i in list(confirmed):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        fill_ratio = area / max(1.0, float(bw * bh))
        if fill_ratio > 0.78 and (bw >= 2.3 * bh or bh >= 2.3 * bw) and min(bw, bh) <= max(4, int(round(4 * scale))):
            # Check if aligned with >= 2 other horizontal/vertical thin segments.
            cxi, cyi = float(centroids[i, 0]), float(centroids[i, 1])
            aligned = 0
            for j, cxj, cyj, _, _, bwj in dash_like:
                if bw >= 2.3 * bh and abs(cyi - cyj) <= 3.0 and abs(cxi - cxj) <= 6.0 * max(bw, bwj):
                    aligned += 1
                elif bh >= 2.3 * bw and abs(cxi - cxj) <= 3.0 and abs(cyi - cyj) <= 6.0 * max(bh, 20):
                    aligned += 1
            if aligned >= 1:
                dash_protect.add(i)
    confirmed -= dash_protect

    if not confirmed:
        return np.zeros_like(linework), []

    keep_text = np.zeros(num, dtype=bool)
    for i in confirmed:
        keep_text[i] = True
    text_mask = keep_text[labels]

    # Merge confirmed glyph boxes into word/line TextBoxCandidates.
    c_boxes = [(int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])) for i in sorted(confirmed)]
    merged = _merge_text_boxes(c_boxes)
    return text_mask, merged


def _merge_text_boxes(boxes: List[Tuple[int, int, int, int]]) -> List[TextBoxCandidate]:
    if not boxes:
        return []
    rects = [[x, y, x + w, y + h] for x, y, w, h in boxes]
    changed = True
    while changed:
        changed = False
        used = [False] * len(rects)
        next_rects: List[List[int]] = []
        for i, a in enumerate(rects):
            if used[i]:
                continue
            used[i] = True
            ax0, ay0, ax1, ay1 = a
            ah = max(1, ay1 - ay0)
            for j in range(i + 1, len(rects)):
                if used[j]:
                    continue
                bx0, by0, bx1, by1 = rects[j]
                bh = max(1, by1 - by0)
                if max(ah, bh) > 2.0 * min(ah, bh):
                    continue
                v_overlap = min(ay1, by1) - max(ay0, by0)
                h_gap = max(0, max(ax0, bx0) - min(ax1, bx1))
                if v_overlap >= 0.3 * min(ah, bh) and h_gap <= 1.2 * max(ah, bh):
                    ax0 = min(ax0, bx0)
                    ay0 = min(ay0, by0)
                    ax1 = max(ax1, bx1)
                    ay1 = max(ay1, by1)
                    ah = max(1, ay1 - ay0)
                    used[j] = True
                    changed = True
            next_rects.append([ax0, ay0, ax1, ay1])
        rects = next_rects
    return [TextBoxCandidate(x=r[0], y=r[1], w=r[2] - r[0], h=r[3] - r[1]) for r in rects]


def preprocess_image(
    gray_u8: np.ndarray,
    rgb_u8: Optional[np.ndarray] = None,
    *,
    mask_text: bool = True,
    solid_half_width: Optional[float] = None,
) -> PreprocessOutput:
    """Run full adaptive preprocessing, stroke separation, solid/line split, and text masking."""
    h, w = gray_u8.shape
    scale = float(np.clip(min(w, h) / 1100.0, 0.7, 3.5))

    inverted = _detect_dark_background(gray_u8)
    norm_gray = (255 - gray_u8).astype(np.uint8) if inverted else gray_u8.copy()
    color_hint_map = _extract_color_hints(rgb_u8) if rgb_u8 is not None else None

    t_otsu = otsu_threshold(norm_gray)
    is_bimodal = _is_bimodal_clean(norm_gray, t_otsu)

    if is_bimodal:
        binary = norm_gray < min(t_otsu + 12.0, 215.0)
    else:
        win = int(round(51 * scale))
        if win % 2 == 0:
            win += 1
        win = max(25, min(151, win))
        sauv = sauvola_binarize(norm_gray, window=win, k=0.20)
        global_fg = norm_gray < max(60.0, t_otsu * 0.92)
        binary = sauv | global_fg

    binary = _remove_tiny_specks(binary, min_area=max(3, int(round(3 * scale))))
    dist_map = compute_distance_transform(binary)
    stroke_width_map = dist_map * 2.0

    # Adaptive solid-region threshold: thick concrete columns / solid wall bands.
    if solid_half_width is None:
        solid_half_width = max(4.2, 4.2 * min(scale, 2.0))
    linework_raw, solid_boundary, solid_fill = _separate_solid_regions(
        binary, dist_map, solid_half_width=solid_half_width
    )

    # Adaptive stroke-width thresholds from foreground ridge pixels.
    fg_sw = stroke_width_map[linework_raw]
    if fg_sw.size > 0:
        p50 = float(np.percentile(fg_sw, 50))
        p80 = float(np.percentile(fg_sw, 80))
    else:
        p50, p80 = 2.0, 4.0

    thin_max = max(2.2, p50 * 1.15)
    thick_min = max(thin_max + 1.8, p80 * 1.35, 4.2 * min(scale, 1.8))

    thin_mask = binary & (stroke_width_map <= thin_max)
    thick_mask = solid_fill | (binary & (stroke_width_map >= thick_min))
    medium_mask = binary & ~thin_mask & ~thick_mask

    text_mask = np.zeros_like(binary)
    text_candidates: List[TextBoxCandidate] = []
    if mask_text:
        text_mask, text_candidates = _detect_text_components(
            linework_raw, dist_map, w, h, scale
        )
        linework_mask = linework_raw & ~text_mask
    else:
        linework_mask = linework_raw

    return PreprocessOutput(
        width=w,
        height=h,
        gray_u8=norm_gray,
        rgb_u8=rgb_u8,
        binary=binary,
        linework_mask=linework_mask,
        solid_boundary_mask=solid_boundary,
        solid_fill_mask=solid_fill,
        text_mask=text_mask,
        thick_mask=thick_mask,
        medium_mask=medium_mask,
        thin_mask=thin_mask,
        dist_map=dist_map,
        stroke_width_map=stroke_width_map,
        color_hint_map=color_hint_map,
        inverted=inverted,
        is_bimodal=is_bimodal,
        thresholds={
            "otsu": t_otsu,
            "thin_max": thin_max,
            "thick_min": thick_min,
            "solid_half_width": solid_half_width,
            "scale": scale,
        },
        text_candidates=text_candidates,
    )
