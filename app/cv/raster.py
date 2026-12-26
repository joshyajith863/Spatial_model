"""
Raster blueprint ingestion: PNG/JPG/PDF -> NormalizedFloorplan (WORKPLAN Phase 1).

Pure OpenCV/Shapely geometry, no ML. Pipeline:

    load_raster()       image (or PDF page @ ~200 DPI) -> RGB array
    preprocess()        gray -> OTSU ink mask (+ dark-border crop, opt-in deskew)
    isolate_walls()     distance transform -> split thick (walls) from thin
                        (furniture, dimension lines, text, hatching); medium
                        strokes joined to a wall are kept (interior walls)
    vectorize_walls()   straight horizontal/vertical runs -> wall rectangles with
                        measured thickness; skeleton walk only for leftovers
    detect_openings()   gaps between facing wall ends; thin lines across the gap
                        = window, empty gap = door
    extract_rooms()     regions enclosed by walls + opening closers
    parse_raster()      assembles the above into a NormalizedFloorplan

Scale
-----
Raster plans carry no units. `pixels_per_meter` may be supplied by the caller
(Phase 2 adds two-point calibration in the viewer); otherwise it is estimated
from the median wall thickness assuming a typical wall of `assumed_wall_m`
metres, and the estimate is flagged in `floorplan.warnings`.

Coordinates
----------
Images are y-down; plan space is y-up in metres (same convention as the DXF
parser). Every exported coordinate is flipped: y_plan = (height - y_px) / ppm.
To draw floorplan geometry back onto the source image (verification overlay),
invert that mapping.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from app.models import NormalizedFloorplan, Opening, Point, Room, Wall

# Canonical working resolution: thresholds (wall thickness, speckle size) are
# expressed in pixels, so images are normalised to this long-side length first.
CANONICAL_LONG_SIDE = 2000
MIN_SHORT_SIDE = 800          # upscale tiny renders so thresholds stay comparable
DEFAULT_ASSUMED_WALL_M = 0.20  # median interior/exterior wall thickness assumption
SKEW_LIMIT_DEG = 15.0          # never "correct" more than this; likely not skew

ImageMeta = tuple[int, int, float]  # (orig_h, orig_w, canonical_factor)


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def load_raster(path: str | Path, dpi: int = 200) -> np.ndarray:
    """Read a raster blueprint (or the first page of a PDF) as an RGB array."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _load_pdf(path, dpi=dpi)

    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    rgb = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if rgb is None:
        # Fallback for formats OpenCV's decoder doesn't cover (e.g. some webp).
        from PIL import Image

        with Image.open(path) as im:
            rgb = np.array(im.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)


def _load_pdf(path: Path, dpi: int = 200) -> np.ndarray:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError(
            "PDF support needs PyMuPDF: pip install pymupdf"
        ) from exc

    with fitz.open(path) as doc:
        if doc.page_count == 0:
            raise ValueError("PDF has no pages")
        page = doc.load_page(0)
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return np.ascontiguousarray(img)


# ---------------------------------------------------------------------------
# 2. Preprocess
# ---------------------------------------------------------------------------
def preprocess(rgb: np.ndarray, deskew: bool = False) -> tuple[np.ndarray, ImageMeta]:
    """RGB -> binary ink mask (ink=255) at canonical scale.

    Returns (ink, (orig_h, orig_w, factor)) where canonical = orig * factor.

    `deskew` is opt-in: evaluation on CubiCasa5K showed automatic rotation
    *lowered* wall IoU (0.467 -> 0.381) because ground-truth annotations follow
    the drawing's own orientation, and Hough skew estimates get fooled by
    diagonal furniture/text. It also keeps pixels aligned with the source image,
    which the verification overlay needs.
    """
    orig_h, orig_w = rgb.shape[:2]

    long_side = max(orig_h, orig_w)
    if long_side > CANONICAL_LONG_SIDE:
        factor = CANONICAL_LONG_SIDE / long_side
    elif long_side < MIN_SHORT_SIDE:
        factor = MIN_SHORT_SIDE / long_side
    else:
        factor = 1.0

    if factor != 1.0:
        rgb = cv2.resize(
            rgb,
            (max(1, round(orig_w * factor)), max(1, round(orig_h * factor))),
            interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC,
        )

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Global OTSU keeps thin strokes intact (adaptive threshold erodes them,
    # which cost ~0.14 IoU in evaluation) — but only when the split looks sane.
    _, ink = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ratio = float((ink > 0).mean())
    if not (0.02 <= ratio <= 0.30):
        # Uneven scan lighting fooled OTSU; fall back to adaptive thresholding.
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        block = max(15, min(gray.shape) // 60)
        block = block + 1 if block % 2 == 0 else block
        ink = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 10
        )

    ink = _drop_speckle(ink)
    ink = _crop_dark_border(ink)
    if deskew:
        angle = estimate_skew(ink)
        if abs(angle) > 0.2:
            ink = _rotate(ink, -angle)
    return ink, (orig_h, orig_w, factor)


def _crop_dark_border(ink: np.ndarray) -> np.ndarray:
    """Images photographed/scanned against a dark background (or with a black
    frame) binarize to "frame = ink", which reads as one giant wall. When the
    border ring is mostly ink, keep only the largest white region (the paper)."""
    h, w = ink.shape
    r = max(2, int(0.02 * min(h, w)))
    ring = np.concatenate([
        ink[:r].ravel(), ink[-r:].ravel(), ink[:, :r].ravel(), ink[:, -r:].ravel()
    ])
    if float(ring.mean()) / 255.0 < 0.5:
        return ink

    background = (ink == 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(background, connectivity=8)
    if n <= 1:
        return ink
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x = int(stats[biggest, cv2.CC_STAT_LEFT])
    y = int(stats[biggest, cv2.CC_STAT_TOP])
    bw = int(stats[biggest, cv2.CC_STAT_WIDTH])
    bh = int(stats[biggest, cv2.CC_STAT_HEIGHT])

    out = ink.copy()
    out[:y] = 0
    out[y + bh:] = 0
    out[:, :x] = 0
    out[:, x + bw:] = 0
    return out


def _drop_speckle(ink: np.ndarray, min_area: int | None = None) -> np.ndarray:
    """Delete tiny components (scan noise, dust) that aren't strokes."""
    h, w = ink.shape
    if min_area is None:
        min_area = max(4, int(0.00001 * h * w))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def estimate_skew(ink: np.ndarray, max_lines: int = 400) -> float:
    """Median stroke angle (degrees). Plans are near-axis-aligned, so a small
    consistent offset is skew; large values are ignored as non-structural lines."""
    small = ink
    h, w = ink.shape
    if max(h, w) > 900:
        f = 900.0 / max(h, w)
        small = cv2.resize(ink, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)

    lines = cv2.HoughLinesP(small, 1, np.pi / 360, threshold=60,
                            minLineLength=max(30, max(small.shape) // 20), maxLineGap=8)
    if lines is None:
        return 0.0

    lines = np.asarray(lines).reshape(-1, 4)
    angles = []
    for x1, y1, x2, y2 in lines[:max_lines]:
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        angle = (angle + 90.0) % 90.0 - 45.0   # fold to [-45, 45)
        if abs(angle) <= 30.0:
            angles.append(angle)
    if len(angles) < 8:
        return 0.0

    skew = float(np.median(angles))
    if abs(skew) > SKEW_LIMIT_DEG:
        return 0.0
    return skew


def _rotate(mask: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = mask.shape
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)


# ---------------------------------------------------------------------------
# 3. Wall isolation (the Phase 1 core)
# ---------------------------------------------------------------------------
def isolate_walls(ink: np.ndarray) -> tuple[np.ndarray, float]:
    """Split thick strokes (walls) from thin ones (furniture, text, hatching).

    Returns (wall_mask, median_wall_thickness_px) at canonical scale.
    """
    h, w = ink.shape
    binary = (ink > 0).astype(np.uint8)
    dt = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    # Ridge pixels: local maxima of the distance transform, i.e. one value per
    # stroke whose value is that stroke's half-thickness.
    ridge_mask = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & (dt > 0.25)
    ridge = dt[ridge_mask]
    if ridge.size < 32:
        return np.zeros_like(ink), 0.0

    half_threshold = _wall_half_threshold(ridge)
    low_threshold = _medium_stroke_threshold(ridge, half_threshold)
    mode = _ridge_mode(ridge)
    # Low-resolution scans: walls are only a pixel or two thicker than the
    # line work (dimension lines, door arcs, stair treads), and the percentile
    # rule lands on the line work itself. Then walls are what is clearly
    # thicker than the commonest stroke, as long as that is a real share.
    if half_threshold <= mode + 0.25 and np.mean(ridge >= mode + 0.75) >= 0.08:
        low_threshold = max(low_threshold, mode - 0.25)
        half_threshold = mode + 0.75

    # Hysteresis: strokes above the wall cutoff are walls; medium strokes count
    # too when they connect to one. Interior walls are often a third as thick as
    # exterior walls and fall under the cutoff, but they always join a wall;
    # furniture and text are thinner than `low_threshold`. Medium strokes must
    # also be long straight runs, so door swings, stair treads and fixtures
    # that touch a wall stay out.
    sure = (dt >= half_threshold).astype(np.uint8)
    medium = (dt >= low_threshold).astype(np.uint8)
    run = max(9, int(round(8 * half_threshold)))
    straight = (cv2.morphologyEx(medium, cv2.MORPH_OPEN, np.ones((1, run), np.uint8))
                | cv2.morphologyEx(medium, cv2.MORPH_OPEN, np.ones((run, 1), np.uint8)))
    medium = (straight | sure).astype(np.uint8)
    n, labels = cv2.connectedComponents(medium, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[np.unique(labels[sure > 0])] = True
    keep[0] = False
    added = (keep[labels] & (sure == 0)).astype(np.uint8)

    # Grow each ridge back to its own full stroke width.
    def grow(mask, half):
        radius = max(1, int(math.ceil(half)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return cv2.dilate(mask, kernel) > 0

    wall = (binary > 0) & (grow(sure, half_threshold) | grow(added, low_threshold))

    # Bridge hairline gaps (anti-aliasing, scan breaks) without closing doorways.
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    wall = cv2.morphologyEx(wall.astype(np.uint8), cv2.MORPH_CLOSE, close_kernel)

    # Drop leftover blobs too small to be a wall run (text, fixtures).
    wall = _drop_speckle(wall.astype(np.uint8) * 255, min_area=max(500, int(0.00004 * h * w)))
    thickness = _median_thickness(wall, dt, half_threshold)
    return wall, thickness


def _wall_half_threshold(ridge: np.ndarray) -> float:
    """Half-thickness cutoff separating wall strokes from thin line work.

    Tuned against CubiCasa5K wall masks (scripts/eval_raster.py): half of the
    85th-percentile ridge thickness, floored at 1.5 px. A plain Otsu split on
    the same histogram was far worse (it keys off the dominant thin-stroke mode
    and drops entire interior walls), so this stays a fixed rule on purpose.
    """
    return float(max(1.5, 0.50 * np.percentile(ridge, 85)))


def _ridge_mode(ridge: np.ndarray) -> float:
    """Commonest half-thickness (0.5 px bins): the plan's line work."""
    bins = np.arange(0.0, float(ridge.max()) + 1.0, 0.5)
    if bins.size < 2:
        return float(np.median(ridge))
    hist, edges = np.histogram(ridge, bins=bins)
    return float(edges[int(np.argmax(hist))] + 0.25)


def _medium_stroke_threshold(ridge: np.ndarray, half_threshold: float) -> float:
    """Lower cutoff for the hysteresis step: clearly thicker than the dominant
    (thinnest common) stroke, which is text and furniture linework."""
    bins = np.arange(0.0, float(ridge.max()) + 1.0, 0.5)
    if bins.size < 2:
        return half_threshold
    hist, edges = np.histogram(ridge, bins=bins)
    mode = float(edges[int(np.argmax(hist))] + 0.25)
    return float(min(half_threshold, max(2.0, 1.75 * mode)))


def _median_thickness(wall: np.ndarray, dt: np.ndarray, fallback: float) -> float:
    """Median full wall thickness (2 x half-thickness) sampled on the wall mask."""
    samples = dt[(wall > 0) & (dt > 0)]
    if samples.size == 0:
        return fallback * 2.0
    return float(2.0 * np.median(samples))


# ---------------------------------------------------------------------------
# 4. Skeleton -> wall centreline segments
# ---------------------------------------------------------------------------
def mask_to_segments(
    wall: np.ndarray, min_len_px: float = 12.0, eps_px: float = 1.2
) -> tuple[list[tuple[tuple[float, float], tuple[float, float]]], np.ndarray]:
    """Vectorise a wall mask into straight centreline segments.

    Returns (segments, skeleton) in canonical pixel coordinates.
    """
    skeleton = _thin(wall)
    segments = _walk_skeleton(skeleton, min_len_px=min_len_px, eps_px=eps_px)
    return segments, skeleton


def _thin(mask: np.ndarray) -> np.ndarray:
    """Morphological skeleton (iterative erosion + subtraction) — no skimage.

    NOTE: subtraction must saturate (cv2.subtract), not use raw uint8 numpy
    arithmetic, or underflow wraps around and the "skeleton" stays full-width.
    """
    img = (mask > 0).astype(np.uint8) * 255
    skeleton = np.zeros_like(img)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while img.any():
        opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, element)
        skeleton = cv2.bitwise_or(skeleton, cv2.subtract(img, opened))
        img = cv2.erode(img, element)
    return skeleton


def _walk_skeleton(
    skeleton: np.ndarray, min_len_px: float, eps_px: float
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Turn skeleton pixels into polylines by walking 8-connected paths."""
    pixels = set(map(tuple, np.argwhere(skeleton > 0)))  # (row, col)
    if not pixels:
        return []

    def neighbours(p):
        y, x = p
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                q = (y + dy, x + dx)
                if q in pixels:
                    yield q

    degrees = {p: sum(1 for _ in neighbours(p)) for p in pixels}
    endpoints = [p for p, d in degrees.items() if d == 1]
    # Deterministic traversal: sorted endpoints first, then any leftovers (loops).
    queue = sorted(endpoints) + sorted(pixels - set(endpoints))
    visited: set[tuple[int, int]] = set()
    polylines: list[list[tuple[int, int]]] = []

    for start in queue:
        if start in visited:
            continue
        path = [start]
        visited.add(start)
        current = start
        while True:
            nxt = [q for q in neighbours(current) if q not in visited]
            if not nxt:
                break
            # Prefer the straightest continuation so polylines don't zigzag.
            if len(path) >= 2:
                py, px_ = path[-2]
                cy, cx = current
                dy, dx = cy - py, cx - px_
                nxt.sort(key=lambda q: -((q[0] - cy) * dy + (q[1] - cx) * dx))
            current = nxt[0]
            visited.add(current)
            path.append(current)
            if degrees.get(current, 0) >= 3:
                break  # stop at junctions; the other branches start on their own

        if len(path) < 3:
            continue
        pts = np.array([(x, y) for y, x in path], dtype=np.float32)  # (x, y)
        length = float(np.sum(np.hypot(*(np.diff(pts, axis=0).T))))
        if length < min_len_px:
            continue
        simplified = cv2.approxPolyDP(pts.reshape(-1, 1, 2), eps_px, closed=False)
        ring = simplified.reshape(-1, 2)
        for a, b in zip(ring[:-1], ring[1:]):
            if np.hypot(*(b - a)) < 1e-6:
                continue
            polylines.append([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))])

    return polylines


# ---------------------------------------------------------------------------
# 4b. Straight-run wall extraction (preferred over the skeleton walk)
# ---------------------------------------------------------------------------
# A wall segment in canonical pixels: ((x0, y0), (x1, y1), thickness_px).
WallSeg = tuple[tuple[float, float], tuple[float, float], float]


def ridge_thickness(wall: np.ndarray) -> float:
    """Typical full wall thickness in px: 2 x distance-transform on the ridge.

    The mean distance over *all* wall pixels is ~1/4 of the thickness (pixels
    near the edge dominate), which made the scale estimate ~2x too coarse; the
    ridge (local maxima) is where the distance equals half the thickness.
    """
    binary = (wall > 0).astype(np.uint8)
    if not binary.any():
        return 0.0
    dt = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    ridge = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & (dt >= 1.0)
    samples = dt[ridge]
    if samples.size == 0:
        return float(2.0 * dt.max())
    return float(2.0 * np.median(samples))


def vectorize_walls(wall: np.ndarray, thickness_px: float | None = None,
                    solid: bool = False) -> list[WallSeg]:
    """Wall mask -> straight wall segments with their own thickness.

    Plans are overwhelmingly axis-aligned, so horizontal and vertical runs are
    pulled out with long morphological openings: each run becomes one exact
    rectangle (ends at the drawn wall ends, centre line in the middle of the
    stroke, thickness measured). That is what makes door/window gaps measurable
    and the 3D walls meet cleanly. Whatever is left (diagonal or curved walls)
    goes through the skeleton walk.

    ``solid``: the mask comes from a trained model, so all of it is wall. Then
    short thick pieces (piers between windows) and thick slanted walls are kept
    too; in plain ink those are more often chimneys, fixtures and symbols.
    """
    binary = (wall > 0).astype(np.uint8)
    if not binary.any():
        return []
    t = thickness_px or ridge_thickness(binary)
    t = max(2.0, float(t))
    run = max(9, int(round(2.5 * t)))

    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((1, run), np.uint8))
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((run, 1), np.uint8))

    segments: list[WallSeg] = []
    segments += _runs(horizontal, t, run, binary)
    segments += [((a[1], a[0]), (b[1], b[0]), th)
                 for a, b, th in _runs(vertical.T, t, run, binary.T)]
    segments = _merge_collinear(segments, t)

    # Leftovers: diagonal walls, short piers between openings.
    covered = cv2.dilate(cv2.bitwise_or(horizontal, vertical), np.ones((5, 5), np.uint8))
    residual = cv2.bitwise_and(binary, cv2.bitwise_not(covered * 255) // 255)
    residual = cv2.morphologyEx(residual, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(residual, connectivity=8)
    for label in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[label])
        long_side, short_side = max(bw, bh), min(bw, bh)
        # Short piers (wall between an opening and a corner) are judged by
        # their own thickness, which can be far below the typical wall.
        if area < 0.5 * t * t or long_side < max(6, 1.5 * short_side):
            continue
        if area >= 0.7 * bw * bh:
            # Axis-aligned stub: one bar along its bounding box.
            if bw >= bh:
                segments.append(((x, y + bh / 2.0), (x + bw, y + bh / 2.0), float(bh)))
            else:
                segments.append(((x + bw / 2.0, y), (x + bw / 2.0, y + bh), float(bw)))
            continue
        component = (labels == label).astype(np.uint8) * 255
        local_t = ridge_thickness(component) or t
        for a, b in _walk_skeleton(_thin(component), min_len_px=max(12.0, 2 * t), eps_px=1.5):
            segments.append((a, b, local_t))
    # Filled blobs (hatched chimneys, fixtures, solid symbols) come out as
    # short bars far thicker than any wall run: not walls.
    lines = [(a, b, th) for a, b, th in segments
             if not (th > 2.0 * t and math.hypot(b[0] - a[0], b[1] - a[1]) < 3.0 * th)]
    return _recover(binary, lines, t) if solid else lines


RECOVER_ROUNDS = 6


def _paint(shape, segments) -> np.ndarray:
    """The segments as solid bars, 0/1."""
    out = np.zeros(shape, np.uint8)
    for a, b, th in segments:
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        n = float(np.hypot(*d))
        if n < 1e-6:
            continue
        # fillPoly paints pixel centres and the edge itself: half a pixel in, all round.
        along, side = d / n / 2, np.array([-d[1], d[0]]) / n * max(th - 1, 0) / 2
        a, b = a - 0.5 + along, b - 0.5 - along
        cv2.fillPoly(out, [np.round([a + side, b + side, b - side, a - side]).astype(np.int32)], 1)
    return out


def _largest_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Largest axis-aligned rectangle of ones: (x, y, w, h). Done at a reduced size."""
    f = min(1.0, 160 / max(mask.shape))
    small = mask if f == 1.0 else (cv2.resize(mask, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) > 0)
    heights = np.zeros(small.shape[1] + 1, int)
    best = (0, 0, 0, 0, 0)
    for y, row in enumerate(np.asarray(small, bool)):
        heights[:-1] = np.where(row, heights[:-1] + 1, 0)
        stack: list[int] = []
        for x, height in enumerate(heights):
            while stack and heights[stack[-1]] >= height:
                top = heights[stack.pop()]
                left = stack[-1] + 1 if stack else 0
                if top * (x - left) > best[0]:
                    best = (int(top * (x - left)), left, y - top + 1, x - left, int(top))
            stack.append(x)
    return tuple(int(round(v / f)) for v in best[1:])


def _recover(binary: np.ndarray, segments: list[WallSeg], t: float) -> list[WallSeg]:
    """Add wall for the parts of the mask that no segment covers."""
    grown = np.ones((5, 5), np.uint8)
    least = 0.7 * t * t
    boxes: list[tuple[float, float, float, float]] = []      # axis-aligned: their direction is settled last
    slanted: list[WallSeg] = []
    left = binary & (1 - cv2.dilate(_paint(binary.shape, segments), grown))
    kernel = max(3, int(round(0.35 * t)))
    for _ in range(RECOVER_ROUNDS):
        left = cv2.morphologyEx(left, cv2.MORPH_OPEN, np.ones((kernel, kernel), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(left, connectivity=4)
        found = np.zeros_like(left)
        any_new = False
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < least:
                continue
            part = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
            contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            (cx, cy), (rw, rh), angle = cv2.minAreaRect(max(contours, key=cv2.contourArea))
            long, short = max(rw, rh) + 1, min(rw, rh) + 1
            if rh > rw:
                angle += 90
            off_axis = abs((angle + 45) % 90 - 45)
            any_new = True
            if area >= 0.7 * w * h:
                box = (x, y, w, h)
            elif long > 2 * short and off_axis > 2 and area >= 0.7 * long * short:
                u = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))]) * long / 2
                c = np.array([x + cx + 0.5, y + cy + 0.5])
                slanted.append((tuple(map(float, c - u)), tuple(map(float, c + u)), float(area / long)))
                found |= _paint(found.shape, slanted[-1:])
                continue
            else:                       # an L, a T, a bend: its biggest straight piece first
                bx, by, bw, bh = _largest_box(part)
                box = (x + bx, y + by, bw, bh)
                if bw * bh < max(least, 0.2 * area):
                    found[y:y + h, x:x + w] |= part
                    for a, b in _walk_skeleton(_thin(part * 255), min_len_px=max(12.0, 1.5 * t), eps_px=2.0):
                        slanted.append(((a[0] + x, a[1] + y), (b[0] + x, b[1] + y), ridge_thickness(part * 255) or t))
                    continue
            boxes.append(tuple(map(float, box)))
            found[box[1]:box[1] + box[3], box[0]:box[0] + box[2]] = 1
        if not any_new:
            break
        left &= 1 - cv2.dilate(found, grown)

    # A pier is often as wide as it is long. It runs the way its wall runs: with the
    # other pieces on its line.
    flat = [(min(a[0], b[0]), max(a[0], b[0]), a[1], th) for a, b, th in segments if abs(a[1] - b[1]) < 1e-6]
    tall = [(min(a[1], b[1]), max(a[1], b[1]), a[0], th) for a, b, th in segments if abs(a[0] - b[0]) < 1e-6]

    def company(line: float, th: float, runs, same) -> float:
        total = sum(hi - lo for lo, hi, c, q in runs if abs(c - line) < 0.35 * max(th, q) and 0.4 < q / th < 2.5)
        return total + sum(size for c, q, size in same if abs(c - line) < 0.25 * th and 0.7 < q / th < 1.4)

    out = list(segments) + slanted
    for x, y, w, h in boxes:
        others = [o for o in boxes if o != (x, y, w, h)]
        if max(w, h) < 2.2 * min(w, h):
            across = company(y + h / 2, h, flat, [(o[1] + o[3] / 2, o[3], o[2]) for o in others])
            down = company(x + w / 2, w, tall, [(o[0] + o[2] / 2, o[2], o[3]) for o in others])
            lies = across > down if across != down else w >= h
        else:
            lies = w >= h
        out.append(((x, y + h / 2), (x + w, y + h / 2), h) if lies else ((x + w / 2, y), (x + w / 2, y + h), w))
    return out


def _bars(sub: np.ndarray, tol: float):
    """Follow each bar of a component along its length: (columns, centres) of every one.
    Two walls side by side, joined at an end, are two bars."""
    edges = np.diff(np.pad(sub.astype(np.int8), ((1, 1), (0, 0))), axis=0)
    cols, starts = np.nonzero(edges.T == 1)
    _, ends = np.nonzero(edges.T == -1)
    centres = (starts + ends) / 2.0
    live: list[list] = []
    done: list[list] = []
    for col, centre in zip(cols.tolist(), centres.tolist()):
        for bar in [b for b in live if col - b[0][-1] > 2]:
            live.remove(bar)
            done.append(bar)
        near = [b for b in live if b[0][-1] < col and abs(b[2] - centre) <= tol]
        if near:
            bar = min(near, key=lambda b: abs(b[2] - centre))
            bar[0].append(col)
            bar[1].append(centre)
            if len(bar[1]) % 16 == 0 or len(bar[1]) < 16:
                bar[2] = float(np.median(bar[1]))
        else:
            live.append([[col], [centre], centre])
    return [(np.array(c), np.array(m)) for c, m, _ in done + live]


def _runs(mask: np.ndarray, t: float, min_len: int, source: np.ndarray) -> list[WallSeg]:
    """Horizontal bars of `mask`: one segment per straight run of a component.

    Position comes from `mask` (the opened, run-only image); thickness and
    centre line are re-measured on `source` (the full wall mask), because the
    opening can shave a short wall down to a sliver.
    """
    out: list[WallSeg] = []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for label in range(1, n):
        x, y, bw, bh, _area = (int(v) for v in stats[label])
        if bw < min_len:
            continue
        # Split where the centre line steps (two bars joined end to end).
        for group, centres in _bars(labels[y:y + bh, x:x + bw] == label, max(2.0, t / 2.0)):
            if group[-1] - group[0] + 1 < min_len:
                continue
            yc = y + float(np.median(centres))
            thickness, yc = _measure_across(source, x + group, yc, t)
            out.append(((float(x + group[0]), yc), (float(x + group[-1] + 1), yc), thickness))
    return out


def _measure_across(source: np.ndarray, columns: np.ndarray, yc: float,
                    t: float) -> tuple[float, float]:
    """Median stroke thickness and centre across a horizontal run, measured on
    the full mask: the contiguous ink through the centre row in each column."""
    h = source.shape[0]
    row = int(min(h - 1, max(0, round(yc - 0.5))))
    reach = int(math.ceil(2 * t)) + 2
    thick, centres = [], []
    for col in columns[:: max(1, columns.size // 64)]:
        column = source[max(0, row - reach): min(h, row + reach + 1), col]
        offset = row - max(0, row - reach)
        if offset >= column.size or not column[offset]:
            continue
        top = offset
        while top > 0 and column[top - 1]:
            top -= 1
        bottom = offset
        while bottom < column.size - 1 and column[bottom + 1]:
            bottom += 1
        thick.append(bottom - top + 1)
        centres.append(max(0, row - reach) + (top + bottom + 1) / 2.0)
    if not thick:
        return 1.0, yc
    return float(np.median(thick)), float(np.median(centres))


def _merge_collinear(segments: list[WallSeg], t: float) -> list[WallSeg]:
    """Join axis-aligned bars on the same line separated by a hairline break."""
    horizontal = [s for s in segments if abs(s[0][1] - s[1][1]) < 1e-6]
    vertical = [s for s in segments if abs(s[0][0] - s[1][0]) < 1e-6 and s not in horizontal]
    other = [s for s in segments if s not in horizontal and s not in vertical]
    max_break = max(2.0, 0.3 * t)

    def merge(items, along, across):
        items = sorted(items, key=lambda s: (round(s[0][across] / max(1.0, t / 2)), s[0][along]))
        out: list[list] = []
        for a, b, th in items:
            lo, hi = sorted((a[along], b[along]))
            c = a[across]
            for seg in out:
                if (abs(seg[2] - c) <= max(2.0, t / 2) and lo - seg[1] <= max_break
                        and hi >= seg[0] and abs(seg[3] - th) <= max(2.0, 0.5 * max(seg[3], th))):
                    seg[1] = max(seg[1], hi)
                    seg[0] = min(seg[0], lo)
                    break
            else:
                out.append([lo, hi, c, th])
        result = []
        for lo, hi, c, th in out:
            if along == 0:
                result.append(((lo, c), (hi, c), th))
            else:
                result.append(((c, lo), (c, hi), th))
        return result

    return merge(horizontal, 0, 1) + merge(vertical, 1, 0) + other


# ---------------------------------------------------------------------------
# 4c. Openings: classify wall gaps as doors or windows
# ---------------------------------------------------------------------------
MIN_OPENING_M = 0.45
MAX_OPENING_M = 3.0


def detect_openings(ink: np.ndarray, segments: list[WallSeg], ppm_canon: float,
                    wall: np.ndarray | None = None):
    """Gaps between facing wall ends -> [(kind, a, b, confidence, thickness_px)].

    Plans draw a window as thin parallel lines (glass/frame) spanning the gap,
    and a door as an empty gap with a thin leaf and swing arc *beside* it. So:
    at least two thin lines running the full gap = window, otherwise door.

    A gap only counts when it looks like a hole in *one* wall: the two ends are
    on the same centre line, the walls on either side have a similar
    thickness, and the gap itself is not filled with wall (`wall` mask).
    """
    from app.parsers.openings import find_wall_gaps

    if not segments or ppm_canon <= 0:
        return []
    lines = [(a, b) for a, b, _ in segments]
    typical = _length_weighted_median(segments) or 4.0
    gaps = find_wall_gaps(lines, MIN_OPENING_M * ppm_canon, MAX_OPENING_M * ppm_canon,
                          merge_distance=0.0, max_offset=max(2.0, 0.6 * typical))
    found = []
    for gap in gaps:
        sides = _gap_sides(gap, segments)
        if len(sides) == 2:
            (t1, l1), (t2, l2) = sides
            # A door/window sits in one wall: both jambs about equally thick.
            if max(t1, t2) > 2.0 * max(1.0, min(t1, t2)) + 1.0:
                continue
            # Both jambs must be real wall, not a fixture stub.
            if min(l1, l2) < max(3.0, 0.15 * ppm_canon):
                continue
            thickness = (t1 + t2) / 2.0
        else:
            thickness = typical
        if wall is not None and _gap_blocked(wall, gap):
            continue
        kind, confidence = _classify_gap(ink, gap, thickness)
        found.append((kind, gap.start, gap.end, confidence, thickness))
    return found


def _gap_sides(gap, segments: list[WallSeg]) -> list[tuple[float, float]]:
    """(thickness, length) of the walls whose ends bound the gap."""
    sides = []
    for p in (gap.start, gap.end):
        for a, b, th in segments:
            if any(math.hypot(e[0] - p[0], e[1] - p[1]) < 1.0 for e in (a, b)):
                sides.append((float(th), math.hypot(b[0] - a[0], b[1] - a[1])))
                break
    return sides


def _gap_blocked(wall: np.ndarray, gap) -> bool:
    """True when wall ink covers much of the gap's centre line (the 'gap' runs
    along or through another wall, so it is not a hole in this one)."""
    h, w = wall.shape
    (ax, ay), (bx, by) = gap.start, gap.end
    length = math.hypot(bx - ax, by - ay)
    if length < 1:
        return False
    k = np.linspace(0.15, 0.85, max(8, int(length)))
    xs = np.clip(np.round(ax + (bx - ax) * k).astype(int), 0, w - 1)
    ys = np.clip(np.round(ay + (by - ay) * k).astype(int), 0, h - 1)
    return float((wall[ys, xs] > 0).mean()) > 0.25


def _classify_gap(ink: np.ndarray, gap, thickness: float) -> tuple[str, float]:
    h, w = ink.shape
    (ax, ay), (bx, by) = gap.start, gap.end
    length = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / length, (by - ay) / length
    nx, ny = -uy, ux
    half = thickness / 2.0 + 2.0
    # Sample a (across x along) grid over the gap, skipping the jambs.
    along = np.linspace(0.1 * length, 0.9 * length, max(8, int(0.8 * length)))
    across = np.arange(-half, half + 0.5, 1.0)
    xs = ax + ux * along[None, :] + nx * across[:, None]
    ys = ay + uy * along[None, :] + ny * across[:, None]
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    xi = np.clip(np.round(xs).astype(int), 0, w - 1)
    yi = np.clip(np.round(ys).astype(int), 0, h - 1)
    filled = (ink[yi, xi] > 0) & inside
    coverage = filled.mean(axis=1)            # per across-offset: share of the gap inked
    spanning = coverage >= 0.7
    # Count separate lines (runs of spanning rows).
    line_count = int(np.sum(spanning[1:] & ~spanning[:-1]) + (1 if spanning[0] else 0))
    if line_count >= 2:
        return "window", 0.8
    return "door", 0.7


DOOR_ARC_MIN_M = 0.55
DOOR_ARC_MAX_M = 1.3


def detect_door_arcs(ink: np.ndarray, wall: np.ndarray, ppm_canon: float):
    """Doors drawn as a swing arc where the wall line runs on across the
    doorway, so there is no gap to find.

    Curved pieces of non-wall line work are fitted with a circle. A door swing
    is a circle about a door wide, centred on a wall (the hinge), sweeping a
    good part of a quarter turn. The doorway is the axis direction from the
    hinge, towards the arc, along which the wall carries on past the arc's end
    (the open leaf, the other candidate, stops at its tip).

    Returns [(hinge, doorway_end, confidence, radius_px)].
    """
    if ppm_canon <= 0 or not wall.any():
        return []
    r_lo, r_hi = DOOR_ARC_MIN_M * ppm_canon, DOOR_ARC_MAX_M * ppm_canon
    if r_hi < 8:
        return []
    wall_bin = (wall > 0).astype(np.uint8)
    wall_near = cv2.dilate(wall_bin, np.ones((3, 3), np.uint8))
    wall_strip = cv2.dilate(wall_bin, np.ones((7, 7), np.uint8))  # jambs need not line up exactly
    line_work = ((ink > 0) & (wall_near == 0)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(line_work, connectivity=8)
    h, w = ink.shape
    found = []
    for label in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[label])
        if max(bw, bh) < 0.25 * r_lo or max(bw, bh) > 1.6 * r_hi or area < 8:
            continue
        ys, xs = np.nonzero(labels[y:y + bh, x:x + bw] == label)
        px, py = xs + x + 0.5, ys + y + 0.5
        circle = _fit_circle_robust(px, py, r_lo, r_hi)
        if circle is None:
            continue
        cx, cy, r = circle
        # Only the arc's own pixels (the leaf may be attached to it).
        inlier = np.abs(np.hypot(px - cx, py - cy) - r) <= max(1.5, 0.08 * r)
        if inlier.mean() < 0.45 or inlier.sum() < 0.5 * r:
            continue
        px, py = px[inlier], py[inlier]
        angles = np.arctan2(py - cy, px - cx)
        mean_angle = math.atan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))
        spread = np.degrees(np.abs(np.angle(np.exp(1j * (angles - mean_angle)))))
        sweep = 2.0 * float(np.percentile(spread, 95))
        if sweep < 30 or sweep > 120:
            continue
        # Really curved: a short straight stroke also fits a big circle.
        coords = np.column_stack([px - px.mean(), py - py.mean()])
        thinness = np.linalg.svd(coords, compute_uv=False)
        if thinness[1] < 0.06 * r * math.sqrt(px.size):
            continue
        # The hinge sits on a wall.
        hx, hy = int(round(cx)), int(round(cy))
        y0, y1, x0, x1 = max(0, hy - 3), min(h, hy + 4), max(0, hx - 3), min(w, hx + 4)
        if y0 >= y1 or x0 >= x1 or not wall_near[y0:y1, x0:x1].any():
            continue
        # Quadrant the swing occupies, then pick doorway vs leaf.
        sx = 1.0 if math.cos(mean_angle) >= 0 else -1.0
        sy = 1.0 if math.sin(mean_angle) >= 0 else -1.0
        options = []
        for ux, uy in ((sx, 0.0), (0.0, sy)):
            end = (cx + ux * r, cy + uy * r)
            # Past the doorway's far end the wall carries on (or the far jamb
            # starts); past the open leaf's tip there is nothing. Behind the
            # hinge the wall usually carries on too, but at a corner both
            # directions have wall there, so it only breaks ties.
            beyond = _wall_cover(wall_strip, (end[0] - ux * 0.05 * r, end[1] - uy * 0.05 * r),
                                 (end[0] + ux * 0.6 * r, end[1] + uy * 0.6 * r), h, w)
            behind = _wall_cover(wall_strip, (cx - ux * 0.35 * r, cy - uy * 0.35 * r),
                                 (cx - ux * 0.9 * r, cy - uy * 0.9 * r), h, w)
            options.append((beyond, behind, end))
        options.sort(key=lambda o: (-o[0], -o[1]))
        (beyond, behind, end), (beyond2, behind2, end2) = options
        confidence = 0.7
        if beyond - beyond2 < 0.2:
            # No clear far jamb: fall back on the wall behind the hinge, and
            # say the direction is a guess.
            if behind2 > behind:
                end = end2
            confidence = 0.7 if abs(behind - behind2) >= 0.4 else 0.5
        found.append(((cx, cy), end, confidence, float(r)))
    return _dedupe_arcs(found)


def _fit_circle(x: np.ndarray, y: np.ndarray, min_points: int = 6):
    """Least-squares (Kasa) circle through points -> (cx, cy, r) or None."""
    if x.size < min_points:
        return None
    A = np.column_stack([x, y, np.ones_like(x)])
    rhs = x * x + y * y
    try:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = sol[0] / 2.0, sol[1] / 2.0
    r2 = sol[2] + cx * cx + cy * cy
    if r2 <= 0:
        return None
    return float(cx), float(cy), float(math.sqrt(r2))


def _fit_circle_robust(x: np.ndarray, y: np.ndarray, r_lo: float, r_hi: float):
    """RANSAC circle of radius r_lo..r_hi through most points, then refined on
    its inliers. Tolerates a straight leaf joined to the arc."""
    if x.size < 6:
        return None
    rng = np.random.default_rng(0)
    best, best_count = None, 0
    for _ in range(150):
        i = rng.choice(x.size, 3, replace=False)
        circle = _fit_circle(x[i], y[i], 3)
        if circle is None or not (r_lo <= circle[2] <= r_hi):
            continue
        cx, cy, r = circle
        count = int(np.sum(np.abs(np.hypot(x - cx, y - cy) - r) <= max(1.5, 0.08 * r)))
        if count > best_count:
            best, best_count = circle, count
    if best is None:
        return None
    cx, cy, r = best
    inlier = np.abs(np.hypot(x - cx, y - cy) - r) <= max(1.5, 0.08 * r)
    refined = _fit_circle(x[inlier], y[inlier]) if inlier.sum() >= 6 else None
    return refined if refined is not None and r_lo <= refined[2] <= r_hi else best


def _dedupe_arcs(found):
    """One door per hinge (an arc broken in two pieces fits twice)."""
    out = []
    for item in sorted(found, key=lambda f: -f[3]):
        (hx, hy), _, _, r = item
        if any(math.hypot(hx - o[0][0], hy - o[0][1]) < 0.3 * r for o in out):
            continue
        out.append(item)
    return out


def _wall_cover(mask: np.ndarray, a, b, h: int, w: int) -> float:
    k = np.linspace(0.1, 0.9, 16)
    xs = np.clip(np.round(a[0] + (b[0] - a[0]) * k).astype(int), 0, w - 1)
    ys = np.clip(np.round(a[1] + (b[1] - a[1]) * k).astype(int), 0, h - 1)
    return float((mask[ys, xs] > 0).mean())


# ---------------------------------------------------------------------------
# 5. Rooms (enclosed background regions)
# ---------------------------------------------------------------------------
def barrier_mask(shape, wall: np.ndarray, segments: list[WallSeg], closers) -> np.ndarray:
    """Walls + the vectorised wall rectangles + a line across every opening.

    Rooms are the white regions this encloses: furniture and text no longer
    split rooms (they are not in it), and doorways no longer merge them.
    """
    barrier = (wall > 0).astype(np.uint8) * 255
    for a, b, th in list(segments) + list(closers):
        cv2.line(barrier, (int(round(a[0])), int(round(a[1]))),
                 (int(round(b[0])), int(round(b[1]))), 255, max(1, int(round(th))))
    return barrier


def extract_rooms(ink: np.ndarray, min_area_px: int | None = None) -> list[np.ndarray]:
    """Room candidates = background components not touching the image border.

    Fills the role of the Shapely `polygonize` step for Phase 1: doorways that
    are open merge adjacent rooms, and furniture outlines inside a room come
    back as holes (dropped here). Phase 3 refines this with OCR labels and
    explicit door-gap detection.
    """
    h, w = ink.shape
    if min_area_px is None:
        min_area_px = max(400, int(0.0002 * h * w))

    background = (ink == 0).astype(np.uint8)
    n, labels = cv2.connectedComponents(background, connectivity=4)

    border_labels = np.unique(np.concatenate([
        labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]
    ]))
    enclosed = np.isin(labels, border_labels) == False  # noqa: E712
    enclosed &= background > 0

    contours, hierarchy = cv2.findContours(
        enclosed.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return []

    rooms = []
    for i, contour in enumerate(contours):
        if hierarchy[0][i][3] != -1:       # child contour = hole (furniture, etc.)
            continue
        if cv2.contourArea(contour) < min_area_px:
            continue
        ring = cv2.approxPolyDP(contour, 2.0, closed=True).reshape(-1, 2)
        if len(ring) >= 3:
            rooms.append(ring.astype(np.float32))
    return rooms


# ---------------------------------------------------------------------------
# 6. Assembly
# ---------------------------------------------------------------------------
def parse_raster(
    path: str | Path,
    pixels_per_meter: float | None = None,
    assumed_wall_m: float = DEFAULT_ASSUMED_WALL_M,
    dpi: int = 200,
    deskew: bool = False,
    extract_room_geometry: bool = True,
    min_room_area_m2: float = 1.0,
) -> NormalizedFloorplan:
    """Raster blueprint -> NormalizedFloorplan in metres (y-up).

    Walls are straight runs with their measured thickness; doors and windows are
    the gaps between facing wall ends (window = thin glazing lines across the
    gap); rooms are the regions enclosed by walls *and* openings.
    """
    from app.parsers.openings import nearest_wall_index

    rgb = load_raster(path, dpi=dpi)
    ink, (orig_h, orig_w, factor) = preprocess(rgb, deskew=deskew)

    wall_mask, _ = isolate_walls(ink)
    if not wall_mask.any():
        raise ValueError("No walls detected — is this a floor plan?")

    thickness_canon = ridge_thickness(wall_mask)
    segments = vectorize_walls(wall_mask, thickness_canon)
    if not segments:
        raise ValueError("Walls detected but no centrelines could be extracted.")

    warnings: list[str] = []
    scale_factor = 1.0 / factor  # canonical px -> original px

    # --- scale ------------------------------------------------------------
    ppm = pixels_per_meter
    if ppm is None:
        typical = _length_weighted_median(segments) or thickness_canon
        thickness_orig = typical * scale_factor
        ppm = thickness_orig / assumed_wall_m if thickness_orig > 0 else 50.0
        ppm = float(min(max(ppm, 5.0), 1000.0))
        warnings.append(
            f"Scale uncalibrated: estimated {ppm:.1f} px/m from median wall thickness "
            f"(assumed {assumed_wall_m:.2f} m). Provide pixels_per_meter to override."
        )
    elif ppm <= 0:
        raise ValueError("pixels_per_meter must be positive")
    ppm_canon = ppm * factor  # canonical px per metre

    def to_plan(x_can: float, y_can: float) -> tuple[float, float]:
        x_px = x_can * scale_factor
        y_px = y_can * scale_factor
        return (x_px / ppm, (orig_h - y_px) / ppm)

    walls = []
    for a, b, th in segments:
        ax, ay = to_plan(*a)
        bx, by = to_plan(*b)
        walls.append(Wall(start=Point(x=ax, y=ay), end=Point(x=bx, y=by),
                          thickness_m=round(th / ppm_canon, 3)))

    # --- doors / windows ----------------------------------------------------
    openings: list[Opening] = []
    closers = []
    # Window glazing is drawn in hairlines that binarisation (OTSU) often loses
    # on blurred/JPEG scans, so gaps are read from the greyscale image.
    line_ink = ink if deskew else _faint_ink(rgb, ink.shape)
    for kind, a, b, confidence, th in detect_openings(line_ink, segments, ppm_canon, wall_mask):
        ax, ay = to_plan(*a)
        bx, by = to_plan(*b)
        openings.append(Opening(
            kind=kind, start=Point(x=ax, y=ay), end=Point(x=bx, y=by),
            width_m=round(math.hypot(bx - ax, by - ay), 3),
            wall_index=nearest_wall_index(walls, (ax, ay), (bx, by), 0.5),
            confidence=confidence,
        ))
        closers.append((a, b, th))

    # Doors drawn only as a swing arc (the wall line runs across the doorway).
    typical_px = _length_weighted_median(segments) or thickness_canon
    arc_doors = 0
    for a, b, confidence, _r in detect_door_arcs(ink, wall_mask, ppm_canon):
        mid = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        width = math.hypot(b[0] - a[0], b[1] - a[1])
        if any(math.hypot(mid[0] - (c[0][0] + c[1][0]) / 2.0, mid[1] - (c[0][1] + c[1][1]) / 2.0)
               < 0.6 * width for c in closers):
            continue  # already found as a wall gap
        ax, ay = to_plan(*a)
        bx, by = to_plan(*b)
        openings.append(Opening(
            kind="door", start=Point(x=ax, y=ay), end=Point(x=bx, y=by),
            width_m=round(math.hypot(bx - ax, by - ay), 3),
            wall_index=nearest_wall_index(walls, (ax, ay), (bx, by), 0.5),
            confidence=confidence,
        ))
        closers.append((a, b, typical_px))
        arc_doors += 1
    if arc_doors:
        warnings.append(f"{arc_doors} doors found from their swing arcs only (no gap in the wall line).")

    # --- rooms ----------------------------------------------------------------
    rooms: list[Room] = []
    if extract_room_geometry:
        barrier = barrier_mask(ink.shape, wall_mask, segments, closers)
        rings = extract_rooms(barrier)
        if not rings:
            # Walls do not close (a gap wider than any opening): fall back to
            # the raw drawing, where door leaves and furniture may still close it.
            rings = extract_rooms(ink)
            if rings:
                warnings.append("Walls do not enclose the rooms; rooms traced from the raw drawing.")
        dropped = 0
        for i, ring in enumerate(rings):
            pts = []
            for x, y in ring:
                px, py = to_plan(float(x), float(y))
                pts.append(Point(x=px, y=py))
            area_m2 = _polygon_area_m2(pts)
            if area_m2 <= 0:
                continue
            # Text counters, furniture loops and hatching cells enclose a few
            # m² at most; real rooms are much larger.
            if area_m2 < min_room_area_m2:
                dropped += 1
                continue
            rooms.append(Room(
                id=f"room_{len(rooms)}", label=None, polygon=pts,
                area_m2=round(area_m2, 3), inferred=True,
            ))
        if dropped:
            warnings.append(
                f"Dropped {dropped} enclosed regions smaller than "
                f"{min_room_area_m2:.1f} m² (closets, shafts, drawing artefacts)."
            )
        if not rooms:
            warnings.append("No enclosed room regions found (open plan or doorways everywhere).")

    # Terrace edges, canopy beams, site lines: walls facing no room, and
    # openings away from every room, are not part of the building.
    from app.models import NormalizedFloorplan as _FP
    from app.parsers.outside import drop_outside_structure
    _probe = _FP(source_format="raster", bounds=(0, 0, 0, 0), walls=walls, rooms=rooms,
                 openings=openings)
    _walls_out, _walls_cut, _openings_out = drop_outside_structure(_probe)
    # Clean corners (log-corner overhangs, overshoot) and doors across walls.
    from app.parsers.corners import tidy as _tidy_corners
    warnings.extend(_tidy_corners(_probe))
    walls, openings = _probe.walls, _probe.openings
    if _walls_out or _walls_cut or _openings_out:
        warnings.append(
            f"Outside the rooms (terrace, canopy or site lines): dropped {_walls_out} walls, "
            f"trimmed {_walls_cut} and dropped {_openings_out} doors/windows."
        )

    from app.cv.stairs import detect_stairs, stairs_to_plan
    stairs = stairs_to_plan(detect_stairs(ink, ppm_canon), to_plan, ppm_canon, rooms)
    if stairs:
        warnings.append(f"{len(stairs)} stair(s) found from their treads.")

    # Wet rooms from their fixtures (toilet bowls, basins, bathtubs).
    from app.cv.fixtures import detect_fixtures, fixtures_to_plan, label_wet_rooms
    found_fixtures = detect_fixtures(ink, ppm_canon)
    wet = label_wet_rooms(rooms, found_fixtures, to_plan)
    fixtures = fixtures_to_plan(found_fixtures, to_plan, rooms)
    if wet:
        warnings.append("Rooms named from their fixtures: " + ", ".join(
            f"{rid} = {name}" for rid, name in wet.items()) + ".")

    xs = [p.x for w_ in walls for p in (w_.start, w_.end)]
    ys = [p.y for w_ in walls for p in (w_.start, w_.end)]
    for room in rooms:
        xs += [p.x for p in room.polygon]
        ys += [p.y for p in room.polygon]
    if not xs:
        raise ValueError("Floor plan produced no geometry.")

    doors = sum(1 for o in openings if o.kind == "door")
    warnings.insert(0, (
        f"Raster plan (OpenCV): {len(walls)} walls, {len(rooms)} rooms, {doors} doors, "
        f"{len(openings) - doors} windows. Openings are wall gaps: thin lines across "
        "the gap = window, empty gap = door."
    ))
    plan = NormalizedFloorplan(
        source_format="raster",
        units="m",
        bounds=(min(xs), min(ys), max(xs), max(ys)),
        walls=walls,
        rooms=rooms,
        openings=openings,
        stairs=stairs,
        fixtures=fixtures,
        pixels_per_meter=ppm,
        warnings=warnings,
    )
    # Built-in wardrobes: rows of cabinet cells against a wall.
    if not deskew:
        from app.cv.cabinets import detect_cabinets
        plan.cabinets = detect_cabinets(rgb, plan, ppm)
        if plan.cabinets:
            plan.warnings.append(
                f"{len(plan.cabinets)} built-in wardrobe(s) found from their cabinet cells "
                "(shown full height in 3D; assumed 2.1 m).")
    return plan


def _faint_ink(rgb: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Ink mask at canonical size that keeps light/blurred hairlines: any pixel
    noticeably darker than the paper."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = shape
    if gray.shape != (h, w):
        gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    paper = float(np.percentile(gray, 90))
    dark = float(np.percentile(gray, 1))
    if paper - dark < 30:
        return np.zeros((h, w), np.uint8)
    return ((gray < paper - 0.25 * (paper - dark)) * 255).astype(np.uint8)


def _length_weighted_median(segments: list[WallSeg]) -> float:
    """Wall thickness that most of the wall *length* has."""
    if not segments:
        return 0.0
    items = sorted((th, math.hypot(b[0] - a[0], b[1] - a[1])) for a, b, th in segments)
    total = sum(length for _, length in items)
    acc = 0.0
    for th, length in items:
        acc += length
        if acc >= total / 2.0:
            return float(th)
    return float(items[-1][0])


def _polygon_area_m2(pts: list[Point]) -> float:
    """Shoelace area (y-up plan space)."""
    if len(pts) < 3:
        return 0.0
    total = 0.0
    for a, b in zip(pts, pts[1:] + pts[:1]):
        total += a.x * b.y - b.x * a.y
    return abs(total) / 2.0
