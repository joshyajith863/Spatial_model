"""
Raster blueprint ingestion with the fine-tuned YOLO11-seg checkpoint.

The OpenCV path (`app.cv.raster`) asks "which ink is thick enough to be a wall?".
This path asks the trained model instead, which also knows doors and windows:

    load_raster()          image (or PDF page @ ~200 DPI) -> RGB array
    look()                 a few YOLO11-seg passes, put together (looks.py): floor / wall / door / window masks
    wall centrelines       straight runs with measured thickness (raster.vectorize_walls)
    rooms                  the space between the final walls, where the model saw floor (rooms.py)
    openings               door/window masks -> the wall gap they sit in (else mask long axis);
                           wall gaps the model missed are classified from the image

Scale is handled exactly like the OpenCV path: `pixels_per_meter` from the
caller (Phase 2 two-point calibration), else estimated from median wall
thickness assuming `assumed_wall_m`, and flagged in `warnings`.

Coordinates use the same convention as every other parser: metres, y-up,
`y_plan = (height - y_px) / ppm`.

Why subtract doors from the floor mask: rooms merge through an open doorway
otherwise. Door masks sit across the gap, so using them as a barrier splits
adjacent rooms — the OpenCV path cannot do this at all.

Model domain: the checkpoint was trained on CubiCasa5K. Plans that look nothing
like that dataset (hand sketches, heavy hatching, non-residential line work)
will score worse than the OpenCV fallback; `?engine=opencv` exists for that.
"""
from __future__ import annotations

import math
import os
import threading
from pathlib import Path

import cv2
import numpy as np
from shapely import STRtree
from shapely.geometry import LineString

from app.cv import raster
from app.cv.door_arc import drawn_hinge, off_hinge
from app.cv.looks import LOOKS, look
from app.cv.rooms import open_ground, rooms_between
from app.models import NormalizedFloorplan, Opening, Point, Room, Wall
from app.parsers.openings import find_wall_gaps, nearest_wall_index

ROOT = Path(__file__).resolve().parents[2]

# Class order matches the CubiCasa5K -> YOLO conversion (scripts/convert_cubicasa_yolo.py).
CLASS_BY_INDEX = {0: "floor", 1: "wall", 2: "door", 3: "window"}

# Checkpoints trained on other datasets (e.g. FloorPlanCAD: 35 classes with
# single_door / double_door / sliding_door / bay_window ...) use their own
# class order, so classes are matched by *name*, never by index alone.
_NAME_ALIASES = {
    "floor": "floor", "room": "floor", "space": "floor",
    "wall": "wall", "walls": "wall", "curtain_wall": "wall",
    "door": "door", "doors": "door", "single_door": "door", "double_door": "door",
    "sliding_door": "door", "folding_door": "door", "revolving_door": "door",
    "window": "window", "windows": "window", "bay_window": "window",
    "blind_window": "window", "sliding_window": "window",
}


def _canonical_class(name: str) -> str | None:
    key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    if key in _NAME_ALIASES:
        return _NAME_ALIASES[key]
    for word, kind in (("door", "door"), ("window", "window")):
        if key.endswith(word):
            return kind
    return None


def class_lookup(result) -> dict[int, str]:
    """Model class index -> floor/wall/door/window (unmapped classes dropped)."""
    names = getattr(result, "names", None)
    if not names:
        return dict(CLASS_BY_INDEX)
    items = names.items() if isinstance(names, dict) else enumerate(names)
    lookup = {int(i): _canonical_class(n) for i, n in items}
    return {i: k for i, k in lookup.items() if k is not None}
CLASSES = ("floor", "wall", "door", "window")

DEFAULT_CONF = 0.25
DEFAULT_IMGSZ = 640          # training resolution of the current checkpoint
WORK_SIDE = 2000             # px; larger scans are read at this size
DOOR_BARRIER_FRAC = 0.004    # dilate door masks by this * min(h, w) before splitting rooms
MIN_SEGMENT_FRAC = 0.005     # drop skeleton fragments shorter than this * max(h, w)
OPENING_MERGE_M = 0.35       # two door/window detections closer than this are one opening
WALL_MATCH_M = 0.50          # an opening this close to a wall segment "owns" it
MIN_OPENING_M = 0.20         # ignore slivers (mask noise, not a real door)

_MODELS: dict[tuple[str, str], object] = {}
# Ultralytics predictors keep per-run state, so one model instance must not run
# two predictions at once (FastAPI may serve uploads concurrently).
_PREDICT_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Checkpoint discovery / loading
# ---------------------------------------------------------------------------
def resolve_weights(weights: str | Path | None = None) -> Path:
    """Find a YOLO checkpoint: explicit path, $SPATIAL_YOLO_WEIGHTS, else newest."""
    if weights is not None:
        path = Path(weights)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"YOLO weights not found: {path}")
        return path

    env = os.environ.get("SPATIAL_YOLO_WEIGHTS")
    if env:
        return resolve_weights(env)

    roots = [r for r in (ROOT / "runs", ROOT / "weights") if r.exists()]
    candidates = [p for root in roots for p in root.rglob("*.pt") if p.is_file()]
    if not candidates:
        raise FileNotFoundError(
            "No YOLO checkpoint found under runs/ or weights/. Train one with "
            "`python main.py train`, or set SPATIAL_YOLO_WEIGHTS=/path/to/best.pt"
        )
    return max(candidates, key=lambda p: p.stat().st_mtime)


def yolo_available(weights: str | Path | None = None) -> bool:
    """True when ultralytics is importable *and* a checkpoint exists."""
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return False
    try:
        resolve_weights(weights)
    except FileNotFoundError:
        return False
    return True


def _resolve_device(device: str) -> str:
    if device and device != "auto":
        return device
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _load_model(weights: Path, device: str):
    """One model instance per (checkpoint, device): loading is ~1 s, inferring isn't."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError("YOLO ingestion needs ultralytics: pip install ultralytics") from exc

    key = (str(weights), device)
    model = _MODELS.get(key)
    if model is None:
        model = YOLO(str(weights))
        _MODELS[key] = model
    return model


# ---------------------------------------------------------------------------
# Mask helpers
# ---------------------------------------------------------------------------
def masks_by_class(result, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Union the predicted masks per class into one binary uint8 mask each."""
    h, w = shape
    out = {name: np.zeros((h, w), np.uint8) for name in CLASSES}
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return out

    data = result.masks.data.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    lookup = class_lookup(result)
    for mask, cls in zip(data, classes):
        name = lookup.get(int(cls))
        if name is None:
            continue
        binary = (mask > 0.5).astype(np.uint8)
        if binary.shape != (h, w):
            binary = cv2.resize(binary, (w, h), interpolation=cv2.INTER_NEAREST)
        out[name] = cv2.bitwise_or(out[name], binary * 255)
    return out


def opening_segment(polygon: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Collapse a door/window mask polygon to the segment across the opening.

    Uses the long axis of `minAreaRect`: a door leaf or a window is a long thin
    shape, and the wall opening is its long side. A pure swing arc is roughly
    square, in which case the long axis is still the better guess than a
    centroid.
    """
    pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return None
    (cx, cy), (w, h), angle = cv2.minAreaRect(pts)
    if max(w, h) < 2.0:
        return None

    radians = math.radians(angle)
    ux, uy = math.cos(radians), math.sin(radians)
    if h > w:  # long axis is the other side of the rotated rect
        ux, uy = -uy, ux
        half = h / 2.0
    else:
        half = w / 2.0

    return (
        (cx - ux * half, cy - uy * half),
        (cx + ux * half, cy + uy * half),
    )


def _component_polygons(free: np.ndarray, min_area_px: int) -> list[np.ndarray]:
    """Polygons of the connected components of `free`, dropping blobs that touch
    the image border (outside the building) or that are too small to be a room."""
    h, w = free.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    polygons: list[np.ndarray] = []

    for label in range(1, n):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            continue  # leaked outside the outer wall

        component = (labels == label).astype(np.uint8) * 255
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        ring = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 2.0, closed=True)
        ring = ring.reshape(-1, 2)
        if len(ring) >= 3:
            polygons.append(ring.astype(np.float32))
    return polygons


def _wall_through_mask(mask: np.ndarray, segments, ppm: float):
    """Opening = the stretch of a wall centre line that runs through the mask.

    Used when the wall is drawn across the opening (no gap). A door mask covers
    the whole swing (leaf + arc), so its own long axis lies up to half a door
    width inside the room; the wall line through the mask is where the
    doorway really is. Of all walls, the one with the longest run inside the
    (slightly grown) mask wins: a perpendicular wall only touches it at a jamb.
    """
    h, w = mask.shape
    reach = max(3, int(round(0.08 * ppm)))
    grown = cv2.dilate(mask, np.ones((2 * reach + 1, 2 * reach + 1), np.uint8))
    ys, xs = np.nonzero(grown)
    if xs.size == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    best = None
    for a, b in segments:
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        if max(ax, bx) < x0 or min(ax, bx) > x1 or max(ay, by) < y0 or min(ay, by) > y1:
            continue
        length = math.hypot(bx - ax, by - ay)
        if length < 1:
            continue
        k = np.linspace(0.0, 1.0, max(2, int(length) + 1))
        px, py = ax + (bx - ax) * k, ay + (by - ay) * k
        inside = grown[np.clip(np.round(py).astype(int), 0, h - 1),
                       np.clip(np.round(px).astype(int), 0, w - 1)] > 0
        if not inside.any():
            continue
        # Longest run of consecutive samples inside the mask.
        idx = np.flatnonzero(np.diff(np.concatenate([[0], inside.astype(int), [0]])))
        starts, ends = idx[0::2], idx[1::2]
        j = int(np.argmax(ends - starts))
        i0, i1 = int(starts[j]), int(ends[j]) - 1
        run = (i1 - i0) * length / max(1, k.size - 1)
        run -= 2 * reach  # the mask was grown on both ends
        if not (0.3 * ppm <= run <= 3.0 * ppm):
            continue
        if best is None or run > best[0]:
            ux, uy = (bx - ax) / length, (by - ay) / length
            sx, sy = px[i0] + ux * reach, py[i0] + uy * reach
            ex, ey = px[i1] - ux * reach, py[i1] - uy * reach
            best = (run, (sx, sy), (ex, ey))
    return None if best is None else (best[1], best[2])


def _project_onto_wall(polygon, segments, ppm: float, max_offset_m: float = 0.7):
    """Opening = the mask's extent projected onto the nearest wall line.

    For masks that no wall line runs through (the model drew the opening
    beside the wall, or missed part of the wall): the doorway is still on the
    closest wall, as wide as the mask is along it.
    """
    pts = np.asarray(polygon, dtype=float).reshape(-1, 2)
    if len(pts) < 3:
        return None
    cx, cy = pts.mean(axis=0)
    best = None
    for a, b in segments:
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        length = math.hypot(bx - ax, by - ay)
        if length < 1:
            continue
        ux, uy = (bx - ax) / length, (by - ay) / length
        along = (pts[:, 0] - ax) * ux + (pts[:, 1] - ay) * uy
        lo, hi = max(0.0, float(along.min())), min(length, float(along.max()))
        if hi - lo < 0.3 * ppm or hi - lo > 3.0 * ppm:
            continue  # mask not alongside this wall
        offset = abs((cx - ax) * -uy + (cy - ay) * ux)
        if offset > max_offset_m * ppm:
            continue
        if best is None or offset < best[0]:
            best = (offset, (ax + ux * lo, ay + uy * lo), (ax + ux * hi, ay + uy * hi))
    return None if best is None else (best[1], best[2])


def _wall_gap_segment(
    door_mask: np.ndarray,
    endpoints: list[tuple[float, float]],
    ppm: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Opening = the pair of wall endpoints that span this door/window mask.

    A door drawn with its swing arc makes `minAreaRect` useless (the arc is a
    quarter circle, so its longest axis points into the room). The wall itself
    is the better witness: the mask sits in a gap, and the walker in raster.py
    leaves an endpoint on each side of that gap. Accept a pair only when both
    ends are outside the mask and the midpoint is inside it.
    """
    h, w = door_mask.shape
    ys, xs = np.nonzero(door_mask)
    if xs.size == 0:
        return None

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    margin = max(12, int(0.5 * max(x1 - x0, y1 - y0)))
    nearby = [
        (x, y) for x, y in endpoints
        if x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin
    ]
    if len(nearby) < 2:
        return None

    off = _distance_to(door_mask, 4)

    def out_of_mask(x: float, y: float) -> bool:
        return off(x, y) > 3.0

    best: tuple[float, tuple[float, float], tuple[float, float]] | None = None
    for i, a in enumerate(nearby):
        for b in nearby[i + 1:]:
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            if not (0.3 * ppm <= length <= 3.0 * ppm):
                continue
            mx, my = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
            if off(mx, my) > 3.0:
                continue  # gap does not run through this door
            if not (out_of_mask(*a) and out_of_mask(*b)):
                continue  # both ends must start in the wall, not inside the mask
            if best is None or length < best[0]:
                best = (length, a, b)
    if best is None:
        return None
    return best[1], best[2]


DOORWAY_MIN_M, DOORWAY_MAX_M = 0.4, 1.7
HALF_OPEN = -0.5       # a doorway bounded on one side only: always after a whole one
SOLID_BEHIND = 1.5     # score of solid wall right behind the symbol: between the two
INLINE_WALL_M = 0.25   # a wall carrying on in line for this long bounds a doorway


def _doorway_candidates(mask: np.ndarray, wall: np.ndarray, ppm: float) -> list[tuple]:
    """Gaps in a wall line along the sides of a door symbol, best first.

    A door symbol (leaf + quarter arc) fills a square box; one straight side
    is the doorway, the other the open leaf. For each side, the line is slid
    across a wall's width to the wall's centre, and the wall is read along it:
    a doorway is a run with no wall, 0.4-1.7 m long, with a wall carrying on
    in line (>= 0.25 m) past at least one end (past both unless it ends at a
    corner). The leaf, pointing into the room, only crosses a wall.

    Returns [(score, (x0, y0), (x1, y1))] in image pixels.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    box = cv2.boxPoints(cv2.minAreaRect(contour))
    h, w = wall.shape
    step = 1.0
    pad = 0.8 * ppm               # read the wall this far past each end of a side
    shift_max = int(round(0.15 * ppm))
    inline = INLINE_WALL_M * ppm
    out = []
    for i in range(4):
        p, q = box[i], box[(i + 1) % 4]
        length = float(math.hypot(q[0] - p[0], q[1] - p[1]))
        if length < 0.3 * ppm or length > 2.0 * ppm:
            continue
        ux, uy = (q[0] - p[0]) / length, (q[1] - p[1]) / length
        nx, ny = -uy, ux
        ts = np.arange(-pad, length + pad + step, step)
        best_line = None
        for off in range(-shift_max, shift_max + 1):
            xs = np.clip(np.round(p[0] + ux * ts + nx * off).astype(int), 0, w - 1)
            ys = np.clip(np.round(p[1] + uy * ts + ny * off).astype(int), 0, h - 1)
            profile = wall[ys, xs]
            outside = (ts < 0) | (ts > length)
            support = profile[outside].mean() if outside.any() else 0.0
            if best_line is None or support > best_line[0]:
                best_line = (support, off, profile)
        _, off, profile = best_line
        # Runs of "no wall" along the line.
        padded = np.concatenate([[1], profile.astype(np.int8), [1]])
        edges = np.flatnonzero(np.diff(padded))
        for g0, g1 in zip(edges[0::2], edges[1::2]):  # [g0, g1) has no wall
            open_left, open_right = g0 == 0, g1 >= len(profile)
            if open_left and open_right:
                continue  # no wall anywhere along this side
            # A gap running off the read-out (a window or an unwalled stretch
            # next to the door) is clipped to the side of the symbol.
            t0 = 0.0 if open_left else ts[g0]
            t1 = length if open_right else ts[g1 - 1]
            gap = t1 - t0
            if not (DOORWAY_MIN_M * ppm <= gap <= DOORWAY_MAX_M * ppm):
                continue
            covered = max(0.0, min(t1, length) - max(t0, 0.0))
            if covered < 0.5 * gap:
                continue  # this gap is mostly outside the symbol

            def wall_run(start, direction, hole=2):
                # Length of wall from start on, stepping over pixel holes.
                n, j, miss = 0, start, 0
                while 0 <= j < len(profile):
                    if profile[j]:
                        n, miss = n + 1 + miss, 0
                    else:
                        miss += 1
                        if miss > hole:
                            break
                    j += direction
                return n * step

            def in_line_run(start, direction):
                # Wall carrying on along the line; a wall crossing it (wider
                # sideways than it runs along) does not count.
                run = wall_run(start, direction)
                if run < inline:
                    return 0.0
                mid = ts[min(max(start + direction * int(run / 2), 0), len(ts) - 1)]
                cx = p[0] + ux * mid + nx * off
                cy = p[1] + uy * mid + ny * off
                return 0.0 if _wall_width(wall, cx, cy, nx, ny, run) > run else run

            left = 0.0 if open_left else in_line_run(g0 - 1, -1)
            right = 0.0 if open_right else in_line_run(g1, 1)
            in_line = (left >= inline) + (right >= inline)
            if open_left or open_right:
                # Bounded on one side only (a window or an undrawn stretch
                # next to the door): needs a real wall there, the line must
                # meet a wall again further on (it is a wall line, not a
                # leaf pointing into a room), and it is weaker evidence.
                if in_line == 0 or not _wall_further(
                        wall, p, (ux, uy), (nx, ny), off,
                        -pad if open_left else length + pad,
                        -1 if open_left else 1, ppm):
                    continue
                in_line = HALF_OPEN
            elif in_line == 0:
                continue  # walls only cross here: a room's span, not a doorway
            score = in_line + covered / gap + 0.5 * covered / length
            a = (float(p[0] + ux * t0 + nx * off), float(p[1] + uy * t0 + ny * off))
            b = (float(p[0] + ux * t1 + nx * off), float(p[1] + uy * t1 + ny * off))
            out.append((score, a, b))
    out.sort(key=lambda c: -c[0])
    return out


def _wall_width(wall, cx, cy, nx, ny, limit) -> float:
    """Wall pixels across (cx, cy) along the normal (nx, ny), up to ~limit each way."""
    h, w = wall.shape
    total = 0
    for sign in (1, -1):
        miss = 0
        for t in range(1, int(limit) + 2):
            x, y = int(round(cx + sign * nx * t)), int(round(cy + sign * ny * t))
            if not (0 <= x < w and 0 <= y < h):
                break
            if wall[y, x]:
                total += 1 + miss
                miss = 0
            else:
                miss += 1
                if miss > 1:
                    break
    return float(total + 1)


def _wall_further(wall, p, u, n, off, t_start, direction, ppm,
                  reach_m: float = 2.0) -> bool:
    """Is there wall on the line (p + t*u + off*n) within reach_m past t_start?"""
    h, w = wall.shape
    ts = t_start + direction * np.arange(0.0, reach_m * ppm, 1.0)
    xs = np.round(p[0] + u[0] * ts + n[0] * off).astype(int)
    ys = np.round(p[1] + u[1] * ts + n[1] * off).astype(int)
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    return bool(wall[ys[inside], xs[inside]].any())


def _same_gap(a, b, tol: float) -> bool:
    """Two doorway segments on the same stretch of wall."""
    (a0, a1), (b0, b1) = a, b
    la = math.hypot(a1[0] - a0[0], a1[1] - a0[1])
    lb = math.hypot(b1[0] - b0[0], b1[1] - b0[1])
    if la < 1 or lb < 1:
        return False
    ux, uy = (a1[0] - a0[0]) / la, (a1[1] - a0[1]) / la
    vx, vy = (b1[0] - b0[0]) / lb, (b1[1] - b0[1]) / lb
    if abs(ux * vx + uy * vy) < 0.9:
        return False
    if abs((b0[0] - a0[0]) * -uy + (b0[1] - a0[1]) * ux) > tol:
        return False
    s0 = (b0[0] - a0[0]) * ux + (b0[1] - a0[1]) * uy
    s1 = (b1[0] - a0[0]) * ux + (b1[1] - a0[1]) * uy
    lo, hi = max(0.0, min(s0, s1)), min(la, max(s0, s1))
    return hi - lo > 0.5 * min(la, lb)


def _doors_collide(a, b, ppm: float) -> bool:
    """Two door segments on one wall line that overlap or nearly touch: two
    doors at a corner both put on the same wall."""
    (a0, a1), (b0, b1) = a, b
    la = math.hypot(a1[0] - a0[0], a1[1] - a0[1])
    lb = math.hypot(b1[0] - b0[0], b1[1] - b0[1])
    if la < 1 or lb < 1:
        return False
    ux, uy = (a1[0] - a0[0]) / la, (a1[1] - a0[1]) / la
    vx, vy = (b1[0] - b0[0]) / lb, (b1[1] - b0[1]) / lb
    if abs(ux * vx + uy * vy) < 0.9:
        return False
    for bx, by in (b0, b1):
        if abs((bx - a0[0]) * -uy + (by - a0[1]) * ux) > 0.15 * ppm:
            return False
    s0 = (b0[0] - a0[0]) * ux + (b0[1] - a0[1]) * uy
    s1 = (b1[0] - a0[0]) * ux + (b1[1] - a0[1]) * uy
    between = max(min(s0, s1) - la, -max(s0, s1))   # < 0: they overlap
    return between < 0.3 * ppm


def _on_wall_line(segment, wall: np.ndarray, ppm: float) -> bool:
    """Does a wall carry on in line (>= INLINE_WALL_M) past either end?"""
    (x0, y0), (x1, y1) = segment
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1:
        return False
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    nx, ny = -uy, ux
    h, w = wall.shape
    need = INLINE_WALL_M * ppm
    reach = int(0.15 * ppm) + int(need) + 2
    for (ex, ey), d in (((x0, y0), -1), ((x1, y1), 1)):
        for off in range(-int(0.1 * ppm), int(0.1 * ppm) + 1):
            run = best = 0
            for t in range(reach):
                x = int(round(ex + d * ux * t + nx * off))
                y = int(round(ey + d * uy * t + ny * off))
                if not (0 <= x < w and 0 <= y < h):
                    break
                run = run + 1 if wall[y, x] else 0
                best = max(best, run)
            if best >= need:
                return True
    return False


def assign_doorways(masks: list[np.ndarray], wall_mask: np.ndarray, ppm: float,
                    reserved: list | None = None, hinges: list | None = None) -> list:
    """A doorway for each door mask (or None), no two doors in one gap.

    Every door's candidate gaps go into one pool, best score first; a door
    takes its best gap that no other door took (nor any in ``reserved``,
    doorways already settled). Where a leaf lies along another wall's
    doorway (two doors at a corner), the door whose symbol covers that gap
    better keeps it and the other moves to its own gap. Sides that do not
    touch the drawn hinge (``hinges``, None where unknown) are no doorway.
    """
    hinges = hinges or [None] * len(masks)
    wall = wall_mask > 0
    pool = []
    for index, mask in enumerate(masks):
        gaps = [c for c in _doorway_candidates(mask, wall, ppm) if not off_hinge(c[1:], mask, hinges[index])]
        pool += [(score, index, (a, b)) for score, a, b in gaps]
        if gaps and gaps[0][0] < SOLID_BEHIND:
            solid = _against_wall(mask, wall, ppm, hinges[index])
            if solid is not None:
                pool.append((SOLID_BEHIND, index, solid))
    pool.sort(key=lambda c: -c[0])
    chosen: list = [None] * len(masks)
    taken: list = list(reserved or [])
    for score, index, segment in pool:
        if chosen[index] is not None:
            continue
        if any(_same_gap(segment, other, 0.1 * ppm) for other in taken):
            continue
        chosen[index] = segment
        taken.append(segment)
    return chosen


def _side(mask: np.ndarray, segment) -> float:
    """How far the symbol's middle lies to one side of the doorway's line (signed)."""
    (ax, ay), (bx, by) = sorted(segment)
    ys, xs = np.nonzero(mask)
    return ((bx - ax) * (ys.mean() - ay) - (by - ay) * (xs.mean() - ax)) / max(math.hypot(bx - ax, by - ay), 1e-6)


def _is_pair(mask, segment, other_mask) -> bool:
    """Two leaves of one double door: side by side, opening to the same side."""
    if not mask.any() or not other_mask.any():
        return False
    apart = np.logical_and(mask, other_mask).sum() < 0.1 * min((mask > 0).sum(), (other_mask > 0).sum())
    return bool(apart and _side(mask, segment) * _side(other_mask, segment) > 0)


def _askew(segment, mask: np.ndarray) -> bool:
    """Does the door lie diagonally across its own symbol? Its doorway is one of the symbol's sides."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    _, _, turn = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    (ax, ay), (bx, by) = segment
    off = (math.degrees(math.atan2(by - ay, bx - ax)) - turn) % 90
    return 12 < off < 78


def place_leftovers(masks, segments, others, wall_mask: np.ndarray, ppm: float, other_masks=None,
                    hinges=None) -> list:
    """Doors with no doorway of their own that stand in another door's (`others`), or
    diagonally, or on a side away from their hinge: the model painted the wall straight
    across theirs, so they go on the wall their symbol stands against. All other doors, double ones too, stay where they are."""
    taken = [(o, m) for o, m in zip(others, other_masks or [None] * len(others)) if o is not None]
    out = []
    for mask, segment, hinge in zip(masks, segments, hinges or [None] * len(masks)):
        if segment is not None and (_askew(segment, mask) or off_hinge(segment, mask, hinge) or any(
                _doors_collide(segment, o, ppm) and not (m is not None and _is_pair(mask, segment, m)) for o, m in taken)):
            moved = _against_wall(mask, wall_mask > 0, ppm, hinge)
            if moved is not None and not any(_doors_collide(moved, o, ppm) for o, _ in taken):
                segment = moved
        out.append(segment)
        if segment is not None:
            taken.append((segment, mask))
    return out


def _against_wall(mask: np.ndarray, wall: np.ndarray, ppm: float, hinge=None):
    """The side of a door symbol that stands against solid wall, moved to the middle of
    that wall. The side closest to its wall wins; None when no side has one."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    box = cv2.boxPoints(cv2.minAreaRect(max(contours, key=cv2.contourArea)))
    middle = box.mean(axis=0)
    h, w = wall.shape
    best = None
    for i in range(4):
        p, q = box[i], box[(i + 1) % 4]
        length = float(np.hypot(*(q - p)))
        if not (DOORWAY_MIN_M * ppm <= length <= DOORWAY_MAX_M * ppm) or off_hinge((p, q), mask, hinge):
            continue
        u = (q - p) / length
        n = np.array([-u[1], u[0]])
        if (middle - p) @ n > 0:
            n = -n                                      # away from the symbol
        along = p + u * np.arange(0.0, length, 1.0)[:, None]
        solid = []
        for off in range(int(0.45 * ppm) + 1):          # a gap of up to 0.15 m, then the wall
            x, y = np.round(along + n * off).astype(int).T
            inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            solid.append(bool(inside.all() and wall[y, x].mean() >= 0.9))
        if True not in solid[:int(0.15 * ppm) + 1]:
            continue
        first = solid.index(True)
        last = first + (solid[first:] + [False]).index(False) - 1
        if best is None or first < best[0]:
            shift = n * (first + last) / 2
            best = (first, tuple(map(float, p + shift)), tuple(map(float, q + shift)))
    return best and best[1:]


WINDOW_END_M = 0.35       # a window reaches to the wall end this close to it
DOOR_GAP_SLACK = 1.3      # a doorway is at most this much wider than its symbol
DOOR_MIN_SHARE = 0.7      # ...and at least this share of it
SPECK_M = 0.5             # shorter wall pieces must touch something


def window_segment(polygon, wall_segs, ppm: float):
    """A window lies along its mask, on the line of the wall it sits in, from wall end to
    wall end. None when the mask is too square to say which way it runs."""
    pts = np.asarray(polygon, np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return None
    centre, (rw, rh), angle = cv2.minAreaRect(pts)
    long, short = max(rw, rh), min(rw, rh)
    if long < max(2.0, 1.3 * short):
        return None
    angle = (angle + (90 if rh > rw else 0)) % 180
    if abs((angle + 45) % 90 - 45) < 10:
        angle = round(angle / 90) * 90          # drawn straight, seen a little askew
    c, u = np.array(centre, float), np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    n = np.array([-u[1], u[0]])
    along = (pts - c) @ u
    lo, hi = float(along.min()), float(along.max())
    best, line = None, 0.0
    beside = []
    for a, b, th in wall_segs:
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        if abs(float(d @ n)) > 0.17 * float(np.hypot(*d)):
            continue                            # another direction
        off = float(((a + b) / 2 - c) @ n)
        if abs(off) > max(th, short) / 2 + 0.05 * ppm:
            continue
        s, e = sorted((float((a - c) @ u), float((b - c) @ u)))
        beside.append((s, e))
        gap = max(0.0, s - hi, lo - e)
        if best is None or gap < best:
            best, line = gap, off
    reach = WINDOW_END_M * ppm
    ends = [e for _, e in beside if abs(e - lo) <= reach]
    starts = [s for s, _ in beside if abs(s - hi) <= reach]
    lo2 = min(ends, key=lambda v: abs(v - lo), default=lo)
    hi2 = min(starts, key=lambda v: abs(v - hi), default=hi)
    if hi2 - lo2 < 0.5 * (hi - lo):
        lo2, hi2 = lo, hi
    if best is not None and best > 1.5 * ppm:
        line = 0.0
    c = c + n * line
    p, q = c + u * lo2, c + u * hi2
    return tuple(map(float, np.round(p, 4))), tuple(map(float, np.round(q, 4)))


def drop_specks(wall_segs, openings, ppm: float):
    """Leave out short bits of wall that touch neither a wall nor a door or window
    (`openings`: their outlines): handwriting, dashes and symbols."""
    def size(seg):
        return math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1])

    def outline(a, b, th):
        return LineString([a, b]).buffer(max(th, 1.0) / 2, cap_style=2)

    solid = [i for i, x in enumerate(wall_segs) if size(x) >= SPECK_M * ppm]
    doubt = [i for i in range(len(wall_segs)) if i not in set(solid)]
    if not doubt or not solid:
        return list(wall_segs)
    shapes = {i: outline(*wall_segs[i]) for i in range(len(wall_segs))}
    near = [LineString(np.vstack([o, o[:1]])) for o in (np.asarray(o, float).reshape(-1, 2) for o in openings) if len(o) > 1]
    keep = set(solid)
    fresh = [shapes[i] for i in solid] + near
    while fresh and doubt:                      # a piece touching a kept piece is kept as well
        tree = STRtree(fresh)
        hit = [i for i in doubt if len(tree.query(shapes[i], predicate="dwithin", distance=0.2 * ppm))]
        keep.update(hit)
        doubt = [i for i in doubt if i not in keep]
        fresh = [shapes[i] for i in hit]
    return [x for i, x in enumerate(wall_segs) if i in keep]


def _gap_in_mask(mask: np.ndarray, gaps, taken: list[bool], reach_px: float = 4.0):
    """The untaken wall gap whose midpoint lies in (or touches) the mask; the
    one nearest the mask's centroid wins. Marks it taken."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0 or not gaps:
        return None
    h, w = mask.shape
    off = _distance_to(mask, int(reach_px) + 2)
    cx, cy = float(xs.mean()), float(ys.mean())
    best, best_d = None, math.inf
    for index, gap in enumerate(gaps):
        if taken[index]:
            continue
        mx, my = gap.midpoint
        if off(mx, my) > reach_px:
            continue
        d = math.hypot(mx - cx, my - cy)
        if d < best_d:
            best, best_d = index, d
    if best is None:
        return None
    taken[best] = True
    return gaps[best].start, gaps[best].end


def too_wide(segment, mask: np.ndarray) -> bool:
    """Is this gap much wider than the door symbol drawn at it?"""
    if segment is None:
        return False
    (ax, ay), (bx, by) = segment
    length = math.hypot(bx - ax, by - ay)
    ys, xs = np.nonzero(mask)
    if length < 1e-6 or xs.size == 0:
        return False
    along = (xs * (bx - ax) + ys * (by - ay)) / length
    return length > DOOR_GAP_SLACK * float(along.max() - along.min() + 1)


def at_least_symbol(segment, mask: np.ndarray, wall: np.ndarray):
    """A door much narrower than its symbol gets the symbol's width, over wall only: part
    of its doorway was read as wall."""
    (ax, ay), (bx, by) = segment
    length = math.hypot(bx - ax, by - ay)
    ys, xs = np.nonzero(mask)
    if length < 1e-6 or xs.size == 0:
        return segment
    ux, uy = (bx - ax) / length, (by - ay) / length
    along = (xs - ax) * ux + (ys - ay) * uy
    lo, hi = float(along.min()), float(along.max()) + 1
    if length >= DOOR_MIN_SHARE * (hi - lo) or not lo < length / 2 < hi:
        return segment

    def on_wall(t0: float, t1: float) -> bool:
        t = np.arange(t0, t1, 1.0)
        x, y = np.round(ax + ux * t).astype(int), np.round(ay + uy * t).astype(int)
        inside = (x >= 0) & (x < wall.shape[1]) & (y >= 0) & (y < wall.shape[0])
        return bool(inside.any() and (wall[y[inside], x[inside]] > 0).sum() >= 0.5 * len(t))

    next_to = 0.25 * (hi - lo)                          # or the wall carries on right after the symbol
    lo = lo if lo < 0 and (on_wall(lo, 0.0) or on_wall(lo - next_to, lo)) else 0.0
    hi = hi if hi > length and (on_wall(length, hi) or on_wall(hi, hi + next_to)) else length
    return (ax + ux * lo, ay + uy * lo), (ax + ux * hi, ay + uy * hi)


def _distance_to(mask: np.ndarray, pad: int):
    """(x, y) -> px to the mask; anything over `pad` away is just "far"."""
    h, w = mask.shape
    x, y, bw, bh = cv2.boundingRect(mask)
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
    near = cv2.distanceTransform(cv2.bitwise_not(mask[y0:y1, x0:x1]), cv2.DIST_L2, 5)

    def off(px: float, py: float) -> float:
        i, j = _clamp(py, h) - y0, _clamp(px, w) - x0
        return float(near[i, j]) if 0 <= i < near.shape[0] and 0 <= j < near.shape[1] else math.inf

    return off


def _clamp(value: float, size: int) -> int:
    return max(0, min(size - 1, int(round(value))))


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def parse_raster_yolo(
    path: str | Path,
    weights: str | Path | None = None,
    pixels_per_meter: float | None = None,
    assumed_wall_m: float = raster.DEFAULT_ASSUMED_WALL_M,
    conf: float = DEFAULT_CONF,
    imgsz: int = DEFAULT_IMGSZ,
    device: str = "auto",
    min_room_area_m2: float = 1.0,
    dpi: int = 200,
) -> NormalizedFloorplan:
    """Raster blueprint -> NormalizedFloorplan (walls, rooms, doors, windows)."""
    if pixels_per_meter is not None and pixels_per_meter <= 0:
        raise ValueError("pixels_per_meter must be positive")

    rgb = raster.load_raster(path, dpi=dpi)
    # The masks are far coarser than a large scan: work at a sensible size. Metres
    # come out the same; only pixels_per_meter is turned back at the end.
    shrink = min(1.0, WORK_SIDE / max(rgb.shape[:2]))
    if shrink < 1.0:
        rgb = cv2.resize(rgb, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        pixels_per_meter = pixels_per_meter * shrink if pixels_per_meter else None
    h, w = rgb.shape[:2]
    weights_path = resolve_weights(weights)
    model = _load_model(weights_path, _resolve_device(device))

    # Ultralytics treats numpy input as BGR (it flips channels internally).
    with _PREDICT_LOCK:
        result = look(model, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), class_lookup, float(conf), int(imgsz), LOOKS)
    masks = masks_by_class(result, (h, w))

    wall_mask = masks["wall"]
    if not wall_mask.any():
        raise ValueError(
            "YOLO found no walls in this image — is it a floor plan? "
            "Try ?engine=opencv or lower conf."
        )

    # Straight wall runs with measured thickness (raster.vectorize_walls): the
    # skeleton walk left wobbly, broken centre lines on blobby model masks.
    thickness_px = raster.ridge_thickness(wall_mask)
    min_len = min(max(12.0, MIN_SEGMENT_FRAC * max(h, w)), max(8.0, thickness_px))
    wall_segs = [
        (a, b, th) for a, b, th in raster.vectorize_walls(wall_mask, thickness_px, solid=True)
        if math.hypot(b[0] - a[0], b[1] - a[1]) >= min_len
    ]
    segments = [(a, b) for a, b, _ in wall_segs]
    if not segments:
        raise ValueError("YOLO walls detected but no centrelines could be extracted.")

    # --- scale ------------------------------------------------------------
    warnings: list[str] = []
    typical = raster._length_weighted_median(wall_segs) or thickness_px
    if typical > 0:
        thickness_px = typical

    ppm = pixels_per_meter
    if ppm is None:
        ppm = thickness_px / assumed_wall_m if thickness_px > 0 else 50.0
        ppm = float(min(max(ppm, 5.0), 1000.0))
        warnings.append(
            f"Scale uncalibrated: estimated {ppm / shrink:.1f} px/m from median wall thickness "
            f"(assumed {assumed_wall_m:.2f} m). Provide pixels_per_meter to override."
        )

    def to_plan(x_px: float, y_px: float) -> tuple[float, float]:
        return (x_px / ppm, (h - y_px) / ppm)

    if result.masks is not None:
        lookup = class_lookup(result)
        marks = [p for p, c in zip(result.masks.xy, result.boxes.cls.cpu().numpy())
                 if lookup.get(int(c)) in ("door", "window")]
        wall_segs = drop_specks(wall_segs, marks, ppm)
        segments = [(a, b) for a, b, _ in wall_segs]

    walls = []
    for a, b, th in wall_segs:
        ax, ay = to_plan(*a)
        bx, by = to_plan(*b)
        walls.append(Wall(start=Point(x=ax, y=ay), end=Point(x=bx, y=by),
                          thickness_m=round(th / ppm, 3)))

    # --- rooms ------------------------------------------------------------
    barriers = wall_mask.copy()
    if masks["door"].any():
        radius = max(3, int(DOOR_BARRIER_FRAC * min(h, w)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        barriers = cv2.bitwise_or(barriers, cv2.dilate(masks["door"], kernel))

    floor = masks["floor"] if masks["floor"].any() else np.full((h, w), 255, np.uint8)
    free = cv2.bitwise_and(floor, cv2.bitwise_not(barriers))

    rooms: list[Room] = []
    min_area_px = max(400, int(min_room_area_m2 * ppm * ppm))
    for i, ring in enumerate(_component_polygons(free, min_area_px)):
        pts = []
        for x, y in ring:
            px, py = to_plan(float(x), float(y))
            pts.append(Point(x=px, y=py))
        area_m2 = raster._polygon_area_m2(pts)
        if area_m2 <= 0:
            continue
        rooms.append(Room(
            id=f"room_{i}", label=None, polygon=pts,
            area_m2=round(area_m2, 3), inferred=True,
        ))

    # --- openings ---------------------------------------------------------
    openings = _openings_from_result(result, to_plan, ppm, wall_mask, segments, wall_segs,
                                     raster._faint_ink(rgb, (h, w)))
    missed = _openings_model_missed(rgb, wall_segs, openings, to_plan, ppm, wall_mask)
    missed = [o for o in missed if o.kind != "door" or o.width_m <= MISSED_DOOR_MAX_M]
    # The leaf of an open door is a pair of lines too: not a window.
    missed = [o for o in missed if o.kind != "window" or not masks["door"][
        _clamp(h - (o.start.y + o.end.y) / 2 * ppm, h), _clamp((o.start.x + o.end.x) / 2 * ppm, w)]]
    openings += missed
    # A door or window lying on solid drawn wall is not one (model noise).
    kept = [o for o in openings if o.confidence >= SURE or not _on_solid_ink(o, rgb, ppm, h)]
    on_ink = len(openings) - len(kept)
    openings = kept

    # Attach each opening to the nearest wall (Phase 4 cuts there in 3D).
    unmatched = 0
    for opening in openings:
        # Parallel walls only: the perpendicular wall at a jamb is just as close.
        best = nearest_wall_index(walls, (opening.start.x, opening.start.y),
                                  (opening.end.x, opening.end.y), WALL_MATCH_M)
        if best is None:
            unmatched += 1
        else:
            opening.wall_index = best

    # Terrace edges, canopy beams, site lines: walls facing no room, and
    # openings away from every room, are not part of the building.
    from app.models import NormalizedFloorplan as _FP
    from app.parsers.outside import drop_outside_structure
    _probe = _FP(source_format="raster", bounds=(0, 0, 0, 0), walls=walls, rooms=rooms,
                 openings=openings)
    _walls_out, _walls_cut, _openings_out = drop_outside_structure(_probe)
    # The model often stops a wall short where the drawing carries on (at a
    # fireplace, at a corner, beside a window): follow the drawn wall to its
    # real end. After the outside pass: a solid drawn wall is real even where
    # the model's floor mask missed the room behind it.
    extended = _extend_plan_walls(_probe, rgb, ppm, h)
    # Then whatever is still open along a wall line is read from the drawing.
    line_walls, line_windows = fill_line_gaps(_probe, rgb, ppm, h)
    # Clean corners (log-corner overhangs, overshoot) and doors across walls.
    from app.parsers.corners import tidy as _tidy_corners
    warnings.extend(_tidy_corners(_probe))
    walls, openings = _probe.walls, _probe.openings

    # The rooms above only told inside from outside. Now that the walls and
    # doorways are settled, the rooms are the spaces between them.
    def _px(p):
        return (p.x * ppm, h - p.y * ppm)

    lines = [(_px(x.start), _px(x.end), (x.thickness_m or assumed_wall_m) * ppm) for x in walls]
    shut = [(_px(o.start), _px(o.end), (walls[o.wall_index].thickness_m if o.wall_index is not None
                                        and o.wall_index < len(walls) else None or 0.1) * ppm) for o in openings]
    settled = []
    rings = rooms_between(lines, shut, floor, masks["door"], free, min_area_px)
    outdoors = open_ground(rings, lines, shut)
    for i, ring in enumerate(ring for n, ring in enumerate(rings) if n not in outdoors):
        pts = [Point(x=px, y=py) for px, py in (to_plan(float(x), float(y)) for x, y in ring)]
        area_m2 = raster._polygon_area_m2(pts)
        if area_m2 > 0:
            settled.append(Room(id=f"room_{i}", label=None, polygon=pts, area_m2=round(area_m2, 3), inferred=True))
    rooms = settled or rooms
    if _walls_out or _walls_cut or _openings_out:
        warnings.append(
            f"Outside the rooms (terrace, canopy or site lines): dropped {_walls_out} walls, "
            f"trimmed {_walls_cut} and dropped {_openings_out} doors/windows."
        )

    # --- warnings / bounds ------------------------------------------------
    doors = sum(1 for o in openings if o.kind == "door")
    windows = len(openings) - doors
    warnings.insert(0, (
        f"YOLO segmentation ({weights_path.name}, conf={conf}): "
        f"{len(walls)} wall segments, {len(rooms)} rooms, {doors} doors, {windows} windows. "
        "Drawing styles unlike the model's training data score worse than OpenCV."
    ))
    if not rooms:
        warnings.append(
            "No rooms: the model found no floor mask and the wall/door barriers "
            "enclose no region. Rooms fall back to none; queries will be empty."
        )
    if not doors:
        warnings.append("No doors detected — adjacency falls back to room proximity.")
    if unmatched:
        warnings.append(f"{unmatched} opening(s) were not close to any wall (wall_index=None).")
    if on_ink:
        warnings.append(f"Dropped {on_ink} door(s)/window(s) found on solid wall in the drawing.")
    if line_walls:
        warnings.append(f"Read {line_walls} open stretch(es) of wall line from the drawing "
                        f"({line_windows} as window(s)); blank stretches were left as doorways.")
    if extended:
        warnings.append(f"Extended {extended} wall end(s) the model cut short, "
                        "following the wall drawn in the image.")
    if missed:
        warnings.append(
            f"{len(missed)} wall gap(s) the model did not label were added from the image "
            "(thin lines across = window, else door; confidence <= 0.5)."
        )

    # Stairs are line work the model has no class for: read them from the image.
    from app.cv.stairs import detect_stairs, stairs_to_plan
    ink, (_h0, _w0, factor) = raster.preprocess(rgb)
    stairs = stairs_to_plan(
        detect_stairs(ink, ppm * factor),
        lambda x, y: to_plan(x / factor, y / factor), ppm * factor, rooms,
    )
    if stairs:
        warnings.append(f"{len(stairs)} stair(s) found from their treads.")

    # Wet rooms from their fixtures (toilet bowls, basins, bathtubs).
    from app.cv.fixtures import detect_fixtures, fixtures_to_plan, label_wet_rooms
    found_fixtures = detect_fixtures(ink, ppm * factor)
    wet = label_wet_rooms(rooms, found_fixtures, lambda x, y: to_plan(x / factor, y / factor))
    fixtures = fixtures_to_plan(found_fixtures, lambda x, y: to_plan(x / factor, y / factor), rooms)
    if wet:
        warnings.append("Rooms named from their fixtures: " + ", ".join(
            f"{rid} = {name}" for rid, name in wet.items()) + ".")

    xs = [p.x for wall in walls for p in (wall.start, wall.end)]
    ys = [p.y for wall in walls for p in (wall.start, wall.end)]
    for room in rooms:
        xs += [p.x for p in room.polygon]
        ys += [p.y for p in room.polygon]
    for opening in openings:
        xs += [opening.start.x, opening.end.x]
        ys += [opening.start.y, opening.end.y]
    if not xs:
        raise ValueError("Floor plan produced no geometry.")

    plan = NormalizedFloorplan(
        source_format="raster",
        units="m",
        bounds=(min(xs), min(ys), max(xs), max(ys)),
        walls=walls,
        rooms=rooms,
        openings=openings,
        stairs=stairs,
        fixtures=fixtures,
        pixels_per_meter=ppm / shrink,
        warnings=warnings,
    )
    # Built-in wardrobes: rows of cabinet cells against a wall.
    if True:
        from app.cv.cabinets import detect_cabinets
        plan.cabinets = detect_cabinets(rgb, plan, ppm)
        if plan.cabinets:
            plan.warnings.append(
                f"{len(plan.cabinets)} built-in wardrobe(s) found from their cabinet cells "
                "(shown full height in 3D; assumed 2.1 m).")
    return plan


INK_DARK = 110          # grey level below which a pixel is drawn wall (solid fill)
INK_SOLID_FRAC = 0.8    # share of a cross-section that must be dark to count as wall
INK_SKIP_PX = 3         # light pixels tolerated in a row (anti-aliasing, joints)
INK_JUMP_T = 7.0        # hatching over a wall crossed, up to this many wall thicknesses
INK_HATCH_FRAC = 0.2    # ...if that much of it is drawn (blank paper = a doorway: stop)


def extend_walls_along_ink(wall_segs, rgb, max_frac: float = 0.5):
    """Lengthen each wall end while the image keeps drawing a solid wall there.

    From each end, step outward one pixel at a time along the wall; a step
    counts when at least INK_SOLID_FRAC of a cross-section (the inner 60 % of
    the wall's thickness) is dark. Up to INK_SKIP_PX light steps in a row are
    tolerated; the end is moved to the last solid step. Hatching drawn over
    the wall (a fireplace against it) is crossed when solid wall resumes in
    line within INK_JUMP_T thicknesses. Windows (light fill, thin lines) and
    doorways (blank paper) stop it. At most
    max_frac of the image's longer side is added per end. Returns the new
    segments and how many ends moved (by 2 px or more).
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    dark = gray < INK_DARK
    h, w = dark.shape
    limit = int(max_frac * max(h, w))
    out, moved = [], 0
    for a, b, th in wall_segs:
        a = (float(a[0]), float(a[1]))
        b = (float(b[0]), float(b[1]))
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length < 1e-6:
            out.append((a, b, th))
            continue
        ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        nx, ny = -uy, ux
        half = max(1.0, 0.3 * float(th))
        # The centre line can sit a few pixels off the drawn wall: try the
        # cross-section shifted by up to half a thickness, keep the best.
        shift = int(round(0.5 * float(th)))
        offsets = (np.linspace(-half, half, 5)[None, :]
                   + np.arange(-shift, shift + 1, dtype=float)[:, None])
        jump = int(INK_JUMP_T * th)     # hatching crossed, at most
        resume = max(4, int(0.5 * th))  # solid wall needed after it
        ends = []
        for (px, py), sx, sy in ((a, -ux, -uy), (b, ux, uy)):
            last, misses, skipped = 0, 0, []
            for step in range(1, limit):
                cx, cy = px + sx * step, py + sy * step
                xs = np.round(cx + nx * offsets).astype(int)
                ys = np.round(cy + ny * offsets).astype(int)
                if xs.min() < 0 or ys.min() < 0 or xs.max() >= w or ys.max() >= h:
                    break
                frac = dark[ys, xs].mean(axis=1).max()
                if frac >= INK_SOLID_FRAC:
                    if misses > INK_SKIP_PX:
                        # Resumed after a drawn (not blank) stretch: hatching
                        # over the wall, e.g. a fireplace. Needs a solid run.
                        run = 0
                        for k in range(step, min(step + resume, limit)):
                            qx = np.round(px + sx * k + nx * offsets).astype(int)
                            qy = np.round(py + sy * k + ny * offsets).astype(int)
                            if qx.min() < 0 or qy.min() < 0 or qx.max() >= w or qy.max() >= h:
                                break
                            if dark[qy, qx].mean(axis=1).max() < INK_SOLID_FRAC:
                                break
                            run += 1
                        if np.mean(skipped) < INK_HATCH_FRAC:
                            break   # blank paper before it: a doorway
                        if run < resume:
                            # A hatch line, not the wall resuming: keep going.
                            misses += 1
                            skipped.append(frac)
                            if misses > jump:
                                break
                            continue
                    last, misses, skipped = step, 0, []
                else:
                    misses += 1
                    skipped.append(frac)
                    if misses > jump:
                        break
            if last >= 2:
                moved += 1
            ends.append((px + sx * last, py + sy * last))
        out.append((ends[0], ends[1], th))
    return out, moved


MISSED_DOOR_MAX_M = 1.3   # wider unlabelled gaps are open passages, not doors
SURE = 0.35               # a door or window this certain stays, even on hatched ink
ON_INK_FRAC = 0.7         # share of an opening's length on solid ink that makes it wall


def _on_solid_ink(opening, rgb, ppm: float, h: int) -> bool:
    """Most of the opening's length lies on solid dark wall in the image."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    dark = gray < INK_DARK
    H, W = dark.shape
    ax, ay = opening.start.x * ppm, h - opening.start.y * ppm
    bx, by = opening.end.x * ppm, h - opening.end.y * ppm
    n = int(math.hypot(bx - ax, by - ay))
    if n < 4:
        return False
    ux, uy = (bx - ax) / n, (by - ay) / n
    th = 0.2 * ppm
    half, shift = max(1.0, 0.3 * th), int(round(0.5 * th))
    offs = np.linspace(-half, half, 5)[None, :] + np.arange(-shift, shift + 1, dtype=float)[:, None]
    solid = 0
    for k in range(1, n):
        cx, cy = ax + ux * k, ay + uy * k
        xs = np.clip(np.round(cx - uy * offs).astype(int), 0, W - 1)
        ys = np.clip(np.round(cy + ux * offs).astype(int), 0, H - 1)
        if dark[ys, xs].mean(axis=1).max() >= INK_SOLID_FRAC:
            solid += 1
    return solid >= ON_INK_FRAC * (n - 1)


def _extend_plan_walls(fp, rgb, ppm: float, h: int) -> int:
    """extend_walls_along_ink on plan walls (metres, y up), in place.

    A wall end is not grown past the building: the bounding box of the rooms,
    plus a wall's thickness (terrace rails and site lines are drawn solid too).
    """
    from shapely.geometry import LineString as _Line, Point as _Pt, Polygon as _Poly
    from shapely.ops import unary_union as _union
    shapes = [_Poly([(p.x, p.y) for p in r.polygon]).buffer(0) for r in fp.rooms
              if len(r.polygon) >= 3]
    hull = _union(shapes).envelope if shapes else None
    before = [((w.start.x, w.start.y), (w.end.x, w.end.y)) for w in fp.walls]
    segs = [((w.start.x * ppm, h - w.start.y * ppm), (w.end.x * ppm, h - w.end.y * ppm),
             (w.thickness_m or raster.DEFAULT_ASSUMED_WALL_M) * ppm) for w in fp.walls]
    grown, moved = extend_walls_along_ink(segs, rgb)
    for wall, (a, b, _th), (a0, b0) in zip(fp.walls, grown, before):
        a = (a[0] / ppm, (h - a[1]) / ppm)
        b = (b[0] / ppm, (h - b[1]) / ppm)
        if hull is not None:
            limit = hull.buffer((wall.thickness_m or raster.DEFAULT_ASSUMED_WALL_M) + 0.1)
            # Walk each grown end back toward its old end until inside.
            for name, new, old in (("a", a, a0), ("b", b, b0)):
                if new == old or limit.contains(_Pt(new)):
                    continue
                inside = _Line([old, new]).intersection(limit)
                part = max(getattr(inside, "geoms", [inside]), key=lambda g: g.length, default=None)
                if part is None or part.is_empty:
                    new = old
                else:
                    ends = list(part.coords)
                    new = max(ends, key=lambda q: (q[0] - old[0]) ** 2 + (q[1] - old[1]) ** 2)
                if name == "a":
                    a = new
                else:
                    b = new
        wall.start = Point(x=round(a[0], 4), y=round(a[1], 4))
        wall.end = Point(x=round(b[0], 4), y=round(b[1], 4))
    return moved


LINE_GAP_MIN_M = 0.6     # shorter gaps are bridge_openings' job
LINE_GAP_MAX_M = 6.0     # longer stretches with nothing found are left alone
GLASS_GREY = (120, 215)  # window fill: mid grey (room fill is lighter, wall ink darker)
PAPER = 245              # brighter than this beside a wall = outside the building
OUTSIDE_M = 0.9          # paper this far out as well: deeper than a wardrobe
MIN_WINDOW_RUN_M = 0.4
MIN_WALL_RUN_M = 0.05


LINE_WALL_MAX_M = 0.6      # thicker is a block, not a wall


def _line_gaps(fp, lo: float, hi: float):
    """(point, direction, distance, thickness) for each wall or opening end
    whose next thing in line (an opening, a wall running on, a crossing wall's
    face) is between lo and hi metres away. Each gap is reported once."""
    items = []   # (a, b, thickness, is_wall)
    for wall in fp.walls:
        items.append(((wall.start.x, wall.start.y), (wall.end.x, wall.end.y),
                      wall.thickness_m or raster.DEFAULT_ASSUMED_WALL_M, True))
    for o in fp.openings:
        t = None
        if o.wall_index is not None and o.wall_index < len(fp.walls):
            t = fp.walls[o.wall_index].thickness_m
        items.append(((o.start.x, o.start.y), (o.end.x, o.end.y),
                      t or raster.DEFAULT_ASSUMED_WALL_M, False))
    found, seen = [], set()
    for i, (a, b, t, _is_wall) in enumerate(items):
        length = math.dist(a, b)
        if length < 0.2:
            continue
        u = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        for end, sign in ((a, -1.0), (b, 1.0)):
            d = (u[0] * sign, u[1] * sign)
            best = None
            for k, (c, e, tk, k_wall) in enumerate(items):
                if k == i:
                    continue
                lk = math.dist(c, e)
                if lk < 1e-6:
                    continue
                w = ((e[0] - c[0]) / lk, (e[1] - c[1]) / lk)
                cos = abs(w[0] * d[0] + w[1] * d[1])
                if cos > 0.98:
                    off = abs((c[0] - end[0]) * d[1] - (c[1] - end[1]) * d[0])
                    if off > max(tk / 2, 0.15):
                        continue
                    near, far = sorted(((p[0] - end[0]) * d[0] + (p[1] - end[1]) * d[1]) for p in (c, e))
                    if far < 0.02:
                        continue
                    dist = max(near, 0.0)
                elif cos < 0.5 and k_wall:
                    den = d[0] * (e[1] - c[1]) - d[1] * (e[0] - c[0])
                    if abs(den) < 1e-9:
                        continue
                    along = ((c[0] - end[0]) * (e[1] - c[1]) - (c[1] - end[1]) * (e[0] - c[0])) / den
                    pos = ((c[0] - end[0]) * d[1] - (c[1] - end[1]) * d[0]) / den
                    reach = (tk / 2 + 0.05) / lk
                    if along <= 0 or not (-reach <= pos <= 1 + reach):
                        continue
                    dist = along - tk / 2
                else:
                    continue
                if best is None or dist < best:
                    best = dist
            if best is None or not (lo < best <= hi):
                continue
            far_end = (end[0] + d[0] * best, end[1] + d[1] * best)
            key = tuple(sorted([(round(end[0], 1), round(end[1], 1)),
                                (round(far_end[0], 1), round(far_end[1], 1))]))
            if key in seen:
                continue
            seen.add(key)
            found.append((end, d, best, t))
    return found


def fill_line_gaps(fp, rgb, ppm: float, h: int) -> tuple[int, int]:
    """Read open stretches of a wall line from the drawing, in place.

    A stretch between a wall or opening end and the next thing in line
    (LINE_GAP_MIN_M..LINE_GAP_MAX_M long) is followed pixel by pixel: solid
    dark ink is wall; in an outer wall (blank paper along one side), a
    mid-grey fill across the whole thickness (how CubiCasa and many CAD
    exports draw glass) is a window; anything else is a doorway or an open
    plan and stays open. Wall runs become wall pieces, window runs (at least
    MIN_WINDOW_RUN_M) become windows set in a wall. Returns (walls, windows)
    added.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    dark = gray < INK_DARK
    glass = (gray >= GLASS_GREY[0]) & (gray < GLASS_GREY[1])
    H, W = gray.shape
    walls_added = windows_added = 0
    for end, d, dist, t in _line_gaps(fp, LINE_GAP_MIN_M, LINE_GAP_MAX_M):
        if t > LINE_WALL_MAX_M:
            continue                            # a chimney or a pillar has no line to follow
        th = t * ppm
        # Pixel frame: y down.
        px, py = end[0] * ppm, h - end[1] * ppm
        dx, dy = d[0], -d[1]
        nx, ny = -dy, dx
        half = max(1.0, 0.3 * th)
        shift = int(round(0.5 * th))
        offs = np.linspace(-half, half, 5)[None, :] + np.arange(-shift, shift + 1, dtype=float)[:, None]
        steps = int(dist * ppm)
        # Windows only in the outer wall: blank paper along one side of it.
        # (Blank further out as well: a wardrobe is white too, but not that deep.)
        probe = np.linspace(0, steps, 9)

        def blank(side: float) -> bool:
            xs = np.clip(np.round(px + dx * probe + nx * side).astype(int), 0, W - 1)
            ys = np.clip(np.round(py + dy * probe + ny * side).astype(int), 0, H - 1)
            return (gray[ys, xs] > PAPER).mean() >= 0.7

        near, far = th + 0.15 * ppm, th / 2 + OUTSIDE_M * ppm
        outside = any(blank(sgn * near) and blank(sgn * far) for sgn in (1.0, -1.0))
        labels = []
        for k in range(steps + 1):
            cx, cy = px + dx * k, py + dy * k
            xs = np.clip(np.round(cx + nx * offs).astype(int), 0, W - 1)
            ys = np.clip(np.round(cy + ny * offs).astype(int), 0, H - 1)
            if dark[ys, xs].mean(axis=1).max() >= INK_SOLID_FRAC:
                labels.append("wall")
            elif outside and glass[ys, xs].mean(axis=1).max() >= INK_SOLID_FRAC:
                labels.append("window")
            else:
                labels.append("open")
        # Runs, in metres along the gap.
        runs, k = [], 0
        while k < len(labels):
            j = k
            while j < len(labels) and labels[j] == labels[k]:
                j += 1
            runs.append([labels[k], k / ppm, j / ppm])
            k = j
        # Window runs too short to be glass are wall (frames, joints).
        for run in runs:
            if run[0] == "window" and run[2] - run[1] < MIN_WINDOW_RUN_M:
                run[0] = "wall"
        point = lambda s: Point(x=round(end[0] + d[0] * s, 4), y=round(end[1] + d[1] * s, 4))
        for kind, s0, s1 in runs:
            if kind == "open" or s1 - s0 < MIN_WALL_RUN_M:
                continue
            fp.walls.append(Wall(start=point(s0), end=point(min(s1 + 0.02, dist + 0.02)),
                                 thickness_m=round(t, 3)))
            walls_added += 1
            if kind == "window":
                fp.openings.append(Opening(
                    kind="window", start=point(s0), end=point(s1),
                    width_m=round(s1 - s0, 3), confidence=0.4,
                    wall_index=len(fp.walls) - 1,
                ))
                windows_added += 1
    return walls_added, windows_added


def _openings_model_missed(rgb, wall_segs, openings, to_plan, ppm,
                           wall_mask=None) -> list[Opening]:
    """Wall gaps with no YOLO door/window in them, classified like the OpenCV path."""
    h, w = rgb.shape[:2]
    candidates = raster.detect_openings(raster._faint_ink(rgb, (h, w)), wall_segs, ppm, wall_mask)
    added: list[Opening] = []
    for kind, a, b, _confidence, _th in candidates:
        (ax, ay), (bx, by) = to_plan(*a), to_plan(*b)
        mx, my = (ax + bx) / 2.0, (ay + by) / 2.0
        if any(math.hypot(mx - (o.start.x + o.end.x) / 2.0, my - (o.start.y + o.end.y) / 2.0)
               < max(OPENING_MERGE_M, 0.5 * o.width_m) for o in openings + added):
            continue
        added.append(Opening(
            kind=kind, start=Point(x=ax, y=ay), end=Point(x=bx, y=by),
            width_m=round(math.hypot(bx - ax, by - ay), 3), confidence=0.5,
        ))
    return added


def _openings_from_result(result, to_plan, ppm: float, wall_mask: np.ndarray,
                          segments, wall_segs=(), ink=None) -> list[Opening]:
    """Door/window masks -> deduplicated Opening segments in plan coordinates."""
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return []

    img_h, img_w = wall_mask.shape
    endpoints: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    for a, b in segments:
        for point in (a, b):
            key = (round(float(point[0]), 1), round(float(point[1]), 1))
            if key not in seen:
                seen.add(key)
                endpoints.append((float(point[0]), float(point[1])))

    polygons = result.masks.xy
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()
    # Wall gaps (facing wall ends) are the best witness of where an opening is:
    # exact width, on the wall line, whatever shape the mask has.
    gaps = find_wall_gaps(segments, 0.3 * ppm, 3.0 * ppm, merge_distance=0.0)
    taken = [False] * len(gaps)

    openings: list[Opening] = []
    lookup = class_lookup(result)

    # Each opening gets a segment from the rules below, one at a time.
    placed = []   # (kind, score, mask, segment)
    for polygon, cls, score in zip(polygons, classes, confidences):
        kind = lookup.get(int(cls))
        if kind not in ("door", "window"):
            continue

        # Prefer the wall-gap witness; fall back to the mask's own long axis.
        mask = np.zeros((img_h, img_w), np.uint8)
        cv2.fillPoly(mask, [np.round(np.asarray(polygon)).astype(np.int32)], 255)
        segment = window_segment(polygon, wall_segs, ppm) if kind == "window" and wall_segs else None
        if segment is None:
            segment = _gap_in_mask(mask, gaps, taken)
        if segment is None and endpoints:
            segment = _wall_gap_segment(mask, endpoints, ppm)
        if segment is None:
            segment = _wall_through_mask(mask, segments, ppm)
        if segment is None:
            segment = _project_onto_wall(polygon, segments, ppm)
        if segment is None:
            segment = opening_segment(polygon)
        placed.append([kind, score, mask, segment])

    # Doors at a corner often both land on one wall, and a door can end up
    # across a wall instead of along it. Those doors are placed again, jointly,
    # from the gaps along their symbols' sides; settled doors keep theirs.
    wall = wall_mask > 0
    doors = [i for i, item in enumerate(placed) if item[0] == "door"]
    redo = set()
    cands: dict = {}
    hinges = {i: drawn_hinge(ink, placed[i][2]) if ink is not None else None for i in doors}

    def fits(i) -> bool:
        """The door's segment is one of the gaps along its own symbol."""
        if i not in cands:
            cands[i] = _doorway_candidates(placed[i][2], wall, ppm)
        return any(_same_gap(placed[i][3], (a, b), 0.1 * ppm) for _, a, b in cands[i])

    for i in doors:
        seg = placed[i][3]
        if seg is None or not _on_wall_line(seg, wall, ppm) or (too_wide(seg, placed[i][2]) and not fits(i)) \
                or _askew(seg, placed[i][2]) or off_hinge(seg, placed[i][2], hinges[i]):
            redo.add(i)
    for n, i in enumerate(doors):
        for j in doors[n + 1:]:
            a, b = placed[i][3], placed[j][3]
            if a is None or b is None or not _doors_collide(a, b, ppm):
                continue
            mi, mj = placed[i][2] > 0, placed[j][2] > 0
            overlap = np.logical_and(mi, mj).sum() / max(1, min(mi.sum(), mj.sum()))
            if overlap >= 0.8:
                continue   # one door found twice: deduplicated below
            fi, fj = fits(i), fits(j)
            if fi != fj:   # the one sitting in its own doorway keeps it
                redo.add(j if fi else i)
            else:
                redo.update((i, j))
    if redo:
        order = sorted(redo)
        reserved = [placed[i][3] for i in doors if i not in redo and placed[i][3] is not None]
        moved = assign_doorways([placed[i][2] for i in order], wall_mask, ppm, reserved,
                                [hinges[i] for i in order])
        for i, segment in zip(order, moved):
            if segment is not None:
                placed[i][3] = segment
        left = [i for i, segment in zip(order, moved) if segment is None]
        again = place_leftovers([placed[i][2] for i in left], [placed[i][3] for i in left],
                                [placed[i][3] for i in doors if i not in left], wall_mask, ppm,
                                [placed[i][2] for i in doors if i not in left], [hinges[i] for i in left])
        for i, segment in zip(left, again):
            placed[i][3] = segment

    for kind, score, mask, segment in placed:
        if segment is None:
            continue
        if kind == "door":
            segment = at_least_symbol(segment, mask, wall_mask)

        (ax, ay), (bx, by) = segment
        px1, py1 = to_plan(ax, ay)
        px2, py2 = to_plan(bx, by)
        start = Point(x=px1, y=py1)
        end = Point(x=px2, y=py2)
        length_m = math.hypot(end.x - start.x, end.y - start.y)
        if length_m < MIN_OPENING_M:
            continue

        candidate = Opening(kind=kind, start=start, end=end,
                            width_m=round(length_m, 3), confidence=round(float(score), 4))

        # A door often comes back twice (leaf + arc); keep the more confident one.
        midpoint = ((start.x + end.x) / 2.0, (start.y + end.y) / 2.0)
        duplicate = None
        for existing in openings:
            if existing.kind != kind:
                continue
            ex_mid = ((existing.start.x + existing.end.x) / 2.0,
                      (existing.start.y + existing.end.y) / 2.0)
            if math.hypot(midpoint[0] - ex_mid[0], midpoint[1] - ex_mid[1]) < OPENING_MERGE_M:
                duplicate = existing
                break
        if duplicate is None:
            openings.append(candidate)
        elif candidate.confidence > duplicate.confidence:
            duplicate.start, duplicate.end = candidate.start, candidate.end
            duplicate.width_m, duplicate.confidence = candidate.width_m, candidate.confidence

    return openings
