import math
from pathlib import Path

import numpy as np
import pytest

from app.cv.yolo_floorplan import (
    _wall_gap_segment,
    opening_segment,
    parse_raster_yolo,
    yolo_available,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "yolo" / "images" / "valid"

needs_model = pytest.mark.skipif(
    not yolo_available(), reason="needs ultralytics plus a trained checkpoint"
)


def _val_image() -> Path:
    if not DATA.exists():
        pytest.skip("dataset not built (scripts/convert_cubicasa_yolo.py)")
    images = sorted(DATA.glob("*.png")) + sorted(DATA.glob("*.jpg"))
    if not images:
        pytest.skip("no validation images")
    return images[0]


# ---------------------------------------------------------------------------
# Geometry helpers (no model needed)
# ---------------------------------------------------------------------------
def test_opening_segment_uses_long_axis():
    window = np.array([[0, 0], [200, 0], [200, 20], [0, 20]], np.float32)
    segment = opening_segment(window)
    assert segment is not None
    (ax, ay), (bx, by) = segment
    assert abs(ax - bx) == pytest.approx(200, abs=0.5)   # spans the long side
    assert ay == pytest.approx(by, abs=0.5)              # along the wall, not across
    assert (ay + by) / 2 == pytest.approx(10, abs=0.5)   # centred in the rect


def test_opening_segment_rejects_tiny_polygon():
    assert opening_segment(np.array([[0, 0], [1, 0], [1, 1]], np.float32)) is None


def test_wall_gap_segment_spans_the_gap():
    mask = np.zeros((100, 100), np.uint8)
    mask[40:60, 45:55] = 255  # mask sits in a 10 px gap
    endpoints = [(40.0, 50.0), (60.0, 50.0)]  # walls on either side
    segment = _wall_gap_segment(mask, endpoints, ppm=20.0)
    assert segment is not None
    assert set(segment) == set(endpoints)


def test_wall_gap_segment_ignores_points_inside_the_mask():
    mask = np.zeros((100, 100), np.uint8)
    mask[40:60, 45:55] = 255
    # both "wall ends" are inside the mask, so this is not a wall gap
    assert _wall_gap_segment(mask, [(50.0, 50.0), (50.0, 52.0)], ppm=20.0) is None


# ---------------------------------------------------------------------------
# End-to-end on a real plan
# ---------------------------------------------------------------------------
@needs_model
def test_parse_produces_walls_rooms_and_openings():
    fp = parse_raster_yolo(_val_image(), pixels_per_meter=60.0, device="cpu")

    assert len(fp.walls) > 10
    assert fp.rooms, "expected at least one room"
    assert any(o.kind == "door" for o in fp.openings)
    assert any(o.kind == "window" for o in fp.openings)
    assert all(o.width_m > 0.2 for o in fp.openings)
    assert sum(o.wall_index is not None for o in fp.openings) >= len(fp.openings) // 2

    minx, miny, maxx, maxy = fp.bounds
    assert maxx > minx and maxy > miny
    assert all(math.isfinite(v) for v in fp.bounds)
    assert fp.source_format == "raster"


@needs_model
def test_calibration_halves_metres():
    image = _val_image()

    def total_wall_length(fp) -> float:
        return sum(math.dist((w.start.x, w.start.y), (w.end.x, w.end.y)) for w in fp.walls)

    coarse = parse_raster_yolo(image, pixels_per_meter=50.0, device="cpu")
    fine = parse_raster_yolo(image, pixels_per_meter=100.0, device="cpu")
    assert total_wall_length(coarse) == pytest.approx(2 * total_wall_length(fine), rel=0.02)
