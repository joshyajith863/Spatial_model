"""Score the parsers against a plan with known walls, doors, windows and rooms.

The fixture (tests/plan_fixtures.py) draws one 10 x 7 m, four-room plan with
4 doors and 4 windows as a PNG and as several styles of DXF. These tests check
that every door is a door, every window a window, rooms are split at openings,
and the 3D model keeps sills/lintels — not merely that *something* parsed.
"""
import math

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("ezdxf")

import cv2

from tests import plan_fixtures as F
from app.parsers.dxf_parser import _opening_kind, parse_dxf

WIDTH_TOLERANCE_M = 0.15


def _assert_openings(fp, offset=(0.0, 0.0), width_tol=WIDTH_TOLERANCE_M):
    doors = [o for o in fp.openings if o.kind == "door"]
    windows = [o for o in fp.openings if o.kind == "window"]
    matched_d, missed_d, extra_d = F.match_openings(doors, F.DOORS, offset=offset)
    matched_w, missed_w, extra_w = F.match_openings(windows, F.WINDOWS, offset=offset)
    assert not missed_d and not extra_d, f"doors: missed {missed_d}, extra {extra_d}"
    assert not missed_w and not extra_w, f"windows: missed {missed_w}, extra {extra_w}"
    for truth, found in matched_d + matched_w:
        expected = truth["span"][1] - truth["span"][0]
        assert found.width_m == pytest.approx(expected, abs=width_tol)
        assert found.wall_index is not None


def _room_areas(fp):
    return sorted(room.area_m2 for room in fp.rooms)


# ---------------------------------------------------------------------------
# DXF
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("use_blocks", [True, False], ids=["blocks", "loose-entities"])
def test_dxf_double_line_walls_doors_and_windows(tmp_path, use_blocks):
    fp = parse_dxf(F.write_dxf(tmp_path / "plan.dxf", use_blocks=use_blocks))

    _assert_openings(fp, width_tol=0.01)
    assert all(o.confidence == 1.0 for o in fp.openings)
    # Four rooms, split at every door and window, named from the text layer.
    assert {room.label for room in fp.rooms} == set(F.ROOMS)
    living = next(room for room in fp.rooms if room.label == "Living")
    assert living.area_m2 == pytest.approx(39.8, abs=0.5)  # inner faces, not 42

    # Face lines are paired into centre lines with the real thickness.
    thicknesses = sorted({w.thickness_m for w in fp.walls})
    assert thicknesses == [F.INTERIOR_T, F.EXTERIOR_T]
    assert len(fp.walls) == 15


def test_dxf_single_line_bare_arcs_and_window_over_wall(tmp_path):
    """Centreline walls in mm, doors as bare ARCs on layer 0, windows drawn over
    a continuous wall on a FENSTER layer."""
    fp = parse_dxf(F.write_dxf_single_line(tmp_path / "plan.dxf"))

    _assert_openings(fp, width_tol=0.01)
    assert len(fp.rooms) == 4
    # Single-line plan: walls stay as drawn (no face pairing, no thickness).
    assert all(w.thickness_m is None for w in fp.walls)


def test_dxf_gaps_without_door_entities_become_doors(tmp_path):
    fp = parse_dxf(F.write_dxf_single_line(tmp_path / "plan.dxf", door_arcs=False))

    doors = [o for o in fp.openings if o.kind == "door"]
    matched, missed, _ = F.match_openings(doors, F.DOORS)
    assert not missed
    assert all(found.confidence == 0.5 for _, found in matched)
    assert any("no door/window entity" in w for w in fp.warnings)


@pytest.mark.parametrize("name, kind", [
    ("A-DOOR", "door"), ("DOOR_SWING", "door"), ("Tuer_90", "door"),
    ("A-GLAZ", "window"), ("WIN1", "window"), ("WINDOW_STD", "window"),
    ("FENSTER", "window"),
    ("DRAWING", None), ("A-WALL", None), ("FURNITURE", None), ("0", None),
])
def test_opening_kind_from_layer_or_block_name(name, kind):
    assert _opening_kind(name) == kind


# ---------------------------------------------------------------------------
# Raster (OpenCV engine)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ppm", [35, 50, 100, 200])
def test_png_doors_windows_and_rooms(tmp_path, ppm):
    from app.cv.raster import parse_raster

    path = F.write_png(tmp_path / "plan.png", ppm=ppm)
    fp = parse_raster(path, pixels_per_meter=ppm)

    # Widths are good to a few pixels, which is a lot of metres at low resolution.
    _assert_openings(fp, offset=(F.MARGIN_M, F.MARGIN_M),
                     width_tol=max(WIDTH_TOLERANCE_M, 6.0 / ppm))
    assert len(fp.rooms) == 4
    areas = _room_areas(fp)
    for got, want in zip(areas, [4.4, 7.7, 12.6, 39.3]):  # inner-face areas
        assert got == pytest.approx(want, rel=0.12)
    # Walls carry their measured thickness: exterior ~0.25 m, interior ~0.12 m.
    thicknesses = [w.thickness_m for w in fp.walls]
    assert max(thicknesses) == pytest.approx(F.EXTERIOR_T, abs=0.06)
    assert min(thicknesses) == pytest.approx(F.INTERIOR_T, abs=0.06)


def test_png_survives_blur_and_jpeg(tmp_path):
    from app.cv.raster import parse_raster

    png = F.write_png(tmp_path / "plan.png", ppm=35)
    img = cv2.GaussianBlur(cv2.imread(png), (3, 3), 0)
    jpg = tmp_path / "plan.jpg"
    cv2.imwrite(str(jpg), img, [cv2.IMWRITE_JPEG_QUALITY, 40])

    fp = parse_raster(str(jpg), pixels_per_meter=35)
    _assert_openings(fp, offset=(F.MARGIN_M, F.MARGIN_M), width_tol=6.0 / 35)
    assert len(fp.rooms) == 4


def test_png_scale_estimate_is_wall_thickness_not_edge_distance(tmp_path):
    """The old estimate used the mean distance over all wall pixels (~t/4) and
    came out ~2x too coarse; the ridge-based one should be within the 0.20 m
    assumption's own error (true walls here are 0.12-0.25 m)."""
    from app.cv.raster import parse_raster

    fp = parse_raster(F.write_png(tmp_path / "plan.png", ppm=50))
    assert 35 <= fp.pixels_per_meter <= 80


# ---------------------------------------------------------------------------
# YOLO engine (fake model: masks drawn from the ground truth)
# ---------------------------------------------------------------------------
class _Arr:
    def __init__(self, a):
        self._a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self._a

    def __len__(self):
        return len(self._a)


class _FakeResult:
    """Just enough of an ultralytics Results object for parse_raster_yolo."""

    def __init__(self, masks, classes, polygons):
        self.masks = type("Masks", (), {"data": _Arr(np.stack(masks)), "xy": polygons})()
        count = len(classes)

        class Boxes:
            cls = _Arr(classes)
            conf = _Arr(np.full(count, 0.9))

            def __len__(self):
                return count

        self.boxes = Boxes()


def _fake_yolo_result(path, ppm, drop_window: int | None):
    """Wall/floor/door/window masks a perfect model would return for the fixture."""
    img = cv2.imread(path)
    h, w = img.shape[:2]

    def px(x, y):
        return [(x + F.MARGIN_M) * ppm, h - (y + F.MARGIN_M) * ppm]

    masks, classes, polygons = [], [], []

    def add(polygon, cls):
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(np.array(polygon)).astype(np.int32)], 1)
        masks.append(mask.astype(np.float32))
        classes.append(cls)
        polygons.append(np.array(polygon, np.float32))

    walls = F.wall_polygons()
    for poly in getattr(walls, "geoms", [walls]):
        add([px(x, y) for x, y in poly.exterior.coords], 1)
    add([px(0, 0), px(10, 0), px(10, 7), px(0, 7)], 0)  # floor
    for door in F.DOORS:
        (x0, y0), (x1, y1) = F.opening_endpoints(door)
        t = 0.2
        if abs(y0 - y1) < 1e-9:
            add([px(x0, y0 - t), px(x1, y0 - t), px(x1, y0 + (x1 - x0)), px(x0, y0 + (x1 - x0))], 2)
        else:
            add([px(x0 - t, y0), px(x0 + (y1 - y0), y0), px(x0 + (y1 - y0), y1), px(x0 - t, y1)], 2)
    for index, window in enumerate(F.WINDOWS):
        if index == drop_window:
            continue
        (x0, y0), (x1, y1) = F.opening_endpoints(window)
        t = 0.15
        if abs(y0 - y1) < 1e-9:
            add([px(x0, y0 - t), px(x1, y0 - t), px(x1, y0 + t), px(x0, y0 + t)], 3)
        else:
            add([px(x0 - t, y0), px(x0 + t, y0), px(x0 + t, y1), px(x0 - t, y1)], 3)

    return _FakeResult(masks, classes, polygons)


@pytest.mark.parametrize("drop_window", [None, 3], ids=["all-detected", "model-misses-a-window"])
def test_yolo_path_with_fake_model(tmp_path, monkeypatch, drop_window):
    from pathlib import Path

    import app.cv.yolo_floorplan as yf

    ppm = 50
    path = F.write_png(tmp_path / "plan.png", ppm=ppm)
    result = _fake_yolo_result(path, ppm, drop_window)

    class FakeModel:
        def predict(self, *args, **kwargs):
            return [result]

    monkeypatch.setattr(yf, "resolve_weights", lambda weights=None: Path("fake.pt"))
    monkeypatch.setattr(yf, "_load_model", lambda weights, device: FakeModel())

    fp = yf.parse_raster_yolo(path, pixels_per_meter=ppm, device="cpu")

    _assert_openings(fp, offset=(F.MARGIN_M, F.MARGIN_M))
    assert len(fp.rooms) == 4
    assert all(w.thickness_m and w.thickness_m > 0.05 for w in fp.walls)
    if drop_window is not None:
        added = [o for o in fp.openings if o.confidence == 0.5]
        assert len(added) == 1 and added[0].kind == "window"
        assert any("did not label" in w for w in fp.warnings)


# ---------------------------------------------------------------------------
# 3D: sills and lintels survive
# ---------------------------------------------------------------------------
def _solid_at(fp, x, y, z):
    """Is there wall material at plan (x, y) at height z? Mirrors the band
    logic of app.mesh.builder._wall_meshes without needing a ray engine."""
    from shapely.geometry import Point as SPoint
    from shapely.ops import unary_union

    from app.mesh.builder import MeshOptions, _opening_cuts, _plan_geometry

    opts = MeshOptions()
    wall_geom, _ = _plan_geometry(fp, opts)
    active = [poly for z0, z1, poly in _opening_cuts(fp, opts) if z0 <= z <= z1]
    geom = wall_geom.difference(unary_union(active)) if active else wall_geom
    return geom.contains(SPoint(x, y))


@pytest.mark.parametrize("source", ["png", "dxf"])
def test_mesh_keeps_sills_and_lintels(tmp_path, source):
    pytest.importorskip("trimesh")
    from app.cv.raster import parse_raster
    from app.mesh.builder import build_glb

    if source == "png":
        fp = parse_raster(F.write_png(tmp_path / "plan.png"), pixels_per_meter=F.PPM)
        dx = dy = F.MARGIN_M
    else:
        fp = parse_dxf(F.write_dxf(tmp_path / "plan.dxf"))
        dx = dy = 0.0

    for door in F.DOORS:
        (x0, y0), (x1, y1) = F.opening_endpoints(door)
        mx, my = (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy
        assert not _solid_at(fp, mx, my, 1.0), "door must be open at 1 m"
        assert _solid_at(fp, mx, my, 2.4), "lintel above the door"
    for window in F.WINDOWS:
        (x0, y0), (x1, y1) = F.opening_endpoints(window)
        mx, my = (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy
        assert _solid_at(fp, mx, my, 0.5), "sill below the window"
        assert not _solid_at(fp, mx, my, 1.5), "window must be open at 1.5 m"
        assert _solid_at(fp, mx, my, 2.4), "head above the window"

    assert build_glb(fp).triangle_count > 0


def test_mesh_rejects_nonsense_options():
    from app.mesh.builder import MeshOptions, build_glb, sample_floorplan

    for bad in (dict(wall_height_m=-3), dict(wall_thickness_m=0),
                dict(window_sill_m=2.5, window_head_m=1.0)):
        with pytest.raises(ValueError):
            build_glb(sample_floorplan(), MeshOptions(**bad))


def test_raster_door_from_swing_arc_when_wall_line_runs_across(tmp_path):
    """Some plans draw the wall line straight through the doorway (threshold
    line) and mark the door only by its swing: arc + open leaf."""
    import cv2
    import numpy as np
    from app.cv import raster

    ppm = 40.0
    img = np.full((400, 600), 255, np.uint8)
    cv2.rectangle(img, (40, 40), (560, 360), 0, 8)           # exterior walls
    cv2.line(img, (300, 40), (300, 360), 0, 5)              # partition, no gap at the door
    hinge, radius = (300, 200), 36                          # 0.9 m door
    cv2.line(img, hinge, (hinge[0] + radius, hinge[1]), 0, 2)                 # open leaf
    cv2.ellipse(img, hinge, (radius, radius), 0, 0, 90, 0, 2)               # swing
    path = tmp_path / "arc.png"
    cv2.imwrite(str(path), img)

    fp = raster.parse_raster(path, pixels_per_meter=ppm)
    doors = [o for o in fp.openings if o.kind == "door"]
    assert len(doors) == 1, fp.openings
    door = doors[0]
    assert abs(door.width_m - 0.9) < 0.15
    # Doorway runs along the partition (vertical), not along the leaf.
    assert abs(door.start.x - door.end.x) < 0.1
    assert abs(door.start.x - 300 / ppm) < 0.15


def test_yolo_classes_are_matched_by_name_not_index():
    """A checkpoint with its own class order (FloorPlanCAD: 35 classes) must
    not have index 1 read as 'wall' etc."""
    from types import SimpleNamespace
    from app.cv.yolo_floorplan import class_lookup

    names = {0: "bath", 1: "bath_tub", 2: "bay_window", 3: "bed", 11: "double_door",
             21: "single_door", 23: "sliding_door", 31: "wall", 34: "window"}
    lookup = class_lookup(SimpleNamespace(names=names))
    assert lookup == {2: "window", 11: "door", 21: "door", 23: "door", 31: "wall", 34: "window"}
    # The app's own 4-class checkpoints keep working.
    own = class_lookup(SimpleNamespace(names={0: "floor", 1: "wall", 2: "door", 3: "window"}))
    assert own == {0: "floor", 1: "wall", 2: "door", 3: "window"}


def test_yolo_door_swing_mask_is_placed_on_the_wall_not_through_the_swing():
    """A door mask covers leaf + arc (a square beside the wall). The opening
    must lie on the wall line, as wide as the swing."""
    import cv2
    import numpy as np
    from app.cv.yolo_floorplan import _project_onto_wall, _wall_through_mask

    ppm = 40.0
    wall = [((0.0, 100.0), (400.0, 100.0))]               # horizontal wall at y=100
    mask = np.zeros((300, 400), np.uint8)
    cv2.rectangle(mask, (150, 101), (186, 137), 255, -1)  # 0.9 m swing below it

    (ax, ay), (bx, by) = _wall_through_mask(mask, wall, ppm)
    assert abs(ay - 100) < 1e-6 and abs(by - 100) < 1e-6
    assert abs(min(ax, bx) - 150) < 4 and abs(max(ax, bx) - 186) < 4

    # Mask a little off the wall (no overlap): still snapped onto it.
    poly = np.array([[150, 110], [186, 110], [186, 146], [150, 146]], float)
    (ax, ay), (bx, by) = _project_onto_wall(poly, wall, ppm)
    assert ay == by == 100.0
    assert abs(min(ax, bx) - 150) < 1 and abs(max(ax, bx) - 186) < 1
