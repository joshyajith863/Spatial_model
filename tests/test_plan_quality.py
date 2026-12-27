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
    assert living.area_m2 == pytest.approx(5.815 * 6.75, abs=0.05)  # between the inner faces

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

    monkeypatch.setattr(yf, "LOOKS", ((1.0, False),))      # the fake answers the same to a mirrored picture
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


def _yolo_plan(path, ppm, monkeypatch, result):
    from pathlib import Path

    import app.cv.yolo_floorplan as yf

    monkeypatch.setattr(yf, "LOOKS", ((1.0, False),))      # the fake answers the same to a mirrored picture
    monkeypatch.setattr(yf, "resolve_weights", lambda weights=None: Path("fake.pt"))
    monkeypatch.setattr(yf, "_load_model", lambda weights, device: type("M", (), {"predict": lambda *a, **k: [result]})())
    return yf.parse_raster_yolo(path, pixels_per_meter=ppm, device="cpu")


def test_door_swings_are_not_cut_out_of_the_rooms(tmp_path, monkeypatch):
    path = F.write_png(tmp_path / "plan.png", ppm=50)
    fp = _yolo_plan(path, 50, monkeypatch, _fake_yolo_result(path, 50, None))
    inner = F.wall_polygons()          # the free space between the walls, doorways closed
    from shapely.geometry import LineString, box
    from shapely.ops import unary_union
    shut = [LineString(F.opening_endpoints(d)).buffer(0.1, cap_style=2) for d in F.DOORS + F.WINDOWS]
    free = box(0, 0, 10, 7).difference(unary_union([inner, *shut]))
    want = sorted(g.area for g in getattr(free, "geoms", [free]) if g.area > 1)
    assert sorted(r.area_m2 for r in fp.rooms) == pytest.approx(want, rel=0.04)   # a pixel is 2 cm here
    assert all(len(r.polygon) <= 8 for r in fp.rooms)      # straight sides, no bites


def test_a_large_scan_is_read_smaller_but_keeps_its_scale(tmp_path, monkeypatch):
    import cv2

    import app.cv.yolo_floorplan as yf
    small = F.write_png(tmp_path / "plan.png", ppm=50)
    image = cv2.imread(str(small))
    side = max(image.shape[:2])
    large = tmp_path / "large.png"
    cv2.imwrite(str(large), cv2.resize(image, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
    monkeypatch.setattr(yf, "WORK_SIDE", side)
    fp = _yolo_plan(large, 200, monkeypatch, _fake_yolo_result(small, 50, None))
    assert fp.pixels_per_meter == pytest.approx(200)       # in pixels of the picture the user has
    _assert_openings(fp, offset=(F.MARGIN_M, F.MARGIN_M))
    assert len(fp.rooms) == 4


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


def _stair_sheet(path):
    """10 x 6 m room at 50 px/m: a 1.0 m stair (9 treads, 0.28 m), a tiled
    1.5 m square (0.3 m grid) and 4 m wide terrace slats (0.3 m apart)."""
    import cv2
    import numpy as np

    img = np.full((500, 800), 255, np.uint8)
    cv2.rectangle(img, (20, 20), (780, 480), 0, 10)
    for i in range(9):                                        # stair treads
        cv2.line(img, (100, 100 + i * 14), (150, 100 + i * 14), 0, 2)
    cv2.line(img, (100, 100), (100, 212), 0, 2)               # stair sides
    cv2.line(img, (150, 100), (150, 212), 0, 2)
    for i in range(6):                                        # floor tiles
        cv2.line(img, (300, 100 + i * 15), (375, 100 + i * 15), 0, 1)
        cv2.line(img, (300 + i * 15, 100), (300 + i * 15, 175), 0, 1)
    for i in range(8):                                        # terrace slats
        cv2.line(img, (450, 300 + i * 15), (650, 300 + i * 15), 0, 2)
    cv2.imwrite(str(path), img)


def test_stairs_found_but_not_tiles_or_terrace_slats(tmp_path):
    from app.cv import raster

    path = tmp_path / "stairs.png"
    _stair_sheet(path)
    fp = raster.parse_raster(path, pixels_per_meter=50.0)
    assert len(fp.stairs) == 1, fp.stairs
    stair = fp.stairs[0]
    assert stair.treads == 9
    assert abs(stair.tread_depth_m - 0.28) < 0.03
    assert abs(stair.width_m - 1.0) < 0.1
    xs = [p.x for p in stair.polygon]
    assert abs(min(xs) - 2.0) < 0.1 and abs(max(xs) - 3.0) < 0.1
    assert stair.room_id is not None  # it stands in the room


def test_calibration_rescales_stairs(tmp_path):
    from app.cv import raster
    from app.cv.scale import rescale_floorplan

    path = tmp_path / "stairs.png"
    _stair_sheet(path)
    fp = raster.parse_raster(path, pixels_per_meter=50.0)
    half = rescale_floorplan(fp, 100.0)  # twice the px per metre = half the size
    assert abs(half.stairs[0].width_m - fp.stairs[0].width_m / 2) < 0.01
    assert abs(half.stairs[0].tread_depth_m - fp.stairs[0].tread_depth_m / 2) < 0.01


def _two_room_house_with_terrace():
    from app.models import NormalizedFloorplan, Opening, Point, Room, Wall

    P = lambda x, y: Point(x=x, y=y)  # noqa: E731
    W = lambda a, b, t=0.2: Wall(start=P(*a), end=P(*b), thickness_m=t)  # noqa: E731
    walls = [
        W((0, 0), (8, 0)), W((8, 0), (8, 5)), W((8, 5), (0, 5)), W((0, 5), (0, 0)),
        # Partition at x=4 that carries on 3 m south across the terrace.
        W((4, 5), (4, -3)),
    ]
    rooms = [
        Room(id="a", polygon=[P(0.1, 0.1), P(3.9, 0.1), P(3.9, 4.9), P(0.1, 4.9)], area_m2=18.2),
        Room(id="b", polygon=[P(4.1, 0.1), P(7.9, 0.1), P(7.9, 4.9), P(4.1, 4.9)], area_m2=18.2),
    ]
    openings = [
        Opening(kind="door", start=P(1, 0), end=P(1.9, 0), width_m=0.9, wall_index=0),
        Opening(kind="door", start=P(6, -2), end=P(6.9, -2), width_m=0.9),  # on the terrace
        Opening(kind="window", start=P(8, 2), end=P(8, 3.2), width_m=1.2, wall_index=1),
    ]
    return NormalizedFloorplan(source_format="raster", bounds=(0, -3, 8, 5),
                               walls=walls, rooms=rooms, openings=openings)


def test_outside_structure_is_trimmed_and_terrace_doors_dropped():
    from app.parsers.outside import drop_outside_structure

    fp = _two_room_house_with_terrace()
    dropped, trimmed, openings_out = drop_outside_structure(fp)
    assert (dropped, trimmed, openings_out) == (0, 1, 1)
    # The partition keeps its part inside the house only.
    partition = [w for w in fp.walls if abs(w.start.x - 4) < 1e-6 and abs(w.end.x - 4) < 1e-6]
    assert len(partition) == 1
    ys = sorted((partition[0].start.y, partition[0].end.y))
    assert ys[1] == 5 and -0.6 < ys[0] < 0.6
    # Outer walls keep their corners.
    assert any((w.start.x, w.start.y, w.end.x, w.end.y) == (0, 0, 8, 0) for w in fp.walls)
    # The two real openings stay and still point at their walls.
    assert [o.kind for o in fp.openings] == ["door", "window"]
    for o in fp.openings:
        w = fp.walls[o.wall_index]
        assert {w.start.x, w.end.x} in ({0, 8}, {8})


def test_outside_structure_left_alone_without_rooms():
    from app.parsers.outside import drop_outside_structure

    fp = _two_room_house_with_terrace()
    fp.rooms = fp.rooms[:1]
    assert drop_outside_structure(fp) == (0, 0, 0)
    assert len(fp.walls) == 5 and len(fp.openings) == 3


def test_brick_chimney_is_not_a_stair(tmp_path):
    """Hatched brickwork: courses ~0.2 m apart (like treads) but crossed by
    staggered joints. A stair with a walking line down the middle still counts."""
    import cv2
    import numpy as np
    from app.cv import raster

    img = np.full((500, 800), 255, np.uint8)
    cv2.rectangle(img, (20, 20), (780, 480), 0, 10)
    x0, y0, w, course = 300, 150, 40, 10             # 0.8 m block, 0.2 m courses
    for i in range(7):
        y = y0 + i * course
        cv2.line(img, (x0, y), (x0 + w, y), 0, 2)
        if i < 6:                                     # staggered head joints
            for jx in ((x0 + 10, x0 + 30) if i % 2 else (x0 + 20,)):
                cv2.line(img, (jx, y), (jx, y + course), 0, 2)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + 6 * course), 0, 2)
    for i in range(8):                                # stair with a walking line
        cv2.line(img, (500, 150 + i * 14), (550, 150 + i * 14), 0, 2)
    cv2.line(img, (500, 150), (500, 248), 0, 2)
    cv2.line(img, (550, 150), (550, 248), 0, 2)
    cv2.line(img, (525, 150), (525, 248), 0, 1)
    path = tmp_path / "chimney.png"
    cv2.imwrite(str(path), img)

    fp = raster.parse_raster(path, pixels_per_meter=50.0)
    assert len(fp.stairs) == 1, fp.stairs
    assert min(p.x for p in fp.stairs[0].polygon) > 9.5  # the real stair, x = 10-11 m


def _wet_room_sheet(path, ppm=50):
    """Living room (round table, 0.9 m), bedroom (bed), bathroom (tub + basin)
    and WC (toilet bowl). 12 x 6 m."""
    import cv2
    import numpy as np

    m = lambda v: int(round(v * ppm))  # noqa: E731
    W, H, pad = 12, 6, 1
    img = np.full((m(H + 2 * pad), m(W + 2 * pad)), 255, np.uint8)
    X = lambda v: m(v + pad)  # noqa: E731
    Y = lambda v: m(H - v + pad)  # noqa: E731 (y-up)
    t = 10
    cv2.rectangle(img, (X(0), Y(6)), (X(12), Y(0)), 0, t)
    cv2.line(img, (X(6), Y(6)), (X(6), Y(0)), 0, t)        # living | rest
    cv2.line(img, (X(6), Y(3)), (X(12), Y(3)), 0, t)       # bedroom above, wet rooms below
    cv2.line(img, (X(9.5), Y(3)), (X(9.5), Y(0)), 0, t)    # bathroom | WC
    cv2.circle(img, (X(3), Y(3)), m(0.45), 0, 2)          # round dining table, 0.9 m
    cv2.rectangle(img, (X(7), Y(5.5)), (X(9), Y(4.6)), 0, 2)        # bed 2.0 x 0.9
    # Bathroom (x 6-9.5, y 0-3): tub along the bottom wall, basin by the door.
    tub = (X(6.4), Y(1.15), X(8.1), Y(0.4))
    cv2.rectangle(img, tub[:2], tub[2:], 0, 2)
    inner = np.zeros_like(img)
    cv2.rectangle(inner, (tub[0] + 6, tub[1] + 6), (tub[2] - 6, tub[3] - 6), 255, -1)
    inner = cv2.morphologyEx(inner, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    edge = cv2.morphologyEx(inner, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    img[edge > 0] = 0                                            # rounded inner tub line
    cv2.circle(img, (X(8.8), Y(2.4)), m(0.2), 0, 2)             # basin 0.4 m
    # WC (x 9.5-12, y 0-1.4): a wall at y=1.4 keeps it under 3 m².
    cv2.line(img, (X(9.5), Y(1.4)), (X(12), Y(1.4)), 0, t)
    cv2.ellipse(img, (X(10.7), Y(0.55)), (m(0.18), m(0.24)), 0, 0, 360, 0, 2)  # toilet bowl
    cv2.imwrite(str(path), img)


def test_wet_rooms_named_from_fixtures(tmp_path):
    from app.cv import raster

    path = tmp_path / "wet.png"
    _wet_room_sheet(path)
    fp = raster.parse_raster(path, pixels_per_meter=50.0)

    def room_at(x, y):
        from shapely.geometry import Point as SP, Polygon
        for r in fp.rooms:
            if Polygon([(p.x, p.y) for p in r.polygon]).contains(SP(x + 1, y + 1)):
                return r
        raise AssertionError(f"no room at {x},{y}")

    assert room_at(7.5, 1.5).label == "Bathroom"   # bathtub
    assert room_at(10.7, 0.7).label == "WC"        # toilet bowl in a small room
    assert room_at(3, 1).label is None             # living room: a round table is no toilet
    assert room_at(8, 5).label is None             # bedroom: a bed is no bathtub
