import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("shapely")

from app.mesh.builder import MeshOptions, build_glb, build_scene
from app.models import NormalizedFloorplan, Opening, Point, Room, Wall


def _wall(x0, y0, x1, y1):
    return Wall(start=Point(x=x0, y=y0), end=Point(x=x1, y=y1))


def _rect(x0, y0, x1, y1):
    return [Point(x=x0, y=y0), Point(x=x1, y=y0), Point(x=x1, y=y1), Point(x=x0, y=y1)]


def _plan():
    return NormalizedFloorplan(
        source_format="test",
        bounds=(0, 0, 4, 3),
        # last wall is degenerate (zero length) — it must not break the build
        walls=[_wall(0, 0, 4, 0), _wall(4, 0, 4, 3), _wall(0, 0, 0, 0)],
        rooms=[Room(id="r1", label="Room", polygon=_rect(0, 0, 4, 3), area_m2=12.0)],
    )


def test_walls_and_floors_build():
    scene, warnings = build_scene(_plan())
    names = set(scene.geometry)
    assert "walls" in names
    assert "floors" in names

    result = build_glb(_plan())
    assert result.triangle_count > 0
    assert result.glb[:4] == b"glTF"
    assert result.wall_area_m2 > 0


def test_empty_plan_raises():
    empty = NormalizedFloorplan(source_format="test", bounds=(0, 0, 0, 0), walls=[], rooms=[])
    with pytest.raises(ValueError, match="Nothing to extrude"):
        build_scene(empty)


# --- Openings ---------------------------------------------------------------
def _opening_plan(kind: str) -> NormalizedFloorplan:
    return NormalizedFloorplan(
        source_format="test",
        bounds=(0, 0, 4, 0.2),
        walls=[_wall(0, 0, 4, 0)],       # 4 m long, centred on y=0
        rooms=[],
        openings=[Opening(kind=kind, start=Point(x=1.5, y=0), end=Point(x=2.5, y=0),
                          width_m=1.0, wall_index=0)],
    )


def _wall_volume(plan: NormalizedFloorplan, **options) -> float:
    scene, _ = build_scene(plan, MeshOptions(include_floors=False, **options))
    return float(sum(mesh.volume for mesh in scene.geometry.values()))


SOLID_H = 2.7
THICK = 0.15
DOOR_H = 2.05
SILL, HEAD = 0.90, 2.10


def test_door_is_cut_through_the_wall():
    plan = _opening_plan("door")
    solid = _wall_volume(plan, include_openings=False)
    cut = _wall_volume(plan, include_openings=True)

    assert solid == pytest.approx(4.0 * THICK * SOLID_H, rel=0.01)
    # opening widened by 2 x 2 cm along the wall
    assert solid - cut == pytest.approx(1.04 * THICK * DOOR_H, rel=0.05)


def test_window_keeps_sill_and_head():
    plan = _opening_plan("window")
    solid = _wall_volume(plan, include_openings=False)
    cut = _wall_volume(plan, include_openings=True)

    assert solid - cut == pytest.approx(1.04 * THICK * (HEAD - SILL), rel=0.05)


def test_opening_warnings_and_opt_out():
    plan = _opening_plan("door")

    _, warnings = build_scene(plan)
    assert any("Cut 1 door" in w for w in warnings)

    _, warnings = build_scene(plan, MeshOptions(include_openings=False))
    assert not any(w.startswith("Cut ") for w in warnings)



def test_a_door_off_the_walls_gets_no_floating_lintel():
    from app.mesh.builder import build_scene, sample_floorplan
    from app.models import Opening, Point

    fp = sample_floorplan()
    fp.openings = [
        Opening(kind="door", start=Point(x=3, y=1), end=Point(x=3, y=2), width_m=1),      # in a wall
        Opening(kind="door", start=Point(x=1, y=3), end=Point(x=2, y=3), width_m=1),      # mid-room
        Opening(kind="door", start=Point(x=8.3, y=2), end=Point(x=9.3, y=2), width_m=1),  # outside
        # across room_1, from the x=3 wall to the x=8 wall? no: 4 m long, between the
        # y=4 partition and the y=0 shell, touching both but in line with neither
        Opening(kind="door", start=Point(x=6, y=0), end=Point(x=6, y=4), width_m=4),
        # next to a corner: in line with the x=3 wall at one end, meets y=4 at the other
        Opening(kind="door", start=Point(x=3, y=3.1), end=Point(x=3, y=4), width_m=0.9),
    ]
    scene, warnings = build_scene(fp)
    walls = scene.geometry["walls"]
    width = walls.bounds[1][0] - walls.bounds[0][0]
    assert width < 8.5  # nothing hangs outside the 8 m building
    assert any("3 door(s)/window(s) are not on a wall" in w for w in warnings)
    # The mid-room door left no lintel: no wall above the room's interior.
    import numpy as np
    from app.mesh.builder import _anchored_openings, MeshOptions
    assert len(_anchored_openings(fp, MeshOptions())) == 2


def test_optional_roof_sits_on_the_walls():
    from app.mesh.builder import MeshOptions, build_scene, sample_floorplan

    fp = sample_floorplan()
    scene, _ = build_scene(fp)
    assert "roof" not in scene.geometry          # off unless asked for
    scene, warnings = build_scene(fp, MeshOptions(include_roof=True))
    roof, walls = scene.geometry["roof"], scene.geometry["walls"]
    # Eaves overhang the walls; the ridge is above the wall tops.
    assert roof.bounds[0][0] < walls.bounds[0][0] and roof.bounds[1][0] > walls.bounds[1][0]
    assert roof.bounds[1][1] > walls.bounds[1][1] + 1.0
    assert roof.bounds[0][1] < walls.bounds[1][1] <= roof.bounds[1][1]
    assert any("hipped" in w and "flat" in w for w in warnings)
    flat = scene.geometry["roof_flat"]
    # The flat roof: a slab on the wall tops with a parapet, no higher than that.
    assert flat.bounds[0][1] == pytest.approx(walls.bounds[1][1], abs=0.01)
    assert flat.bounds[1][1] == pytest.approx(walls.bounds[1][1] + 0.15 + 0.9, abs=0.01)


def test_roof_follows_an_l_shaped_outline():
    """No roof over the empty corner of an L, and no towering single gable."""
    from shapely.geometry import Point as SPoint, box
    from shapely.ops import unary_union
    from app.mesh.roof import hip_roof

    L = unary_union([box(0, 0, 20, 6), box(0, 0, 6, 20)])
    v, f = hip_roof(L, 3.0, pitch_deg=30, overhang=0.4)
    assert v[:, 2].max() == pytest.approx(3.0 + 3.4 * np.tan(np.radians(30)) - 0.4 * np.tan(np.radians(30)), abs=0.05)
    from shapely.geometry import Polygon as SPoly
    tris = [SPoly(v[t, :2]) for t in f]
    covered = unary_union([t for t in tris if t.area > 1e-9])
    assert not covered.contains(SPoint(14, 14))               # the empty corner stays open
    assert covered.contains(SPoint(3, 18)) and covered.contains(SPoint(18, 3))
    assert abs(sum(t.area for t in tris) - covered.area) < 1e-3   # one surface, no overlaps
    assert covered.difference(L.buffer(0.45, join_style=2)).area < 1e-6
    # A wide house gets a flat top instead of a tall pyramid.
    v, _ = hip_roof(box(0, 0, 30, 30), 3.0, max_rise=3.0)
    assert v[:, 2].max() <= 3.0 + 3.0 + 1e-6


def _box_with(opening, walls=None):
    return NormalizedFloorplan(
        source_format="test",
        bounds=(0, 0, 6, 4),
        walls=walls or [_wall(0, 0, 6, 0), _wall(6, 0, 6, 4), _wall(6, 4, 0, 4), _wall(0, 4, 0, 0)],
        openings=[opening],
        rooms=[Room(id="r1", label="Room", polygon=_rect(0, 0, 6, 4), area_m2=24.0)],
    )


def _cut_x_range(fp):
    from app.mesh.builder import _opening_cuts
    cuts = _opening_cuts(fp, MeshOptions())
    assert len(cuts) == 1
    minx, _, maxx, _ = cuts[0][2].bounds
    return minx, maxx


def test_window_running_into_a_corner_keeps_the_corner_solid():
    # Window drawn right up to the corner wall's centre line.
    win = Opening(kind="window", start=Point(x=0.0, y=0.0), end=Point(x=2.0, y=0.0), width_m=2.0)
    minx, maxx = _cut_x_range(_box_with(win))
    t = MeshOptions().wall_thickness_m
    assert minx >= t / 2 + 0.05  # a pier is left beside the crossing wall
    assert maxx >= 2.0


def test_window_off_the_end_of_its_wall_gets_a_closing_pier():
    # The front wall stops at x=4; the window runs on to x=5.5 with nothing beyond.
    walls = [_wall(0, 0, 4, 0), _wall(0, 4, 0, 0), _wall(0, 4, 6, 4)]
    win = Opening(kind="window", start=Point(x=3.0, y=0.0), end=Point(x=5.5, y=0.0), width_m=2.5)
    minx, maxx = _cut_x_range(_box_with(win, walls))
    assert maxx <= 5.5 - 0.1


def test_slit_between_door_and_wall_is_closed():
    from app.mesh.builder import _plan_geometry
    # The wall stops 8 cm before the door: that slit must be filled, not left as a crack.
    walls = [_wall(0, 0, 2.0, 0), _wall(3.08, 0, 6, 0), _wall(6, 0, 6, 4), _wall(6, 4, 0, 4), _wall(0, 4, 0, 0)]
    door = Opening(kind="door", start=Point(x=2.0, y=0.0), end=Point(x=3.0, y=0.0), width_m=1.0)
    wall_geom, _ = _plan_geometry(_box_with(door, walls), MeshOptions())[:2]
    from shapely.geometry import Point as SP
    assert wall_geom.contains(SP(3.04, 0.0))
