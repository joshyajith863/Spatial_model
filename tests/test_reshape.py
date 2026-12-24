"""Moving, adding and removing walls, with doors, windows and neighbours following."""
import pytest
from shapely.geometry import LineString, Polygon

from app.analysis.reshape import ReshapeError, carve, join, push, shared_walls
from app.parsers.example import house


def _poly(fp, rid):
    return Polygon([(p.x, p.y) for p in next(r for r in fp.rooms if r.id == rid).polygon])


def _area(fp, rid):
    return next(r for r in fp.rooms if r.id == rid).area_m2


def _wall_on(fp, a, b):
    """Is the whole stretch a-b wall?"""
    solid = [LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)]).buffer(0.03) for w in fp.walls]
    line = LineString([a, b])
    for s in solid:
        line = line.difference(s)
    return line.length < 0.05


def _no_overlaps(fp):
    polys = [_poly(fp, r.id) for r in fp.rooms]
    return all(a.intersection(b).area < 1e-3 for i, a in enumerate(polys) for b in polys[i + 1:])


def _openings_on_walls(fp):
    for o in fp.openings:
        w = fp.walls[o.wall_index]
        line = LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)]).buffer(0.02)
        assert line.contains(LineString([(o.start.x, o.start.y), (o.end.x, o.end.y)])), o


# The example house: living (x 0-7) and kitchen (7-11) below y 5, a hall to 6.5,
# then bedroom (0-4.5), bathroom (4.5-7) and office (7-11) up to y 10.5.

def test_a_whole_wall_moves_and_its_door_with_it():
    fp = house()
    wall, = shared_walls(fp, "room_1", "room_0")          # the kitchen grows into the living room
    new = push(fp, wall, 1.0)
    assert _area(new, "room_1") == pytest.approx(18.24 + 4.8, abs=0.02)
    assert _area(new, "room_0") == pytest.approx(32.64 - 4.8, abs=0.02)
    assert _wall_on(new, (6, 0), (6, 5)) and not _wall_on(new, (7, 0.2), (7, 4.8))
    assert new.openings[3].start.x == pytest.approx(6.0)   # the door between them
    _openings_on_walls(new)
    assert _no_overlaps(new)
    assert fp.walls[6].start.x == 7.0                      # the plan given is left alone


def test_part_of_a_long_wall_moves_and_the_step_is_closed():
    fp = house()
    wall, = shared_walls(fp, "room_1", "room_2")           # the kitchen into the hall
    new = push(fp, wall, 0.4)
    assert _wall_on(new, (7, 5.4), (11, 5.4)) and _wall_on(new, (0, 5), (7, 5))
    assert _wall_on(new, (7, 5), (7, 5.4))                 # the step
    assert not _wall_on(new, (7.3, 5), (10.7, 5))
    assert _area(new, "room_1") == pytest.approx(18.24 + 3.8 * 0.4, abs=0.02)
    assert _area(new, "room_2") == pytest.approx(14.04 - (3.8 + 0.2 - 0.1) * 0.4 - 0.0, abs=0.05)
    assert _no_overlaps(new)


def test_a_wall_cannot_go_through_the_whole_room():
    wall, = shared_walls(house(), "room_1", "room_2")
    with pytest.raises(ReshapeError):
        push(house(), wall, 1.4)


def test_a_strip_cut_off_a_room_becomes_a_new_room():
    fp = house()
    new, made = carve(fp, "room_0", (0, 0, 2.5, 5), "Bathroom 2")    # the left end of the living room
    assert _area(new, made) == pytest.approx(2.3 * 4.8, abs=0.02)
    assert _area(new, "room_0") == pytest.approx(32.64 - 2.5 * 4.8, abs=0.02)
    assert _wall_on(new, (2.5, 0), (2.5, 5))
    assert next(r for r in new.rooms if r.id == made).label == "Bathroom 2"
    assert made not in {r.id for r in fp.rooms}
    assert _no_overlaps(new)


def test_a_window_that_the_new_wall_would_cut_is_taken_out():
    new, _ = carve(house(), "room_0", (0, 0, 2.5, 5), "Office 2")    # the window is at x 1.5-4.5
    assert not any(o.kind == "window" and o.start.y == 0 and o.start.x == 1.5 for o in new.openings)
    assert len(new.openings) == len(house().openings) - 1
    _openings_on_walls(new)


def test_a_door_just_in_the_way_slides_along_its_wall():
    fp = house()
    new = push(fp, shared_walls(fp, "room_1", "room_2")[0], 0.35)     # the front door is at y 5.3-6.2
    door = next(o for o in new.openings if o.kind == "door" and o.start.x == 11.0)
    assert door.width_m == 0.9 and 5.46 <= door.start.y <= 5.5
    _openings_on_walls(new)


def test_a_corner_cut_out_of_a_room_gets_two_walls():
    fp = house()
    new, made = carve(fp, "room_0", (0, 3, 2.5, 5), "WC")
    assert _area(new, made) == pytest.approx(2.3 * 1.8, abs=0.02)
    assert _wall_on(new, (0, 3), (2.5, 3)) and _wall_on(new, (2.5, 3), (2.5, 5))
    assert _poly(new, "room_0").geom_type == "Polygon" and _no_overlaps(new)


def test_two_rooms_become_one_and_the_wall_and_its_door_go():
    new = join(house(), "room_0", "room_1", "Living Room")
    assert "room_1" not in {r.id for r in new.rooms}
    assert _area(new, "room_0") == pytest.approx(10.8 * 4.8, abs=0.05)
    assert not _wall_on(new, (7, 0.2), (7, 4.8)) and _wall_on(new, (0, 5), (11, 5))
    assert len(new.openings) == len(house().openings) - 1
    _openings_on_walls(new)


def test_rooms_that_do_not_touch_cannot_be_joined():
    with pytest.raises(ReshapeError, match="not next to"):
        join(house(), "room_0", "room_5")


def test_stairs_stay_where_they_are():
    from app.models import Point, Stair
    fp = house()
    fp.stairs = [Stair(polygon=[Point(x=5.6, y=1), Point(x=6.8, y=1), Point(x=6.8, y=4), Point(x=5.6, y=4)],
                       treads=12, tread_depth_m=0.27, width_m=1.2, room_id="room_0")]
    wall, = shared_walls(fp, "room_1", "room_0")
    with pytest.raises(ReshapeError, match="stair"):
        push(fp, wall, 1.0)


def test_every_result_still_makes_a_3d_model():
    from app.mesh.builder import build_glb
    fp = house()
    for new in (push(fp, shared_walls(fp, "room_1", "room_2")[0], 0.4),
                carve(fp, "room_0", (0, 3, 2.5, 5), "WC")[0], join(fp, "room_0", "room_1")):
        assert len(build_glb(new).glb) > 10_000
