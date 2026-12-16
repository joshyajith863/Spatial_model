"""Doors at a corner: each goes in its own wall's doorway (YOLO engine helpers)."""

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from app.cv.yolo_floorplan import (_doors_collide, _doorway_candidates, _on_wall_line,
                                   assign_doorways)

PPM = 50.0  # 0.2 m walls are 10 px thick


def corner_plan():
    """A room corner at (100, 100): a horizontal wall (y 95-105) with a
    doorway at x 110-160 and a vertical wall (x 95-105) with a doorway at
    y 160-210, both right next to the corner."""
    wall = np.zeros((400, 400), np.uint8)
    wall[95:105, 95:360] = 255
    wall[95:360, 95:105] = 255
    wall[95:105, 110:160] = 0    # doorway in the horizontal wall
    wall[160:210, 95:105] = 0    # doorway in the vertical wall
    return wall


def box(x0, y0, x1, y1):
    mask = np.zeros((400, 400), np.uint8)
    mask[y0:y1, x0:x1] = 255
    return mask


def test_two_doors_at_a_corner_land_on_different_walls():
    wall = corner_plan()
    # Door 1 swings down into the room from the horizontal doorway; door 2
    # swings right from the vertical one. Door 1's leaf lies along the
    # vertical wall, door 2's along the horizontal one.
    top_door = box(110, 105, 160, 155)
    side_door = box(105, 160, 155, 210)
    top, side = assign_doorways([top_door, side_door], wall, PPM)
    assert top is not None and side is not None
    (ax, ay), (bx, by) = top
    assert abs(ay - by) < 2 and abs(ay - 100) < 6           # horizontal, on y = 100
    assert sorted((ax, bx)) == pytest.approx([110, 159], abs=3)
    (ax, ay), (bx, by) = side
    assert abs(ax - bx) < 2 and abs(ax - 100) < 6           # vertical, on x = 100
    assert sorted((ay, by)) == pytest.approx([160, 209], abs=3)
    assert not _doors_collide(top, side, PPM)


def test_a_doorway_already_taken_is_not_given_twice():
    wall = corner_plan()
    door = box(110, 105, 160, 155)
    taken = ((110.0, 100.0), (159.0, 100.0))
    assert assign_doorways([door], wall, PPM, reserved=[taken]) == [None]


def test_walls_crossing_the_line_are_not_a_doorway():
    # Between two parallel walls a door's side sees "no wall, then a wall
    # across it": that is a room's span, not a doorway.
    wall = np.zeros((400, 400), np.uint8)
    wall[95:105, 50:350] = 255
    wall[175:185, 50:350] = 255
    door = box(200, 110, 240, 170)     # floating between them, sides 40 x 60 px
    sides = [(a, b) for _, a, b in _doorway_candidates(door, wall > 0, PPM)]
    vertical = [s for s in sides if abs(s[0][0] - s[1][0]) < 2]
    assert vertical == []


def test_collisions_and_wall_lines():
    a = ((100.0, 100.0), (150.0, 100.0))
    assert _doors_collide(a, ((140.0, 101.0), (190.0, 101.0)), PPM)        # overlap
    assert _doors_collide(a, ((160.0, 100.0), (200.0, 100.0)), PPM)        # 0.2 m apart
    assert not _doors_collide(a, ((200.0, 100.0), (250.0, 100.0)), PPM)    # 1 m apart
    assert not _doors_collide(a, ((100.0, 110.0), (100.0, 160.0)), PPM)    # perpendicular
    wall = corner_plan() > 0
    assert _on_wall_line(((110.0, 100.0), (159.0, 100.0)), wall, PPM)
    assert not _on_wall_line(((135.0, 120.0), (135.0, 170.0)), wall, PPM)  # in the room
