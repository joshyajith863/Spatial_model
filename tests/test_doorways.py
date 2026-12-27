"""Doors at a corner: each goes in its own wall's doorway (YOLO engine helpers)."""

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from app.cv.yolo_floorplan import (_doors_collide, _doorway_candidates, _on_wall_line,
                                   assign_doorways, at_least_symbol, place_leftovers)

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


def test_a_door_whose_doorway_was_read_as_solid_wall_goes_on_that_wall():
    """The closet door of a real plan: its own wall came out solid, so it was put in
    the doorway of the door beside it."""
    wall = corner_plan()
    wall[160:210, 95:105] = 255                             # the side doorway is filled in
    closet, gap = box(106, 114, 146, 154), ((110.0, 100.0), (160.0, 100.0))
    ((ax, ay), (bx, by)), = place_leftovers([closet], [((106.0, 100.0), (146.0, 100.0))], [gap], wall, PPM)
    assert ax == pytest.approx(100, abs=2) and bx == pytest.approx(100, abs=2)   # the middle of the wall
    assert sorted((ay, by)) == pytest.approx([114, 154], abs=3)


def test_a_door_in_nobodys_way_stays():
    """Its leaf rests against a solid wall, but its place is its own (the WC of the log house)."""
    wall = corner_plan()
    wall[160:210, 95:105] = 255
    own = ((110.0, 158.0), (150.0, 158.0))
    assert place_leftovers([box(106, 114, 146, 154)], [own], [((110.0, 100.0), (160.0, 100.0))], wall, PPM) == [own]


def test_a_colliding_door_with_no_wall_beside_it_stays():
    own = ((200.0, 200.0), (250.0, 200.0))
    assert place_leftovers([box(200, 200, 250, 250)], [own], [own], corner_plan(), PPM) == [own]


def test_the_two_leaves_of_a_double_door_stay_together():
    wall = corner_plan()
    wall[160:210, 95:105] = 255
    wall[95:105, 106:186] = 0                               # one wide doorway for both leaves
    left, right = ((106.0, 100.0), (146.0, 100.0)), ((146.0, 100.0), (186.0, 100.0))
    assert place_leftovers([box(106, 106, 146, 146)], [left], [right], wall, PPM, [box(146, 106, 186, 146)]) == [left]
    # the same two spots, but the other door opens to the other side: not a pair
    moved, = place_leftovers([box(106, 106, 146, 146)], [left], [right], wall, PPM, [box(146, 54, 186, 94)])
    assert moved != left


def test_a_door_is_as_wide_as_its_symbol():
    """Half its doorway was read as wall: 0.4 m of door for a 1 m swing."""
    wall = box(50, 95, 300, 105)
    a, b = at_least_symbol(((130.0, 100.0), (150.0, 100.0)), box(110, 105, 160, 155), wall)
    assert (a, b) == (pytest.approx((110, 100), abs=1), pytest.approx((160, 100), abs=1))
    # nearly right already, or beside its symbol: left alone
    for seg in (((112.0, 100.0), (155.0, 100.0)), ((200.0, 100.0), (215.0, 100.0))):
        assert at_least_symbol(seg, box(110, 105, 160, 155), wall) == seg
    # and only over wall, never out into the open
    a, b = at_least_symbol(((130.0, 100.0), (150.0, 100.0)), box(110, 105, 160, 155), box(50, 95, 130, 105))
    assert (a[0], b[0]) == (pytest.approx(110, abs=1), pytest.approx(150, abs=1))
    # the mask may be blank inside the symbol, as long as the wall carries on right after it
    around = box(50, 95, 110, 105) | box(160, 95, 300, 105)
    a, b = at_least_symbol(((130.0, 100.0), (150.0, 100.0)), box(110, 105, 160, 155), around)
    assert (a[0], b[0]) == (pytest.approx(110, abs=1), pytest.approx(160, abs=1))


def test_solid_wall_behind_the_symbol_beats_a_half_open_line():
    """A hand-drawn plan: the bathroom door stood out into the hall, on a line that only
    touched a wall at one end, though its symbol stands against the bathroom wall."""
    wall = np.zeros((400, 400), np.uint8)
    wall[20:380, 95:105] = 255                              # the bathroom wall, solid
    wall[155:165, 20:105] = 255                             # the wall that ends at it
    wall[155:165, 230:380] = 255                            # another wall further on, in line
    (a, b), = assign_doorways([box(106, 114, 146, 154)], wall, PPM)
    assert a[0] == pytest.approx(100, abs=2) and b[0] == pytest.approx(100, abs=2)


def test_a_door_is_not_placed_diagonally_beside_a_straight_wall():
    wall = corner_plan()
    wall[95:105, 110:160] = 255                             # its doorway came out solid
    slanted = ((112.0, 103.0), (150.0, 140.0))
    (a, b), = place_leftovers([box(112, 106, 152, 146)], [slanted], [], wall[:, :] * (np.arange(400) > 108), PPM)
    assert a[1] == pytest.approx(100, abs=2) and b[1] == pytest.approx(100, abs=2)
