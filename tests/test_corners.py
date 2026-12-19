"""Corner overhangs, doors across walls, windows on top of windows."""

import pytest

pytest.importorskip("shapely")

from app.models import NormalizedFloorplan, Opening, Point, Wall
from app.parsers.corners import (align_crossing_openings, merge_overlapping_windows,
                                 tidy, trim_overhangs)


def W(x0, y0, x1, y1, t=0.2):
    return Wall(start=Point(x=x0, y=y0), end=Point(x=x1, y=y1), thickness_m=t)


def fp(walls, openings=()):
    return NormalizedFloorplan(source_format="raster", bounds=(0, 0, 10, 10),
                               walls=list(walls), rooms=[], openings=list(openings))


def test_log_corner_overhangs_are_cut_to_a_clean_corner():
    # A box whose walls cross 0.4 m past every corner, like a log house.
    plan = fp([W(-0.4, 0, 6.4, 0), W(6, -0.4, 6, 4.4), W(6.4, 4, -0.4, 4), W(0, 4.4, 0, -0.4)])
    assert trim_overhangs(plan) == 8
    bottom, right, top, left = plan.walls
    # Each wall now ends at the outer face of the wall it meets (0.1 m past the centreline).
    assert (bottom.start.x, bottom.end.x) == pytest.approx((-0.1, 6.1))
    assert (right.start.y, right.end.y) == pytest.approx((-0.1, 4.1))
    assert (left.start.y, left.end.y) == pytest.approx((4.1, -0.1))


def test_tee_junctions_and_door_jambs_are_left_alone():
    plan = fp(
        [W(0, 0, 6, 0), W(3, 0, 3, 3),            # a tee: the partition ends on the wall
         W(0, 3, 2.2, 3), W(2, 3.5, 2, 2.0)],     # crossing stub 0.2 m past, but a door jamb
        [Opening(kind="door", start=Point(x=2.2, y=3), end=Point(x=3.0, y=3), width_m=0.8)],
    )
    trim_overhangs(plan)
    assert plan.walls[1].start.y == pytest.approx(0)      # tee untouched
    assert plan.walls[2].end.x == pytest.approx(2.2)      # jamb untouched


def test_a_door_across_a_wall_is_turned_along_it():
    plan = fp([W(5, 0, 5, 6)],
              [Opening(kind="door", start=Point(x=4.2, y=3), end=Point(x=6.0, y=3), width_m=1.8)])
    assert align_crossing_openings(plan) == 1
    door = plan.openings[0]
    assert door.start.x == pytest.approx(5) and door.end.x == pytest.approx(5)
    assert sorted([door.start.y, door.end.y]) == pytest.approx([2.4, 3.6])  # capped at 1.2 m
    assert door.wall_index == 0


def test_a_door_across_a_window_takes_its_stretch_and_windows_merge():
    plan = fp([W(10, 0, 10, 3), W(10, 8, 10, 10)], [
        Opening(kind="window", start=Point(x=10, y=3), end=Point(x=10, y=8), width_m=5),
        Opening(kind="window", start=Point(x=10, y=6), end=Point(x=10, y=7), width_m=1),
        Opening(kind="door", start=Point(x=9.2, y=3.6), end=Point(x=10.8, y=3.6), width_m=1.6),
    ])
    notes = tidy(plan)
    assert any("Merged 1" in n for n in notes) and any("Turned 1" in n for n in notes)
    window, door = plan.openings
    assert (window.kind, door.kind) == ("window", "door")
    assert sorted([door.start.y, door.end.y]) == pytest.approx([3.0, 4.2])   # pushed to the wall end
    assert sorted([window.start.y, window.end.y]) == pytest.approx([4.2, 8.0])


def test_a_doorway_ending_at_a_corner_is_not_turned():
    # The door's end reaches 0.1 m into the crossing wall (the wall's half
    # thickness): it ends at the corner, it does not cross the wall.
    plan = fp([W(0, 0, 6, 0), W(0, 0, 0, 4)],
              [Opening(kind="door", start=Point(x=-0.1, y=0), end=Point(x=0.9, y=0), width_m=1.0)])
    assert align_crossing_openings(plan) == 0
    assert plan.openings[0].end.y == pytest.approx(0)


def test_wall_stopping_short_is_extended_to_meet():
    from app.models import NormalizedFloorplan, Opening, Point, Wall
    from app.parsers.corners import close_gaps

    P = lambda x, y: Point(x=x, y=y)  # noqa: E731
    walls = [Wall(start=P(0, 0), end=P(10, 0), thickness_m=0.2),       # outer wall
             Wall(start=P(4, 0.4), end=P(4, 5), thickness_m=0.15),     # stops 0.3 m short
             Wall(start=P(7, 1.0), end=P(7, 5), thickness_m=0.15),     # 0.9 m: a doorway
             Wall(start=P(9, 0.45), end=P(9, 5), thickness_m=0.15)]    # short, but a door in it
    door = Opening(kind="door", start=P(8.9, 0.25), end=P(9.1, 0.25), width_m=0.2)
    fp = NormalizedFloorplan(source_format="raster", bounds=(0, 0, 10, 5), walls=walls,
                             rooms=[], openings=[door])
    assert close_gaps(fp) == 1
    assert fp.walls[1].start.y == pytest.approx(0.0)
    assert fp.walls[2].start.y == pytest.approx(1.0)
    assert fp.walls[3].start.y == pytest.approx(0.45)


def test_row_of_openings_is_bridged_into_one_wall():
    # Porch front: wall | door | 0.25 m | window | 0.1 m | door | corner wall.
    from app.parsers.corners import bridge_openings
    door1 = Opening(kind="door", start=Point(x=0, y=0), end=Point(x=1.0, y=0), width_m=1.0, wall_index=0)
    win = Opening(kind="window", start=Point(x=1.25, y=0), end=Point(x=2.0, y=0), width_m=0.75)
    door2 = Opening(kind="door", start=Point(x=2.1, y=0), end=Point(x=3.0, y=0), width_m=0.9)
    plan = fp([W(-2, 0, 0, 0), W(3.4, 0, 3.4, 3)], [door1, win, door2])
    added = bridge_openings(plan)
    assert added == 3  # 1.0-1.25, 2.0-2.1 and 3.0 to the corner wall
    assert win.wall_index is not None and door2.wall_index is not None
    corner = [w for w in plan.walls[2:] if max(w.start.x, w.end.x) > 3.2]
    assert corner and max(corner[0].start.x, corner[0].end.x) >= 3.4  # reaches the corner's centre


def test_wide_gaps_are_not_bridged():
    from app.parsers.corners import bridge_openings
    door = Opening(kind="door", start=Point(x=0, y=0), end=Point(x=1.0, y=0), width_m=1.0, wall_index=0)
    plan = fp([W(-2, 0, 0, 0), W(2.5, 0, 5, 0)], [door])
    assert bridge_openings(plan) == 0  # 1.5 m: a doorway the model did not find
