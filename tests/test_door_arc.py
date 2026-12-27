"""The drawn swing arc tells where a door's hinge is, and so which side the doorway is on."""
import cv2
import numpy as np
import pytest

from app.cv.door_arc import drawn_hinge, off_hinge
from app.cv.yolo_floorplan import assign_doorways, place_leftovers
from tests.test_doorways import PPM, box


def swing(hinge, sx, sy, r=40):
    """A pencil door: the leaf, and a quarter arc of radius r. (sx, sy): into which corner."""
    ink = np.zeros((400, 400), np.uint8)
    cv2.line(ink, hinge, (hinge[0], hinge[1] + sy * r), 255, 1)
    a = np.linspace(0, np.pi / 2, 60)
    arc = np.stack([hinge[0] + sx * r * np.cos(a), hinge[1] + sy * r * np.sin(a)], 1)
    cv2.polylines(ink, [np.round(arc).astype(np.int32)], False, 255, 1)
    return ink


@pytest.mark.parametrize("hinge, sx, sy", [((150, 150), 1, 1), ((190, 150), -1, 1), ((150, 190), 1, -1), ((190, 190), -1, -1)])
def test_the_hinge_is_where_the_arc_turns_round(hinge, sx, sy):
    found = drawn_hinge(swing(hinge, sx, sy), box(150, 150, 191, 191))
    assert found == pytest.approx(hinge, abs=2)


def test_no_clear_arc_gives_no_hinge():
    assert drawn_hinge(np.zeros((400, 400), np.uint8), box(150, 150, 190, 190)) is None
    assert drawn_hinge(np.full((400, 400), 255, np.uint8), box(150, 150, 190, 190)) is None      # hatched over
    assert drawn_hinge(swing((150, 150), 1, 1), box(150, 150, 190, 270)) is None                 # a double swing


def test_the_doorway_touches_the_hinge():
    symbol = box(150, 150, 190, 190)
    assert off_hinge(((150.0, 150.0), (150.0, 190.0)), symbol, (190.0, 190.0))
    assert not off_hinge(((150.0, 193.0), (190.0, 193.0)), symbol, (190.0, 190.0))
    assert not off_hinge(((150.0, 150.0), (150.0, 190.0)), symbol, None)


def test_a_wc_door_beside_an_open_hall_goes_on_the_wall_at_its_hinge():
    """Hand-drawn plan: the gap on the left was the open hall; the hinge is bottom right."""
    wall = np.zeros((400, 400), np.uint8)
    wall[125:135, 40:300] = 255                            # a wall above
    wall[195:205, 145:300] = 255                           # the WC wall, its doorway read as solid
    wall[195:380, 145:155] = 255                           # and the wall going down from it: a gap in line above
    door = box(150, 150, 191, 191)
    (a, b), = assign_doorways([door], wall, PPM)
    assert a[0] == b[0]                                    # without the hinge: across the hall
    (a, b), = place_leftovers([door], [(a, b)], [], wall, PPM, hinges=[(190.0, 190.0)])
    assert a[1] == pytest.approx(200, abs=2) and b[1] == pytest.approx(200, abs=2)
    assert assign_doorways([door], wall, PPM, hinges=[(190.0, 190.0)]) == [None]
