"""Small repairs between the model and the plan, each from a real scan that went wrong."""
import cv2
import numpy as np
import pytest

from app.cv.rooms import rooms_between
from app.cv.yolo_floorplan import drop_specks, window_segment


def box(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def test_a_window_lies_along_its_wall_not_across_it():
    # piers of a thick wall left and right; an inner wall ends at the window
    walls = [((0, 100), (200, 100), 30.0), ((300, 100), (500, 100), 30.0), ((250, 130), (250, 400), 10.0)]
    (ax, ay), (bx, by) = window_segment(box(204, 90, 297, 112), walls, ppm=50)
    assert ay == by == pytest.approx(100, abs=1)
    assert (ax, bx) == pytest.approx((200, 300), abs=1)              # from pier to pier


def test_a_wobbly_window_mask_gives_a_straight_window():
    mask = np.array([[210, 88], [290, 97], [291, 112], [209, 103]], np.float32)
    (_, ay), (_, by) = window_segment(mask, [((0, 100), (200, 100), 30.0)], ppm=50)
    assert ay == by


def test_a_window_in_a_slanted_wall_stays_slanted():
    d = np.array([np.cos(0.6), np.sin(0.6)])
    n = np.array([-d[1], d[0]]) * 8
    p, q = np.array([100, 100]) + d * 100, np.array([100, 100]) + d * 200
    (ax, ay), (bx, by) = window_segment(np.array([p + n, q + n, q - n, p - n], np.float32), [((100, 100), tuple(100 + d * 90), 16.0)], ppm=50)
    assert abs(np.arctan2(by - ay, bx - ax)) % np.pi == pytest.approx(0.6, abs=0.05)


def test_specks_inside_a_room_are_not_walls_but_piers_are():
    long = [((0, 0), (500, 0), 10.0), ((0, 0), (0, 400), 10.0)]
    speck = ((250, 200), (262, 200), 8.0)
    pier = ((500, 300), (500, 320), 10.0)
    windows = [((500, 100), (500, 298)), ((500, 322), (500, 400))]
    assert drop_specks([*long, speck, pier], windows, ppm=50) == [*long, pier]


def test_a_room_open_to_the_outside_keeps_its_door_corners():
    """No wall at the bottom: the floor mask gives the room, swings included."""
    walls = [((100, 100), (400, 100), 10.0), ((100, 100), (100, 400), 10.0), ((400, 100), (400, 400), 10.0)]
    floor = np.zeros((600, 600), np.uint8)
    floor[105:395, 105:395] = 255
    swing = np.zeros_like(floor)
    cv2.rectangle(swing, (330, 60), (394, 180), 255, -1)             # half of it lies outside the wall
    floor[swing > 0] = 0
    ring, = rooms_between(walls, [], floor, swing, floor, 400)
    assert cv2.contourArea(ring) == pytest.approx(290 * 290, rel=0.03)
    assert ring[:, 1].min() > 100                                     # and nothing beyond the wall


def test_a_chimney_line_is_not_followed_across_the_room():
    """The bars of a sauna bench beside a chimney block came out as wall."""
    from app.cv.yolo_floorplan import fill_line_gaps
    from app.models import NormalizedFloorplan, Point, Wall
    img = np.full((400, 600, 3), 255, np.uint8)
    for x in range(110, 300, 14):
        cv2.rectangle(img, (x, 180), (x + 9, 220), (40, 40, 40), -1)     # the bench
    cv2.rectangle(img, (320, 176), (420, 224), (40, 40, 40), -1)         # the chimney, 0.96 m deep

    def p(x, y):
        return Point(x=x / 50, y=(400 - y) / 50)
    plan = NormalizedFloorplan(source_format="raster", bounds=(0, 0, 12, 8), rooms=[], openings=[], walls=[
        Wall(start=p(320, 200), end=p(420, 200), thickness_m=0.96),
        *[Wall(start=p(x, 50), end=p(x, 350), thickness_m=0.2) for x in (100, 500)],
        *[Wall(start=p(100, y), end=p(500, y), thickness_m=0.2) for y in (50, 350)]])
    fill_line_gaps(plan, img, 50, 400)
    assert len(plan.walls) == 5


def test_a_door_across_a_gap_in_the_wall_line_is_turned_into_the_gap():
    """A double swing symbol, with a window ending on one side and wall on the other."""
    from app.models import NormalizedFloorplan, Opening, Point, Wall
    from app.parsers.corners import align_crossing_openings

    def door(y):
        return Opening(kind="door", start=Point(x=12.5, y=y), end=Point(x=14.3, y=y), width_m=1.8, confidence=0.86)
    plan = NormalizedFloorplan(source_format="raster", bounds=(0, 0, 15, 12), rooms=[],
                               walls=[Wall(start=Point(x=13.4, y=5), end=Point(x=13.4, y=7.3), thickness_m=0.2)],
                               openings=[door(7.8), Opening(kind="window", start=Point(x=13.4, y=10), end=Point(x=13.4, y=8.3), width_m=1.7)])
    assert align_crossing_openings(plan) == 1
    it = plan.openings[0]
    assert it.start.x == it.end.x == pytest.approx(13.4)
    assert sorted([it.start.y, it.end.y]) == pytest.approx([7.3, 8.3])
    # nothing on one side: no wall line to turn onto
    lone = plan.model_copy(update={"openings": [door(7.8)]})
    assert align_crossing_openings(lone) == 0


def test_a_door_does_not_take_a_gap_far_wider_than_its_symbol():
    from app.cv.yolo_floorplan import too_wide
    mask = np.zeros((400, 400), np.uint8)
    mask[100:145, 100:145] = 255
    assert too_wide(((100, 90), (100, 160)), mask)
    assert not too_wide(((98, 100), (150, 100)), mask)
    assert not too_wide(None, mask)


def test_open_ground_beside_the_house_is_not_a_room():
    """The model painted the empty paper in the corner of an L-shaped house as floor."""
    from app.cv.rooms import open_ground
    walls = [((100, 100), (300, 100), 10.0), ((100, 100), (100, 500), 10.0), ((300, 100), (300, 300), 10.0),
             ((300, 300), (500, 300), 10.0), ((500, 300), (500, 500), 10.0), ((100, 500), (500, 500), 10.0)]
    house = np.array([[105, 105], [295, 105], [295, 305], [495, 305], [495, 495], [105, 495]], np.float32)
    ground = box(306, 20, 560, 294)                                    # walls on two sides, in part
    carport = box(20, 400, 94, 494)                                    # one wall only, but small
    assert open_ground([house, ground, carport], walls, []) == [1]
