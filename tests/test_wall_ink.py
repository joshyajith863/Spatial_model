"""Raster plans: walls followed along the drawing, open stretches read from it."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from app.cv.yolo_floorplan import extend_walls_along_ink, fill_line_gaps
from app.models import NormalizedFloorplan, Point, Wall

PPM = 50.0  # px per metre; walls 10 px = 0.2 m


def _paper():
    return np.full((400, 600, 3), 255, np.uint8)


def test_wall_cut_short_is_followed_to_its_drawn_end():
    img = _paper()
    cv2.rectangle(img, (50, 95), (500, 104), (40, 40, 40), -1)      # wall drawn 50..500
    cv2.rectangle(img, (250, 95), (300, 104), (255, 255, 255), -1)  # but hatching over 250..300
    for x in range(250, 300, 6):
        cv2.line(img, (x, 95), (x + 5, 104), (40, 40, 40), 2)
    cv2.rectangle(img, (510, 95), (560, 104), (170, 170, 170), -1)  # window glyph beyond the end
    (a, b, _), = extend_walls_along_ink([((60.0, 100.0), (200.0, 100.0), 10.0)], img)[0]
    assert a[0] <= 52                # back to the drawn start
    assert 495 <= b[0] <= 502        # across the hatching, stopped before the window


def test_blank_gap_stops_the_wall():
    img = _paper()
    cv2.rectangle(img, (50, 95), (200, 104), (40, 40, 40), -1)
    cv2.rectangle(img, (250, 95), (500, 104), (40, 40, 40), -1)  # a doorway 200..250
    (a, b, _), = extend_walls_along_ink([((60.0, 100.0), (150.0, 100.0), 10.0)], img)[0]
    assert 195 <= b[0] <= 202


def test_open_stretch_of_an_outer_wall_is_read_as_window_and_wall():
    h = 400
    img = _paper()
    # Outer wall at y=100 px; the model found 50..200 and a corner wall at x=500.
    cv2.rectangle(img, (50, 95), (500, 104), (40, 40, 40), -1)
    cv2.rectangle(img, (300, 96), (450, 103), (170, 170, 170), -1)  # glass 300..450
    cv2.rectangle(img, (55, 105), (495, 395), (231, 231, 231), -1)   # room fill inside
    cv2.rectangle(img, (495, 95), (504, 395), (40, 40, 40), -1)
    to_m = lambda x, y: Point(x=x / PPM, y=(h - y) / PPM)
    fp = NormalizedFloorplan(
        source_format="raster", bounds=(0, 0, 12, 8), rooms=[], openings=[],
        walls=[Wall(start=to_m(50, 100), end=to_m(200, 100), thickness_m=0.2),
               Wall(start=to_m(500, 100), end=to_m(500, 390), thickness_m=0.2)])
    walls, windows = fill_line_gaps(fp, img, PPM, h)
    assert windows == 1
    win = fp.openings[0]
    xs = sorted([win.start.x * PPM, win.end.x * PPM])
    assert abs(xs[0] - 300) <= 4 and abs(xs[1] - 450) <= 4
    assert walls >= 3  # wall before the glass, the glass's own wall, wall after it


def test_the_front_of_a_white_wardrobe_is_not_a_window():
    """White inside a grey room is a wardrobe, not the outside of the house."""
    h = 400
    img = np.full((400, 600, 3), 231, np.uint8)                          # a grey room
    cv2.rectangle(img, (265, 100), (298, 300), (255, 255, 255), -1)      # the wardrobe, 0.65 m deep
    cv2.rectangle(img, (255, 100), (264, 300), (40, 40, 40), -1)         # against a wall
    cv2.rectangle(img, (297, 100), (304, 300), (150, 150, 150), -1)      # its front
    to_m = lambda x, y: Point(x=x / PPM, y=(h - y) / PPM)
    walls = [Wall(start=to_m(300, 50), end=to_m(300, 100), thickness_m=0.2),
             Wall(start=to_m(100, 300), end=to_m(500, 300), thickness_m=0.2)]
    fp = NormalizedFloorplan(source_format="raster", bounds=(0, 0, 12, 8), rooms=[], openings=[], walls=walls)
    fill_line_gaps(fp, img, PPM, h)
    assert fp.openings == []
