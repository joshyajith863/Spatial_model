"""Model wall mask -> wall lines: nothing the model found may be lost on the way."""
import cv2
import numpy as np
import pytest

from app.cv.raster import _paint, vectorize_walls


def drawn(shape, segs):
    return _paint(shape, segs) > 0


def kept(mask, segs):
    d = drawn(mask.shape, segs)
    m = mask > 0
    return (m & d).sum() / m.sum(), (m & d).sum() / d.sum()


def plan():
    """Thin inner walls (10 px) in an outer wall 34 px thick, broken up by windows."""
    m = np.zeros((600, 900), np.uint8)
    m[50:60, 300:700] = m[300:310, 100:800] = 255
    m[60:300, 300:310] = m[310:560, 500:510] = m[310:560, 650:660] = 255
    for x in (100, 260, 420, 590, 770):
        m[540:574, x:x + 45] = 255
    return m


def test_thick_piers_between_windows_are_kept():
    m = plan()
    segs = vectorize_walls(m, solid=True)
    recall, precision = kept(m, segs)
    assert recall > 0.97 and precision > 0.95
    piers = [s for s in segs if s[2] > 25]
    assert len(piers) == 5
    assert all(abs(a[1] - b[1]) < 1 for a, b, _ in piers)       # they lie along the outer wall


def test_blobs_are_still_dropped_when_the_mask_is_only_ink():
    assert not [s for s in vectorize_walls(plan()) if s[2] > 25]


@pytest.mark.parametrize("angle", [4, 12, 40])
def test_a_thick_slanted_wall_is_one_straight_wall(angle):
    m = plan()
    a = np.radians(angle)
    p, d = np.array([120.0, 440.0]), np.array([np.cos(a), -np.sin(a)]) * 330
    n = np.array([np.sin(a), np.cos(a)]) * 15
    only = np.zeros_like(m)
    cv2.fillPoly(only, [np.round([p + n, p + d + n, p + d - n, p - n]).astype(np.int32)], 255)
    only[m > 0] = 0
    segs = vectorize_walls(cv2.bitwise_or(m, only), solid=True)
    assert kept(only, segs)[0] > 0.9
    assert kept(cv2.bitwise_or(m, only), segs)[1] > 0.9


def test_two_parallel_walls_joined_at_the_end_stay_two():
    m = plan()
    m[330:520, 100:110] = m[330:520, 150:160] = 255
    m[330:362, 100:160] = 255
    segs = vectorize_walls(m, solid=True)
    recall, precision = kept(m, segs)
    assert precision > 0.93 and recall > 0.95
