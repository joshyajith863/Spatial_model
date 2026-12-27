"""Reading a plan in several looks and putting them together (no real model needed)."""
import cv2
import numpy as np

from app.cv.looks import Seen, _Array, _Boxes, _Masks, look

NAMES = {0: "floor", 1: "wall", 2: "door", 3: "window"}


class Eyes:
    """Sees black as wall and green as door, but nothing thinner than 2 px at its own size."""

    def __init__(self, blind_when_mirrored=False):
        self.sizes, self.blind = [], blind_when_mirrored

    def predict(self, bgr, imgsz, conf, **_):
        self.sizes.append((bgr.shape[:2], imgsz))
        f = imgsz / max(bgr.shape[:2])
        small = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        masks, xy, cls = [], [], []
        dark = (small.max(2) < 90).astype(np.uint8)
        if dark.any():
            masks.append(cv2.resize(dark, bgr.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(np.float32))
            xy.append(np.zeros((4, 2), np.float32))
            cls.append(1)
        green = ((bgr[:, :, 1] > 150) & (bgr[:, :, 0] < 90)).astype(np.uint8)
        if not (self.blind and len(self.sizes) == 4):
            for c in cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                one = np.zeros(green.shape, np.uint8)
                cv2.fillPoly(one, [c], 1)
                masks.append(one.astype(np.float32))
                xy.append(c.reshape(-1, 2).astype(np.float32))
                cls.append(2)
        if not masks:
            return [Seen(None, None, NAMES)]
        return [Seen(_Masks(_Array(np.stack(masks)), xy), _Boxes(_Array(np.array(cls)), _Array(np.full(len(cls), 0.9))), NAMES)]


def sheet():
    """A small drawing low on the right of a big white sheet."""
    img = np.full((1600, 1600, 3), 255, np.uint8)
    cv2.rectangle(img, (900, 1000), (1400, 1400), (0, 0, 0), 9)
    cv2.line(img, (1150, 1000), (1150, 1400), (0, 0, 0), 3)       # a thin inner wall
    cv2.rectangle(img, (1000, 1100), (1040, 1140), (0, 255, 0), -1)
    return img


def masks(seen, kind):
    m = [d for d, c in zip(seen.masks.data.numpy(), seen.boxes.cls.numpy()) if NAMES[int(c)] == kind]
    return m


def test_a_small_drawing_on_a_big_sheet_is_read_again_from_close_by():
    eyes = Eyes()
    seen = look(eyes, sheet(), lambda r: dict(NAMES), conf=0.25, imgsz=640)
    assert max(eyes.sizes[-1][0]) < 900                              # it cut the drawing out
    wall = masks(seen, "wall")[0]
    assert wall.shape == (1600, 1600)
    assert wall[1200, 1150] and wall[1000, 1300]                      # the thin wall is there, in place
    assert not wall[500, 500]


def test_a_door_seen_in_every_look_is_one_door_in_its_place():
    seen = look(Eyes(), sheet(), lambda r: dict(NAMES), conf=0.25, imgsz=640)
    doors = masks(seen, "door")
    assert len(doors) == 1 and doors[0][1120, 1020]
    ys, xs = np.nonzero(doors[0])
    assert abs(xs.min() - 1000) <= 2 and abs(xs.max() - 1040) <= 2      # also from the mirrored look


def test_nothing_seen_is_not_an_error():
    seen = look(Eyes(), np.full((400, 400, 3), 255, np.uint8), lambda r: dict(NAMES), conf=0.25, imgsz=640)
    assert seen.masks is None


class Unsure(Eyes):
    """A wall seen faintly right through a doorway, and strongly beside it."""

    def predict(self, bgr, imgsz, conf, **_):
        h, w = bgr.shape[:2]
        sure, faint, door = (np.zeros((h, w), np.float32) for _ in range(3))
        sure[95:105, 20:180] = sure[95:105, 220:380] = 1
        faint[95:105, 180:220] = 1
        door[90:140, 180:220] = 1
        xy = [np.zeros((4, 2), np.float32)] * 2 + [np.array([[180, 90], [220, 90], [220, 140], [180, 140]], np.float32)]
        return [Seen(_Masks(_Array(np.stack([sure, faint, door])), xy),
                     _Boxes(_Array(np.array([1, 1, 2])), _Array(np.array([0.9, 0.2, 0.9]))), NAMES)]


def test_a_doorway_is_not_filled_by_faint_wall():
    seen = look(Unsure(), np.full((300, 400, 3), 255, np.uint8), lambda r: dict(NAMES), conf=0.25, imgsz=640,
                looks=((1.0, False),))
    wall = masks(seen, "wall")[0]
    assert wall[100, 100] and wall[100, 300] and not wall[100, 200]


class ShortSighted(Eyes):
    """Misses the top part of the drawing when it sees the whole sheet (a faint pencil porch)."""

    def predict(self, bgr, imgsz, conf, **kw):
        result, = super().predict(bgr, imgsz, conf, **kw)
        if bgr.shape[0] == 1600 and result.masks is not None:
            for m, c in zip(result.masks.data.numpy(), result.boxes.cls.numpy()):
                if c == 1:
                    m[:1200] = 0
        return [result]


def test_the_cut_out_grows_when_the_drawing_runs_over_its_edge():
    seen = look(ShortSighted(), sheet(), lambda r: dict(NAMES), conf=0.25, imgsz=640)
    wall = masks(seen, "wall")[0]
    assert wall[1000, 1000] and wall[1100, 900]          # the top wall, 200 px above what was first seen
