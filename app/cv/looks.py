"""Look at a plan several times and put together what the model saw.

One pass squeezes the whole sheet into 640 px: a small drawing on a big sheet, or thin
walls, are lost. So the drawing is found first, cut out, and read again larger and
mirrored. Walls and floors are averaged pixel by pixel; doors and windows seen in
several looks are matched and counted once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

LOOKS = ((1.0, False), (1.5, False), (1.25, True))   # (times the model's own size, mirrored)
FAINT = 0.1            # confidence asked of a single look; the looks together decide
CROP_GAIN = 0.85       # cut the drawing out when it is smaller than this share of the sheet
GROW, GROW_ROUNDS = 0.2, 3    # how much the cut-out grows when the drawing runs over its edge
SAME = 0.35            # overlap that makes two finds the same door or window
DOOR_WALL = 0.45       # inside a door symbol, wall must be this certain
WALL_SHARE = 0.6       # a wall or floor pixel needs this share of `conf`, averaged over the looks


@dataclass
class _Array:
    """The two calls made on a torch tensor, for a numpy array."""
    a: np.ndarray

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def __len__(self):
        return len(self.a)


@dataclass
class _Masks:
    data: _Array
    xy: list


@dataclass
class _Boxes:
    cls: _Array
    conf: _Array

    def __len__(self):
        return len(self.cls)


@dataclass
class Seen:
    """Same shape as an ultralytics result, as far as this project reads one."""
    masks: _Masks | None
    boxes: _Boxes | None
    names: dict | None = None
    looks: int = 1


@dataclass
class _Find:
    kind: str
    index: int
    score: float
    polygon: np.ndarray
    box: tuple[int, int, int, int]
    mask: np.ndarray            # within box
    votes: dict[int, float] = field(default_factory=dict)


def _finds(result, lookup, move) -> tuple[list[_Find], list[tuple[str, float, np.ndarray]]]:
    """Doors and windows one by one; walls and floors as masks."""
    single, areas = [], []
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return single, areas
    data = result.masks.data.cpu().numpy()
    for mask, polygon, cls, conf in zip(data, result.masks.xy, result.boxes.cls.cpu().numpy().astype(int),
                                        result.boxes.conf.cpu().numpy()):
        kind = lookup.get(int(cls))
        if kind in ("wall", "floor"):
            areas.append((kind, float(conf), mask > 0.5))
        elif kind and len(polygon) >= 3:
            pts = move(np.asarray(polygon, np.float32).reshape(-1, 2))
            x0, y0 = np.floor(pts.min(0)).astype(int)
            x1, y1 = np.ceil(pts.max(0)).astype(int) + 1
            small = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(small, [np.round(pts - (x0, y0)).astype(np.int32)], 1)
            single.append(_Find(kind, int(cls), float(conf), pts, (x0, y0, x1, y1), small))
    return single, areas


def _overlap(a: _Find, b: _Find) -> float:
    x0, y0 = max(a.box[0], b.box[0]), max(a.box[1], b.box[1])
    x1, y1 = min(a.box[2], b.box[2]), min(a.box[3], b.box[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    ma = a.mask[y0 - a.box[1]:y1 - a.box[1], x0 - a.box[0]:x1 - a.box[0]]
    mb = b.mask[y0 - b.box[1]:y1 - b.box[1], x0 - b.box[0]:x1 - b.box[0]]
    both = int(np.logical_and(ma, mb).sum())
    return both / max(1, int(a.mask.sum()) + int(b.mask.sum()) - both)


def _grown(box, seen: list[np.ndarray], w: int, h: int):
    """The cut-out, wider on every side that something runs over."""
    x0, y0, x1, y1 = box
    step = int(GROW * max(x1 - x0, y1 - y0))
    edge = 3
    left, top = (any(m[:, :edge].any() for m in seen), any(m[:edge].any() for m in seen))
    right, bottom = (any(m[:, -edge:].any() for m in seen), any(m[-edge:].any() for m in seen))
    return (max(0, x0 - step * left), max(0, y0 - step * top), min(w, x1 + step * right), min(h, y1 + step * bottom))


def look(model, bgr: np.ndarray, lookup_of, conf: float, imgsz: int, looks=LOOKS) -> Seen:
    """`lookup_of(result)` gives class index -> floor / wall / door / window."""
    h, w = bgr.shape[:2]
    maps = {k: np.zeros((h, w), np.float32) for k in ("floor", "wall")}
    kept: list[_Find] = []
    box = (0, 0, w, h)
    names, index = None, {"floor": 0, "wall": 1}
    faint = min(FAINT, conf)

    def once(area, size, mirrored):
        nonlocal names
        x0, y0, x1, y1 = area
        view = bgr[y0:y1, x0:x1]
        view = np.ascontiguousarray(view[:, ::-1] if mirrored else view)
        result = model.predict(view, imgsz=size, conf=faint, retina_masks=True, verbose=False)[0]
        names = getattr(result, "names", None)
        lookup = lookup_of(result)
        for i, kind in lookup.items():
            if kind in index:
                index[kind] = i

        def move(pts):
            pts = pts.copy()
            if mirrored:
                pts[:, 0] = (x1 - x0) - pts[:, 0]
            return pts + (x0, y0)

        single, areas = _finds(result, lookup, move)
        layer = {}
        for kind, score, mask in areas:
            m = mask.astype(np.float32) * score
            layer[kind] = np.maximum(layer[kind], m) if kind in layer else m
        for kind, m in layer.items():
            if m.shape != (y1 - y0, x1 - x0):
                m = cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
            layer[kind] = m[:, ::-1] if mirrored else m
        return single, layer

    done = []
    first = once(box, imgsz, False)
    strong = np.zeros((h, w), bool)
    for m in first[1].values():
        strong |= m >= conf
    ys, xs = np.nonzero(strong)
    if xs.size:
        pad = int(0.04 * max(h, w))
        near = (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
                min(w, int(xs.max()) + 1 + pad), min(h, int(ys.max()) + 1 + pad))
        if max(near[2] - near[0], near[3] - near[1]) < CROP_GAIN * max(h, w):
            box = near
    # The first look can miss a faint part. Walls running over the edge of the cut-out
    # tell: make it larger on that side and look again.
    again = None
    for _ in range(GROW_ROUNDS):
        if box == (0, 0, w, h):
            break
        again = once(box, imgsz, False)
        grown = _grown(box, [m >= conf for m in again[1].values()], w, h)
        if grown == box:
            break
        box, again = grown, None
    for times, mirrored in looks:
        size = int(round(imgsz * times / 32) * 32)
        whole = box == (0, 0, w, h)
        plain = times == 1.0 and not mirrored
        ready = (first if whole else again) if plain else None
        done.append(ready or once(box, size, mirrored))

    x0, y0, x1, y1 = box
    for n, (single, layer) in enumerate(done):
        for kind, m in layer.items():
            maps[kind][y0:y1, x0:x1] += m / len(done)
        for find in single:
            twin = max((k for k in kept if k.kind == find.kind and n not in k.votes),
                       key=lambda k: _overlap(k, find), default=None)
            if twin is not None and _overlap(twin, find) >= SAME:
                twin.votes[n] = find.score
                if find.score > twin.score:
                    twin.score, twin.polygon, twin.box, twin.mask = find.score, find.polygon, find.box, find.mask
            else:
                find.votes[n] = find.score
                kept.append(find)

    masks, polygons, classes, scores = [], [], [], []
    for find in kept:                           # a doorway is an opening: faint wall there is none
        if find.kind == "door" and sum(find.votes.values()) / len(done) >= conf:
            x0, y0 = max(0, find.box[0]), max(0, find.box[1])
            part = maps["wall"][y0:find.box[3], x0:find.box[2]]
            inside = find.mask[y0 - find.box[1]:, x0 - find.box[0]:][:part.shape[0], :part.shape[1]]
            part[(inside > 0) & (part < DOOR_WALL)] = 0
    for kind, m in maps.items():
        on = m >= WALL_SHARE * conf
        if on.any():
            masks.append(on.astype(np.uint8))
            polygons.append(np.zeros((0, 2), np.float32))
            classes.append(index[kind])
            scores.append(1.0)
    for find in kept:
        score = sum(find.votes.values()) / len(done)
        if score < conf * 0.8:
            continue
        full = np.zeros((h, w), np.uint8)
        cv2.fillPoly(full, [np.round(find.polygon).astype(np.int32)], 1)
        masks.append(full)
        polygons.append(find.polygon)
        classes.append(find.index)
        scores.append(score)
    if not masks:
        return Seen(None, None, names, len(done))
    return Seen(_Masks(_Array(np.stack(masks)), polygons),
                _Boxes(_Array(np.array(classes)), _Array(np.array(scores, np.float32))), names, len(done))
