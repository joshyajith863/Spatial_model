"""Where a door's hinge is, read from its swing arc in the drawing.

A door symbol fills a square: the leaf along one side, the doorway along another, and a
quarter arc round the corner where they meet: the hinge. So the doorway is one of the two
sides at the hinge. On 299 labelled CubiCasa5K doors with a clear arc this held for 298.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

ARC_DRAWN = 0.8        # share of the arc that must be ink
ARC_LEAD = 0.15        # and this much more than from any other corner
SQUARE = 1.5           # longer than this: two leaves, or not a swing
RADII = (0.86, 0.9, 0.94, 0.98, 1.02)
ANGLES = np.radians(np.linspace(12, 78, 40))


def drawn_hinge(ink: np.ndarray, mask: np.ndarray) -> tuple[float, float] | None:
    """The hinge corner of the symbol in `mask`, or None when no arc shows it clearly."""
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 12 or max(w, h) > SQUARE * min(w, h):
        return None
    pad = 9
    x0, y0 = max(0, x - pad), max(0, y - pad)
    near = (ink[y0:y + h + pad, x0:x + w + pad] > 0).astype(np.uint8)
    reach = max(1, round(0.035 * max(w, h)))
    near = cv2.dilate(near, np.ones((2 * reach + 1,) * 2, np.uint8))
    right, bottom = x + w - 1, y + h - 1
    found = []
    for cx, cy, sx, sy in ((x, y, 1, 1), (right, y, -1, 1), (x, bottom, 1, -1), (right, bottom, -1, -1)):
        best = 0.0
        for r in RADII:
            px = np.round(cx + sx * np.cos(ANGLES) * w * r).astype(int) - x0
            py = np.round(cy + sy * np.sin(ANGLES) * h * r).astype(int) - y0
            ok = (px >= 0) & (py >= 0) & (px < near.shape[1]) & (py < near.shape[0])
            best = max(best, near[py[ok], px[ok]].sum() / len(ANGLES))
        found.append((best, (float(cx), float(cy))))
    found.sort(reverse=True)
    if found[0][0] < ARC_DRAWN or found[0][0] - found[1][0] < ARC_LEAD:
        return None
    return found[0][1]


def off_hinge(segment, mask: np.ndarray, hinge) -> bool:
    """Is this doorway on a side of the symbol that does not touch the hinge?"""
    if segment is None or hinge is None:
        return False
    (ax, ay), (bx, by) = segment
    length = math.hypot(bx - ax, by - ay)
    if length < 1e-6:
        return False
    away = abs((hinge[0] - ax) * (by - ay) - (hinge[1] - ay) * (bx - ax)) / length
    _, _, w, h = cv2.boundingRect(mask)
    return away > 0.5 * min(w, h)
