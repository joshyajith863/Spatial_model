"""Sanitary fixtures in raster plans, and the wet rooms they mark.

Plans draw a toilet bowl or washbasin as a small closed round outline
(~0.25-0.55 m), and a bathtub as a long box with rounded inside corners
(~0.55-0.95 x 1.2-1.9 m). Both are white regions enclosed by line work, so
they are read from the background, not the ink:

    round    area/bounding-rect well below 1 (a circle is 0.785), convex,
             not elongated
    bathtub  tub-sized, rounded (fill 0.80-0.97: a bed or table, square
             cornered, fills its rectangle)

A small room with a round fixture is a WC (<= WC_MAX_M2) or bathroom
(<= BATH_MAX_M2); a room up to TUB_ROOM_MAX_M2 with a bathtub is a bathroom.
Bigger rooms are left alone: round tables, plants and kitchen sinks live
there too. Only rooms without a label are named, so OCR labels win.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

ROUND_DIAMETER_M = (0.25, 0.55)
TUB_LONG_M = (1.1, 1.9)     # the tub's inner basin, drawn inside its rim
TUB_SHORT_M = (0.4, 0.95)
WC_MAX_M2 = 3.0
BATH_MAX_M2 = 9.0
TUB_ROOM_MAX_M2 = 12.0  # a "tub" in a bigger room is a sofa, table or bench


@dataclass
class Fixture:
    kind: str      # "round" (toilet bowl / basin) or "bathtub"
    x: float       # centre, pixel frame of the ink
    y: float
    size_m: float  # diameter (round) or length (bathtub)


def detect_fixtures(ink: np.ndarray, ppm: float) -> list[Fixture]:
    """Round fixtures and bathtubs in `ink` (`ppm` = pixels per metre there)."""
    if ppm <= 0 or not ink.any():
        return []
    d_lo, d_hi = ROUND_DIAMETER_M[0] * ppm, ROUND_DIAMETER_M[1] * ppm
    if d_lo < 5:
        return []  # too coarse: a bowl is a few pixels, so is text
    h, w = ink.shape
    background = (ink == 0).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(background, connectivity=4)
    found: list[Fixture] = []
    for label in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[label])
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            continue  # the paper around the drawing
        if max(bw, bh) > TUB_LONG_M[1] * ppm * 1.1:
            continue  # room-sized
        if area < 0.6 * (d_lo / 2) ** 2 * math.pi:
            continue
        mask = (labels[y:y + bh, x:x + bw] == label).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        if len(contour) < 5:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
        long_side, short_side = max(rw, rh), min(rw, rh)
        if short_side < 1:
            continue
        # Shape measures on the contour itself (pixel counts run a pixel wide
        # of it and push every small shape towards "rectangular").
        outline = cv2.contourArea(contour)
        fill = outline / (rw * rh)
        hull = cv2.contourArea(cv2.convexHull(contour))
        solidity = outline / hull if hull > 0 else 0.0
        cx, cy = (float(v) for v in centroids[label])

        diameter = math.sqrt(4.0 * area / math.pi)
        if (d_lo <= diameter <= d_hi and long_side / short_side <= 1.8
                and fill <= 0.84 and solidity >= 0.9):
            found.append(Fixture("round", cx, cy, round(diameter / ppm, 2)))
            continue
        if (TUB_LONG_M[0] * ppm <= long_side <= TUB_LONG_M[1] * ppm
                and TUB_SHORT_M[0] * ppm <= short_side <= TUB_SHORT_M[1] * ppm
                and 0.80 <= fill <= 0.97 and solidity >= 0.93):
            found.append(Fixture("bathtub", cx, cy, round(long_side / ppm, 2)))
    return found


def label_wet_rooms(rooms, fixtures: list[Fixture], to_plan) -> dict[str, str]:
    """Name unlabelled rooms that hold fixtures. Returns {room_id: label}.

    Several bathrooms get numbered labels ("Bathroom", "Bathroom 2") so a
    query can still pick one out.
    """
    from shapely.geometry import Point as ShapelyPoint, Polygon

    shapes = []
    for room in rooms:
        poly = Polygon([(p.x, p.y) for p in room.polygon])
        if not poly.is_valid:
            poly = poly.buffer(0)
        shapes.append((room, poly))

    held: dict[str, set[str]] = {}
    for fixture in fixtures:
        px, py = to_plan(fixture.x, fixture.y)
        point = ShapelyPoint(px, py)
        for room, poly in shapes:
            if not poly.is_empty and poly.contains(point):
                held.setdefault(room.id, set()).add(fixture.kind)
                break

    named: dict[str, str] = {}
    counts: dict[str, int] = {}
    taken = {r.label for r in rooms if r.label}
    for room, _ in shapes:
        kinds = held.get(room.id)
        if room.label or not kinds:
            continue
        if "bathtub" in kinds and room.area_m2 <= TUB_ROOM_MAX_M2:
            base = "Bathroom"
        elif room.area_m2 <= WC_MAX_M2:
            base = "WC"
        elif room.area_m2 <= BATH_MAX_M2:
            base = "Bathroom"
        else:
            continue
        counts[base] = counts.get(base, 0) + 1
        label = base if counts[base] == 1 else f"{base} {counts[base]}"
        while label in taken:
            counts[base] += 1
            label = f"{base} {counts[base]}"
        room.label = label
        room.label_source = "fixtures"
        room.label_confidence = 0.75 if base == "Bathroom" and "bathtub" in kinds else 0.65
        found = " and ".join(sorted(
            {"round": "a toilet/basin", "bathtub": "a bathtub"}[k] for k in kinds))
        room.label_reason = f"{found} drawn in a {room.area_m2:.1f} m² room"
        taken.add(label)
        named[room.id] = label
    return named


def fixtures_to_plan(fixtures: list[Fixture], to_plan, rooms):
    """The fixtures in plan metres, each tagged with the room holding it."""
    from shapely.geometry import Point as ShapelyPoint, Polygon

    from app.models import Fixture as PlanFixture, Point

    shapes = []
    for room in rooms:
        if len(room.polygon) < 3:
            continue
        poly = Polygon([(p.x, p.y) for p in room.polygon])
        shapes.append((room.id, poly if poly.is_valid else poly.buffer(0)))
    out = []
    for fixture in fixtures:
        x, y = to_plan(fixture.x, fixture.y)
        here = ShapelyPoint(x, y)
        room_id = next((rid for rid, poly in shapes if poly.contains(here)), None)
        out.append(PlanFixture(kind=fixture.kind, center=Point(x=round(x, 3), y=round(y, 3)),
                               size_m=fixture.size_m, room_id=room_id))
    return out
