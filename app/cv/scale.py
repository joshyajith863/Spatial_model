"""
Two-point scale calibration for raster plans (WORKPLAN Phase 2).

A raster plan has no units. The parser guesses `pixels_per_meter` from median
wall thickness unless the caller supplies it, and every exported coordinate is
`px / ppm`. That makes the whole floorplan a *linear* function of the guess, so
once a human measures one known dimension on the image (two clicks + a real
length) the existing geometry can be rescaled directly — no re-parse, no model
run, and the room/opening topology is preserved exactly.

    pixels_per_meter_from_points(a, b, distance_m)  -> new px/m
    rescale_floorplan(floorplan, new_ppm)           -> corrected floorplan

Areas scale with the square of the length factor; that is why a 10% scale error
is a 21% area error, and why calibration is the highest-value fix in the pipeline.
"""
from __future__ import annotations

import math

from app.models import NormalizedFloorplan, Point, Wall

MIN_PPM = 1.0
MAX_PPM = 5000.0
MIN_DISTANCE_M = 0.05


def pixels_per_meter_from_points(
    point_a: tuple[float, float],
    point_b: tuple[float, float],
    distance_m: float,
) -> float:
    """New px/m from two image points and the real distance between them.

    Points are in the source image's pixel space (y-down, as the browser sees it).
    """
    if distance_m <= MIN_DISTANCE_M:
        raise ValueError(f"distance_m must be greater than {MIN_DISTANCE_M} m")
    dx = float(point_b[0]) - float(point_a[0])
    dy = float(point_b[1]) - float(point_a[1])
    pixel_distance = math.hypot(dx, dy)
    if pixel_distance <= 0:
        raise ValueError("The two calibration points are identical")
    ppm = pixel_distance / float(distance_m)
    if not (MIN_PPM <= ppm <= MAX_PPM):
        raise ValueError(
            f"Implausible scale: {ppm:.2f} px/m (allowed {MIN_PPM:g}-{MAX_PPM:g}). "
            "Check the measured distance and the clicked points."
        )
    return ppm


def rescale_floorplan(floorplan: NormalizedFloorplan, pixels_per_meter: float) -> NormalizedFloorplan:
    """Return a copy of `floorplan` measured at `pixels_per_meter`.

    Coordinates, opening widths and room areas are all rescaled; ids, labels,
    wall matches and the door/window split are untouched.
    """
    if pixels_per_meter <= 0:
        raise ValueError("pixels_per_meter must be positive")
    if not (MIN_PPM <= pixels_per_meter <= MAX_PPM):
        raise ValueError(
            f"Implausible scale: {pixels_per_meter:.2f} px/m "
            f"(allowed {MIN_PPM:g}-{MAX_PPM:g})"
        )

    previous = floorplan.pixels_per_meter
    if previous is None or previous <= 0:
        raise ValueError(
            "This floorplan carries no raster scale (DXF coordinates are already metres)."
        )

    factor = float(previous) / float(pixels_per_meter)
    area_factor = factor * factor

    def point(p: Point) -> Point:
        return Point(x=p.x * factor, y=p.y * factor)

    walls = [
        Wall(start=point(w.start), end=point(w.end),
             thickness_m=None if w.thickness_m is None else round(w.thickness_m * factor, 4))
        for w in floorplan.walls
    ]
    rooms = [
        room.model_copy(update={
            "polygon": [point(p) for p in room.polygon],
            "area_m2": round(room.area_m2 * area_factor, 3),
        })
        for room in floorplan.rooms
    ]
    openings = [
        opening.model_copy(update={
            "start": point(opening.start),
            "end": point(opening.end),
            "width_m": round(opening.width_m * factor, 3),
        })
        for opening in floorplan.openings
    ]

    stairs = [
        stair.model_copy(update={
            "polygon": [point(p) for p in stair.polygon],
            "tread_depth_m": round(stair.tread_depth_m * factor, 3),
            "width_m": round(stair.width_m * factor, 3),
        })
        for stair in floorplan.stairs
    ]

    # Drop the old "uncalibrated" caveat; it is no longer true.
    warnings = [
        w for w in floorplan.warnings
        if not w.startswith("Scale uncalibrated")
    ]
    warnings.append(
        f"Scale calibrated: {pixels_per_meter:.2f} px/m (was {previous:.2f} px/m, "
        f"x{factor:.3f} on lengths, x{area_factor:.3f} on areas)."
    )

    fixtures = [
        fixture.model_copy(update={
            "center": point(fixture.center),
            "size_m": round(fixture.size_m * factor, 3),
        })
        for fixture in floorplan.fixtures
    ]

    cabinets = [
        cabinet.model_copy(update={
            "polygon": [point(p) for p in cabinet.polygon],
            "width_m": round(cabinet.width_m * factor, 3),
            "depth_m": round(cabinet.depth_m * factor, 3),
        })
        for cabinet in floorplan.cabinets
    ]

    # Labels, assumptions and corrections are about what things are, not
    # their size, so they carry over unchanged.
    return floorplan.model_copy(update={
        "bounds": tuple(v * factor for v in floorplan.bounds),
        "walls": walls,
        "rooms": rooms,
        "openings": openings,
        "stairs": stairs,
        "fixtures": fixtures,
        "cabinets": cabinets,
        "pixels_per_meter": float(pixels_per_meter),
        "exits": list(floorplan.exits),
        "warnings": warnings,
    }, deep=True)
