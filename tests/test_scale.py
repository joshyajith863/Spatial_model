import pytest

from app.cv.scale import pixels_per_meter_from_points, rescale_floorplan
from app.models import NormalizedFloorplan, Opening, Point, Room, Wall


def _plan(pixels_per_meter: float | None = 50.0) -> NormalizedFloorplan:
    return NormalizedFloorplan(
        source_format="raster",
        bounds=(0.0, 0.0, 4.0, 2.0),
        walls=[Wall(start=Point(x=0.0, y=0.0), end=Point(x=4.0, y=0.0))],
        rooms=[Room(
            id="room_0",
            polygon=[Point(x=0.0, y=0.0), Point(x=4.0, y=0.0),
                     Point(x=4.0, y=2.0), Point(x=0.0, y=2.0)],
            area_m2=8.0,
        )],
        openings=[Opening(kind="door", start=Point(x=1.0, y=0.0),
                          end=Point(x=2.0, y=0.0), width_m=1.0, wall_index=0)],
        pixels_per_meter=pixels_per_meter,
        warnings=[
            "Scale uncalibrated: estimated 50.0 px/m from median wall thickness "
            "(assumed 0.20 m). Provide pixels_per_meter to override.",
            "Raster plan: rooms inferred from enclosed regions (Phase 3 refines).",
        ],
    )


# --- two-point conversion ----------------------------------------------------
def test_pixels_per_meter_from_points():
    # 3-4-5 triangle: 500 px over 2.5 m = 200 px/m
    assert pixels_per_meter_from_points((0, 0), (300, 400), 2.5) == pytest.approx(200.0)


def test_identical_points_rejected():
    with pytest.raises(ValueError, match="identical"):
        pixels_per_meter_from_points((10, 10), (10, 10), 1.0)


def test_zero_distance_rejected():
    with pytest.raises(ValueError, match="distance_m"):
        pixels_per_meter_from_points((0, 0), (10, 0), 0.0)


def test_implausible_scale_rejected():
    with pytest.raises(ValueError, match="Implausible"):
        pixels_per_meter_from_points((0, 0), (1, 0), 100.0)  # 0.01 px/m


# --- rescaling ---------------------------------------------------------------
def test_rescale_halves_lengths_and_quarters_areas():
    corrected = rescale_floorplan(_plan(50.0), 100.0)  # twice as many px per metre

    assert corrected.pixels_per_meter == pytest.approx(100.0)
    assert corrected.walls[0].end.x == pytest.approx(2.0)
    assert corrected.rooms[0].area_m2 == pytest.approx(2.0)  # 8 / 2²
    assert corrected.openings[0].width_m == pytest.approx(0.5)
    assert corrected.bounds == pytest.approx((0.0, 0.0, 2.0, 1.0))
    assert corrected.openings[0].wall_index == 0  # topology untouched


def test_rescale_replaces_the_uncalibrated_warning():
    corrected = rescale_floorplan(_plan(50.0), 80.0)

    assert not any(w.startswith("Scale uncalibrated") for w in corrected.warnings)
    assert any("Scale calibrated" in w for w in corrected.warnings)
    assert any("rooms inferred" in w for w in corrected.warnings)  # history kept


def test_rescale_to_same_scale_is_a_no_op():
    corrected = rescale_floorplan(_plan(50.0), 50.0)

    assert corrected.walls[0].end.x == pytest.approx(4.0)
    assert corrected.rooms[0].area_m2 == pytest.approx(8.0)


def test_rescale_requires_a_raster_scale():
    with pytest.raises(ValueError, match="no raster scale"):
        rescale_floorplan(_plan(None), 100.0)
