import pytest

from app.analysis.site import analyse_site, solar_noon_altitude
from app.models import NormalizedFloorplan, Opening, Point, Room, Wall


def _floorplan() -> NormalizedFloorplan:
    walls = [
        Wall(start=Point(x=0, y=4), end=Point(x=4, y=4)),  # 0: north wall of room_0
        Wall(start=Point(x=4, y=0), end=Point(x=8, y=0)),  # 1: south wall of room_1
    ]
    rooms = [
        Room(id="room_0", label="Living",
             polygon=[Point(x=0, y=0), Point(x=4, y=0), Point(x=4, y=4), Point(x=0, y=4)],
             area_m2=16.0),
        Room(id="room_1", label="Bedroom",
             polygon=[Point(x=4, y=0), Point(x=8, y=0), Point(x=8, y=4), Point(x=4, y=4)],
             area_m2=16.0),
    ]
    openings = [
        # Small north-facing window in room_0: 0.3 x 1.2 = 0.36 m2 -> 2.25% of floor.
        Opening(kind="window", start=Point(x=1, y=4), end=Point(x=1.3, y=4),
                width_m=0.3, wall_index=0),
        # South-facing window in room_1: 2.0 x 1.2 = 2.4 m2 -> 15% of floor.
        Opening(kind="window", start=Point(x=5, y=0), end=Point(x=7, y=0),
                width_m=2.0, wall_index=1),
        # Detached from any known wall -> reported as unmatched.
        Opening(kind="window", start=Point(x=0, y=0), end=Point(x=1, y=0),
                width_m=1.0, wall_index=None),
    ]
    return NormalizedFloorplan(
        source_format="test", bounds=(0.0, 0.0, 8.0, 4.0),
        walls=walls, rooms=rooms, openings=openings,
    )


def test_summer_noon_altitude_uses_latitude_and_hemisphere():
    assert solar_noon_altitude(0) == pytest.approx(66.56, abs=0.01)
    assert solar_noon_altitude(55) == pytest.approx(58.44, abs=0.01)
    assert solar_noon_altitude(-33) == pytest.approx(80.44, abs=0.01)


def test_report_orientates_windows_and_flags_rooms():
    report = analyse_site(_floorplan(), latitude=55)

    assert report["summer_noon_altitude_deg"] == pytest.approx(58.4, abs=0.1)
    assert len(report["windows"]) == 2
    assert {window["sector"] for window in report["windows"]} == {"N", "S"}
    assert {window["room_id"] for window in report["windows"]} == {"room_0", "room_1"}

    living = next(room for room in report["rooms"] if room["room_id"] == "room_0")
    assert living["glazing_area_m2"] == pytest.approx(0.36)
    assert living["window_to_floor"] == pytest.approx(0.0225, abs=0.001)

    categories = {finding["category"] for finding in report["findings"]}
    assert {"daylight_low", "single_sided_ventilation",
            "summer_sun_south", "unmatched_windows"} <= categories
    assert all(isinstance(finding["message"], str) and finding["message"]
               for finding in report["findings"])
    assert report["basis"]


def test_north_offset_rotates_the_facades():
    default = analyse_site(_floorplan(), latitude=55)
    rotated = analyse_site(_floorplan(), latitude=55, north_offset_deg=180)

    default_bearings = {window["room_id"]: window["bearing_deg"] for window in default["windows"]}
    rotated_bearings = {window["room_id"]: window["bearing_deg"] for window in rotated["windows"]}
    assert default_bearings["room_0"] == pytest.approx(0, abs=0.1)
    assert default_bearings["room_1"] == pytest.approx(180, abs=0.1)
    assert rotated_bearings["room_0"] == pytest.approx(180, abs=0.1)
    assert rotated_bearings["room_1"] == pytest.approx(0, abs=0.1)

    assert any(finding["category"] == "north_assumed" for finding in default["findings"])
    assert not any(finding["category"] == "north_assumed" for finding in rotated["findings"])


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        analyse_site(_floorplan(), latitude=95)
    with pytest.raises(ValueError):
        analyse_site(_floorplan(), latitude=55, sill_m=1.5, head_m=1.0)
