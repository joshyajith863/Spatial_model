import pytest

from app.cv.dimensions import parse_dimension_m


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("12'-6\"", 3.81),
        ("12' 6\"", 3.81),
        ("12'6\"", 3.81),
        ("12'", 3.6576),
        ("6\"", 0.1524),
        ("12'-6 1/2\"", 3.8227),
        ("12 ft", 3.6576),
        ("144 in", 3.6576),
        ("3500", 3.5),
        ("3500 mm", 3.5),
        ("350 cm", 3.5),
        ("3,5 m", 3.5),
        ("3.5 m", 3.5),
        ("3.5", 3.5),
        ("3,500", 3.5),
    ],
)
def test_printed_dimensions_parse_to_metres(text, expected):
    assert parse_dimension_m(text) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "12",          # no unit and < 100: could be 12 m or 12 in
        "1:100",       # a scale ratio, not a length
        "13.6 m²",     # an area
        "A4",
        "55 db",
        "10×21",
        "1 H+KK",
        "0.001",       # 1 mm: no room dimension is that small
        "2000000",     # 2 km
        "MH 13.6",
    ],
)
def test_non_dimensions_are_rejected(text):
    assert parse_dimension_m(text) is None
