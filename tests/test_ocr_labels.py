import pytest
from shapely.geometry import Polygon

from app.cv.ocr import (
    OCRResult,
    TextDetection,
    expand_label,
    label_rooms,
    normalize_label_text,
)


def det(text: str, cx: float, cy: float, confidence: float = 0.9) -> TextDetection:
    return TextDetection(
        text=text,
        confidence=confidence,
        box=[(cx - 20, cy - 8), (cx + 20, cy - 8), (cx + 20, cy + 8), (cx - 20, cy + 8)],
    )


def two_rooms() -> dict[str, Polygon]:
    return {
        "room_0": Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]),
        "room_1": Polygon([(100, 0), (200, 0), (200, 100), (100, 100)]),
    }


# --- text hygiene ------------------------------------------------------------
@pytest.mark.parametrize("raw", ["3332", "3.0", "+0,00", "10×21", "55 db", "E1 30", "A4", "SCALE"])
def test_dimensions_and_furniture_are_not_labels(raw):
    assert normalize_label_text(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("OH", "OH"),
        ("WC", "WC"),
        ("KITCHEN", "Kitchen"),
        ("SORVAAMO", "Sorvaamo"),
        ("  living  room  ", "living room"),
        ("Bedroom.", "Bedroom"),
    ],
)
def test_normalize_keeps_real_names(raw, expected):
    assert normalize_label_text(raw) == expected


def test_abbreviations_expand_only_on_exact_match():
    assert expand_label("OH") == "Living Room"
    assert expand_label("wc") == "WC"
    assert expand_label("Living Room") == "Living Room"
    assert expand_label("OH2") == "OH2"


# --- assignment --------------------------------------------------------------
def test_text_inside_a_room_names_it():
    ocr = OCRResult(image_size=(200, 100), detections=[det("KITCHEN", 50, 50)])
    labels, unassigned = label_rooms(ocr, two_rooms())

    assert labels == {"room_0": "Kitchen"}
    assert unassigned == []


def test_dimension_string_never_wins_over_a_name():
    ocr = OCRResult(image_size=(200, 100), detections=[
        det("3.5", 60, 50, confidence=0.99),
        det("OH", 40, 50, confidence=0.9),
    ])

    labels, unassigned = label_rooms(ocr, two_rooms())

    assert labels == {"room_0": "Living Room"}
    assert [d.text for d in unassigned] == ["3.5"]  # returned as not used


def test_low_confidence_is_ignored():
    ocr = OCRResult(image_size=(200, 100), detections=[det("OH", 50, 50, confidence=0.2)])
    labels, unassigned = label_rooms(ocr, two_rooms(), min_confidence=0.5)

    assert labels == {}
    assert len(unassigned) == 1


def test_duplicate_names_get_numeric_suffixes():
    ocr = OCRResult(image_size=(200, 100), detections=[
        det("WC", 50, 50),
        det("WC", 150, 50),
    ])

    labels, _ = label_rooms(ocr, two_rooms())

    assert labels == {"room_0": "WC", "room_1": "WC 2"}


def test_label_on_the_wall_line_is_rescued_by_distance():
    ocr = OCRResult(image_size=(200, 100), detections=[det("OH", 50, -8)])

    without = label_rooms(ocr, two_rooms())[0]
    with_fallback = label_rooms(ocr, two_rooms(), distance_tolerance=20)[0]

    assert without == {}
    assert with_fallback == {"room_0": "Living Room"}


def test_one_detection_names_at_most_one_room():
    # sits above the shared wall, inside neither room, within 20 px of both
    ocr = OCRResult(image_size=(200, 100), detections=[det("OH", 100, -6)])

    labels, _ = label_rooms(ocr, two_rooms(), distance_tolerance=20)

    assert len(labels) == 1
    assert next(iter(labels.values())) == "Living Room"


def test_confidence_wins_inside_one_room():
    ocr = OCRResult(image_size=(200, 100), detections=[
        det("VARASTO", 50, 50, confidence=0.95),
        det("WC", 60, 60, confidence=0.99),
    ])

    labels, _ = label_rooms(ocr, two_rooms())

    assert labels == {"room_0": "WC"}


@pytest.mark.parametrize("drawn, name", [
    ("VAR", "Storage"), ("KESÄT.", "Terrace"), ("SYYST.", "Terrace"),
    ("TUPAK.", "Living Room and Kitchen"), ("TK", "Entrance"),
    ("KESBT.", "Terrace"),                 # as OCR read the hand-drawn Ä
])
def test_names_on_a_hand_drawn_finnish_plan(drawn, name):
    from app.cv.ocr import expand_label, normalize_label_text
    assert expand_label(normalize_label_text(drawn)) == name


@pytest.mark.parametrize("text", ["TIL.", "KA", "POHJA"])
def test_the_area_and_volume_note_is_not_a_room_name(text):
    from app.cv.ocr import normalize_label_text
    assert normalize_label_text(text) is None


@pytest.mark.parametrize("text", ["Kitchen", "Lounge", "Sauna"])
def test_other_names_are_left_alone(text):
    from app.cv.ocr import expand_label
    assert expand_label(text) == text
