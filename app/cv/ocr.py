"""
Blueprint OCR — room labels and dimension strings from raster plans.

This is pipeline stage 3 (`read_text`) named in app/cv/pipeline.py, and the
`app.cv.ocr` module that app/cv/segmenter.py defers to: the segmenter is
*semantic* segmentation (walls/doors/windows/floor) with no notion of rooms, so
room names and dimension strings have to come from text recognition instead.

Engine: PaddleOCR (lite / mobile model), CPU-friendly. The model is loaded once
in __init__ and reused across images, mirroring FloorplanSegmenter.

Room-label assignment (OCR box -> containing room polygon) lives here too,
because it is the join between text and geometry and both inputs are needed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Load-order critical on Windows: importing paddle/paddleocr BEFORE torch makes
# torch's shm.dll fail with WinError 127 (paddle ships a conflicting runtime).
# torch must win the race, so it is imported eagerly here, before anything from
# paddle is touched. Do not move or remove this import.
import torch  # noqa: F401
from shapely.geometry import Point, Polygon


# --- Result types ----------------------------------------------------------

@dataclass
class TextDetection:
    """One recognised text run. Box is 4 (x, y) corners in original image px."""

    text: str
    confidence: float
    box: list[tuple[float, float]]  # [[x,y], ...] length 4, TL/TR/BR/BL order

    @property
    def center(self) -> tuple[float, float]:
        xs = [p[0] for p in self.box]
        ys = [p[1] for p in self.box]
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        xs = [p[0] for p in self.box]
        ys = [p[1] for p in self.box]
        return (min(xs), min(ys), max(xs), max(ys))


@dataclass
class OCRResult:
    """All text found on one image, in original image pixel coordinates."""

    image_size: tuple[int, int]  # (width, height)
    detections: list[TextDetection] = field(default_factory=list)

    @property
    def texts(self) -> list[str]:
        return [d.text for d in self.detections]

    def min_confidence(self) -> float:
        return min((d.confidence for d in self.detections), default=1.0)


# --- Engine ----------------------------------------------------------------

# PaddleOCR model load costs several seconds, so the engine is created once and
# reused. Without this, every request would re-load the det/rec models.
_OCR: BlueprintOCR | None = None


def get_ocr(lang: str = "en") -> BlueprintOCR:
    """Return a process-wide cached BlueprintOCR (loads models on first use)."""
    global _OCR
    if _OCR is None or _OCR.lang != lang:
        _OCR = BlueprintOCR(lang=lang)
    return _OCR


class BlueprintOCR:
    """Load PaddleOCR once, then read many images. CPU-friendly.

    Written against PaddleOCR 3.7.0, whose result object exposes parallel
    `rec_texts` / `rec_scores` / `rec_polys` lists (the pre-3.x nested
    `[[box, (text, score)], ...]` layout is gone).
    """

    def __init__(self, lang: str = "en") -> None:
        from paddleocr import PaddleOCR

        # enable_mkldnn=False is REQUIRED on Windows CPU. With oneDNN on
        # (the default), inference dies in paddle's onednn_instruction.cc with
        # `ConvertPirAttribute2RuntimeAttribute not support
        # [pir::ArrayAttribute<pir::DoubleAttribute>]`. Forcing run_mode="paddle"
        # routes around it; see paddleocr/_common_args.py. Do not turn it back on.
        #
        # The doc-orientation / unwarping / textline-orientation submodels are for
        # photographed paper. Floor plans are flat, upright, axis-aligned drawings:
        # the submodels cost ~3x the runtime and can rotate or warp a plan, so they
        # are off. Measured on CubiCasa plans: 127 s -> 40 s per page, same labels.
        self._ocr = PaddleOCR(
            lang=lang,
            enable_mkldnn=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        self.lang = lang

    def read(self, image_path: str) -> OCRResult:
        """Run OCR on an image file and return detections in original pixels."""
        from PIL import Image

        with Image.open(image_path) as im:
            width, height = im.size

        results = self._ocr.predict(image_path)

        detections: list[TextDetection] = []
        for result in results or []:
            # OCRResult behaves like a dict of parallel lists.
            texts = result.get("rec_texts") or []
            scores = result.get("rec_scores") or []
            polys = result.get("rec_polys") or []
            for text, score, poly in zip(texts, scores, polys):
                text = str(text).strip()
                if not text:
                    continue
                box = [(float(p[0]), float(p[1])) for p in poly]
                if len(box) != 4:
                    continue
                detections.append(
                    TextDetection(text=text, confidence=float(score), box=box)
                )

        return OCRResult(image_size=(width, height), detections=detections)


# --- Room-label assignment -------------------------------------------------

# CubiCasa5K is Finnish, so the most common labels are abbreviations. Expanding
# the unambiguous ones makes queries ("area of the living room") work on real
# files instead of requiring the user to know that OH = olohuone.
LABEL_ABBREVIATIONS = {
    "OH": "Living Room",
    "MH": "Bedroom",
    "KEITTIÖ": "Kitchen",
    "KEITTIO": "Kitchen",
    "KPH": "Bathroom",
    "PH": "Bathroom",
    "PESU": "Bathroom",
    "PESUH": "Bathroom",
    "KH": "Bathroom",
    "KYLPYH": "Bathroom",
    "KYLPYHUONE": "Bathroom",
    "KHH": "Utility Room",
    "PKH": "Dressing Room",
    "VAATEH": "Closet",
    "VAATEHUONE": "Closet",
    "WC": "WC",
    "VH": "Closet",
    "SK": "Utility Room",
    "SAUNA": "Sauna",
    "TERASSI": "Terrace",
    "PARVEKE": "Balcony",
    "VARASTO": "Storage",
    "SORVAAMO": "Workshop",
    "TK": "Entrance",
    "KK": "Kitchenette",
    "ET": "Entrance",
    "SPK": "Storage",
    "VAR": "Storage",
    "KESÄT": "Terrace",           # summer and autumn terrace: unheated, at the garden end
    "SYYST": "Terrace",
    "TUPAK": "Living Room and Kitchen",
    "TUPAKEITTIÖ": "Living Room and Kitchen",
}

# Tokens that are drawing furniture, not rooms: paper sizes, north arrows, units, and
# the Finnish title and area note (pohja = plan, ka / til / ha = floor area, volume).
NON_LABELS = {
    "A0", "A1", "A2", "A3", "A4", "SCALE", "PLAN", "DRAWING", "SHEET",
    "N", "S", "E", "W", "M", "MM", "M2", "M²", "M3", "M³",
    "POHJA", "LEIKKAUS", "JULKISIVU", "KA", "TIL", "HA",
}

MAX_LABEL_CHARS = 40
MIN_LABEL_LETTERS = 2
MAX_DIGIT_RATIO = 0.35  # "55 db" / "E1 30" / "10×21" are dimensions, not names


def normalize_label_text(raw: str) -> str | None:
    """Return a room-name candidate, or None for dimension strings/furniture.

    Kept deliberately conservative: a missed label is cosmetic, a wrong label
    corrupts `area of the kitchen` and every downstream query.
    """
    text = re.sub(r"\s+", " ", str(raw)).strip(" .,:;·•-—")
    if not (MIN_LABEL_LETTERS <= len(text) <= MAX_LABEL_CHARS):
        return None
    if text.upper() in NON_LABELS:
        return None

    letters = sum(1 for ch in text if ch.isalpha())
    digits = sum(1 for ch in text if ch.isdigit())
    if letters < MIN_LABEL_LETTERS:
        return None
    if digits and digits / (letters + digits) > MAX_DIGIT_RATIO:
        return None

    if text.isupper() and len(text) > 3:  # SHOUTED ROOM -> Shouted Room; WC/OH stay
        return text.title()
    return text


def expand_label(text: str) -> str:
    """Expand Finnish abbreviations; leave everything else untouched. In one of five
    letters or more, one letter may be misread (KESBT for KESÄT)."""
    key = text.upper()
    if key in LABEL_ABBREVIATIONS:
        return LABEL_ABBREVIATIONS[key]
    near = {name for short, name in LABEL_ABBREVIATIONS.items()
            if len(short) == len(key) >= 5 and sum(a != b for a, b in zip(short, key)) == 1}
    return near.pop() if len(near) == 1 else text


def label_rooms(
    ocr: OCRResult,
    room_polygons: dict[str, Polygon],
    min_confidence: float = 0.5,
    distance_tolerance: float = 0.0,
) -> tuple[dict[str, str], list[TextDetection]]:
    """Assign OCR text to rooms. All inputs/outputs use the same coordinate space.

    Pass 1: a text centre inside a room polygon names that room; when several
    land in one room, the most confident wins, then the shorter text (a room
    name beats a dimension). Pass 2 (`distance_tolerance > 0`): a still-unnamed
    room takes the nearest unclaimed text within that distance — labels often
    sit on the room boundary or over the wall line. A detection never names two
    rooms. Duplicate names get a numeric suffix ("Bedroom", "Bedroom 2").

    Returns (room_id -> label, detections that were not used).
    """
    candidates: list[tuple[int, TextDetection, str]] = []
    for index, det in enumerate(ocr.detections):
        if det.confidence < min_confidence:
            continue
        text = normalize_label_text(det.text)
        if text is None:
            continue
        candidates.append((index, det, text))

    def owners_of(point: Point) -> list[str]:
        return [
            room_id for room_id, polygon in room_polygons.items()
            if polygon is not None and polygon.covers(point)
        ]

    best: dict[str, tuple[tuple[float, int], str, int]] = {}

    for index, det, text in candidates:
        owners = owners_of(Point(*det.center))
        if not owners:
            continue
        owner = owners[0]
        rank = (det.confidence, -len(text))
        if owner not in best or rank > best[owner][0]:
            best[owner] = (rank, text, index)

    used = {index for _, _, index in best.values()}

    if distance_tolerance > 0:
        free = [
            (index, det, text) for index, det, text in candidates
            if index not in used and not owners_of(Point(*det.center))
        ]
        for room_id, polygon in room_polygons.items():
            if polygon is None or room_id in best:
                continue
            pick: tuple[tuple[float, float], int, str] | None = None
            for index, det, text in free:
                if index in used:
                    continue
                distance = polygon.distance(Point(*det.center))
                if distance > distance_tolerance:
                    continue
                rank = (-distance, det.confidence)
                if pick is None or rank > pick[0]:
                    pick = (rank, index, text)
            if pick is not None:
                best[room_id] = ((0.0, 0), pick[2], pick[1])
                used.add(pick[1])

    labels: dict[str, str] = {}
    seen: dict[str, int] = {}
    for room_id in room_polygons:  # floorplan order -> deterministic suffixes
        if room_id not in best:
            continue
        label = expand_label(best[room_id][1])
        count = seen.get(label, 0) + 1
        seen[label] = count
        labels[room_id] = label if count == 1 else f"{label} {count}"

    unassigned = [det for index, det in enumerate(ocr.detections) if index not in used]
    return labels, unassigned
