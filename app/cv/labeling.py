"""
Attach OCR room labels to a parsed raster floorplan (WORKPLAN Phase 3).

`app.cv.ocr` reads text and `label_rooms` matches text to polygons; this module
is the join with the rest of the pipeline:

    source file --load_raster--> page pixels
                                   |
                     PaddleOCR read (original pixel space)
                                   |
                 px -> plan metres, pass polygons back in pixels
                                   |
                 Room.label = "Kitchen" / "Living Room" / ...

Coordinates: the parser's floorplan is metres, y-up; OCR is pixels, y-down. The
conversion is the same one the parsers use, `x_m = x_px / ppm`,
`y_m = (height - y_px) / ppm`, so pixel-space polygons are rebuilt directly
inside `label_rooms` and no coordinate is transformed twice.

PDFs are rendered by `load_raster` at the same DPI the parser used, so labels
line up with PDF-derived geometry too.

Cost: PaddleOCR is ~50-100 s per plan on CPU (model load is once per process).
Uploads therefore default to `labels=off`; `/api/blueprints/{id}/labels` runs it
on demand.
"""
from __future__ import annotations

from pathlib import Path

import cv2
from shapely.geometry import Polygon

from app.cv.raster import load_raster
from app.models import NormalizedFloorplan

# A label printed on the wall line still names the room; 0.35 m is about the
# thickness of a drawn wall plus OCR box padding.
LABEL_DISTANCE_M = 0.35


def ocr_available() -> bool:
    """True when PaddleOCR can be imported (models download on first use)."""
    try:
        import paddleocr  # noqa: F401
    except Exception:  # noqa: BLE001 - paddle raises ImportError *and* OSError on Windows
        return False
    return True


def read_floorplan_text(source_path: str | Path):
    """OCR the source the parser saw; detections are in that image's pixels.

    PaddleOCR reads files, not arrays: hand it a PNG of exactly the page the
    parser measured. For images this is a copy; for PDFs it is the render.
    """
    from app.cv.ocr import get_ocr

    rgb = load_raster(str(source_path))
    import tempfile

    with tempfile.TemporaryDirectory(prefix="spatial_ocr_") as tmp:
        page = Path(tmp) / "page.png"
        if not cv2.imwrite(str(page), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise ValueError("Could not prepare the raster for OCR")
        return get_ocr().read(str(page))


def label_floorplan(
    source_path: str | Path,
    floorplan: NormalizedFloorplan,
    min_confidence: float = 0.5,
) -> dict[str, int]:
    """OCR `source_path` and set `room.label` in place. Returns a small summary.

    Raises ValueError for a floorplan that cannot be labelled (no raster scale,
    no rooms, or a non-raster source).
    """
    ppm = floorplan.pixels_per_meter
    if ppm is None or ppm <= 0:
        raise ValueError(
            "This floorplan has no raster scale (DXF coordinates are already metres)."
        )
    if not floorplan.rooms:
        raise ValueError("No rooms to label - parse a raster plan with rooms first.")

    # Heavy imports (torch, paddle) stay out of the API boot path.
    from app.cv.ocr import label_rooms

    result = read_floorplan_text(source_path)
    height = int(result.image_size[1])

    polygons = {
        room.id: Polygon([(point.x * ppm, height - point.y * ppm) for point in room.polygon])
        for room in floorplan.rooms
        if len(room.polygon) >= 3
    }
    labels, unassigned = label_rooms(
        result, polygons,
        min_confidence=min_confidence,
        distance_tolerance=LABEL_DISTANCE_M * ppm,
    )

    named = 0
    for room in floorplan.rooms:
        if room.id in labels:
            if room.label_source == "human":
                continue  # a person named it; OCR does not get a say
            room.label = labels[room.id]
            room.label_source = "ocr"
            room.label_confidence = None
            room.label_reason = "text read from the drawing"
            named += 1

    return {
        "detections": len(result.detections),
        "labelled": named,
        "rooms": len(floorplan.rooms),
        "unassigned": len(unassigned),
    }
