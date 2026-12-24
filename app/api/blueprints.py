"""
Blueprint ingestion endpoints.

Flow:
    POST /api/blueprints/upload   -> save file, run perception pipeline, return draft graph
    POST /api/blueprints/{id}/confirm -> lock in human-corrected graph as ground truth
    GET  /api/blueprints/{id}     -> fetch current graph state
"""

import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from app.cv.dimensions import parse_dimension_m
from app.cv.labeling import label_floorplan, ocr_available, read_floorplan_text
from app.cv.pipeline import read_text
from app.cv.raster import load_raster, parse_raster
from app.cv.scale import pixels_per_meter_from_points, rescale_floorplan
from app.cv.yolo_floorplan import parse_raster_yolo, yolo_available
from app.analysis import improve
from app.edits import EditError, apply_ops, describe_op, parse_ops
from app.llm import client as llm
from app.llm.corrections import interpret
from app.llm.review import assumption_ops, review_plan
from app.models import Correction, NormalizedFloorplan, Point
from app.parsers.dxf_parser import parse_dxf
from app.skg import store
from app.skg.from_floorplan import build_skg

router = APIRouter()

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Raster plans (Phase 1): images and single-page PDFs go through the OpenCV
# wall extractor instead of the DXF parser.
RASTER_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".pdf"}
SUPPORTED_EXTS = RASTER_EXTS | {".dxf"}

Engine = Literal["auto", "yolo", "opencv"]

# In-memory store for the demo. Fine for a local single-session presentation;
# swap for sqlite if you need persistence across restarts.
BLUEPRINTS: dict[str, dict] = {}


class BlueprintSummary(BaseModel):
    id: str
    filename: str
    status: str  # "processing" | "draft_ready" | "confirmed"
    floorplan: NormalizedFloorplan | None = None


def _parse_raster_plan(path: str, pixels_per_meter: float | None,
                       engine: Engine, conf: float) -> NormalizedFloorplan:
    """YOLO when asked or available; OpenCV otherwise.

    'auto' is deliberately forgiving: a checkpoint that fails on an unusual
    drawing should not turn an upload into a 422 when the geometry fallback
    can still produce walls.
    """
    use_yolo = engine == "yolo" or (engine == "auto" and yolo_available())
    note = None
    if use_yolo:
        try:
            result = parse_raster_yolo(path, pixels_per_meter=pixels_per_meter, conf=conf)
            # A checkpoint trained on another drawing style can "succeed" with
            # a handful of wall pieces and no rooms; in auto mode that is a miss.
            if engine == "yolo" or result.rooms:
                return result
            note = ("Auto engine: the YOLO model found no rooms in this drawing "
                    f"({len(result.walls)} wall pieces), so the OpenCV engine was used.")
        except Exception as exc:
            if engine == "yolo":
                raise
            note = f"Auto engine: YOLO failed ({type(exc).__name__}), so the OpenCV engine was used."
        print(f"  [upload] {note}")
    floorplan = parse_raster(path, pixels_per_meter=pixels_per_meter)
    if note:
        floorplan.warnings.append(note)
    return floorplan


@router.post("/upload", response_model=BlueprintSummary)
async def upload_blueprint(
    file: UploadFile = File(...),
    pixels_per_meter: float | None = Query(
        None, gt=0,
        description="Raster only: real-world scale. Omit to let the parser "
                    "estimate it from wall thickness (uncalibrated).",
    ),
    engine: Engine = Query(
        "auto",
        description="Raster only. 'auto' uses the fine-tuned YOLO model when a "
                    "checkpoint is present (walls + rooms + doors + windows), and "
                    "falls back to OpenCV. 'opencv' forces the pure-geometry path.",
    ),
    conf: float = Query(0.25, ge=0.05, le=0.95,
                        description="Raster only, YOLO engine: detection confidence."),
    labels: Literal["on", "off"] = Query(
        "off",
        description="Raster only: run PaddleOCR and name rooms. Slow (~1 min/image "
                    "on CPU), so it is off by default; see POST /{id}/labels.",
    ),
    units: Literal["mm", "cm", "m", "in", "ft"] | None = Query(
        None,
        description="DXF only: override the drawing units when $INSUNITS is missing "
                    "or wrong. Omit to trust the file.",
    ),
    review: Literal["auto", "on", "off"] = Query(
        "auto",
        description="Let the LLM review the plan (room types, doubtful detections). "
                    "'auto' runs it when an LLM is configured (USE_LLM=1) and "
                    "LLM_REVIEW_ON_UPLOAD=1 (off by default: a CPU model adds a minute "
                    "to the upload); 'on' always runs it, with rules if there is no LLM. "
                    "See POST /{id}/review.",
    ),
):
    blueprint_id = str(uuid.uuid4())
    # Never trust the client filename for paths: keep basename only so a name
    # like "../../evil.png" cannot escape data/uploads.
    safe_name = Path(file.filename or "upload").name
    dest = UPLOAD_DIR / f"{blueprint_id}_{safe_name}"
    dest.write_bytes(await file.read())

    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_EXTS:
        dest.unlink(missing_ok=True)
        raise HTTPException(
            415,
            f"Unsupported file type {suffix or '(none)'}. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTS))}",
        )

    try:
        if suffix == ".dxf":
            floorplan = parse_dxf(str(dest), units=units)
        else:
            floorplan = _parse_raster_plan(str(dest), pixels_per_meter, engine, conf)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        kind = "DXF" if suffix == ".dxf" else "image/PDF"
        raise HTTPException(422, f"Could not parse {kind}: {exc}")

    try:
        from app.building import several_floors_note

        note = several_floors_note(floorplan)
        if note:
            floorplan.warnings.append(note)
    except Exception:  # noqa: BLE001 - a hint must not fail the upload
        pass

    if labels == "on" and suffix != ".dxf":
        if not ocr_available():
            floorplan.warnings.append(
                "Room labels skipped: PaddleOCR is not installed "
                "(pip install paddleocr paddlepaddle)."
            )
        else:
            try:
                stats = label_floorplan(str(dest), floorplan)
                floorplan.warnings.append(
                    f"OCR labels: named {stats['labelled']}/{stats['rooms']} rooms "
                    f"from {stats['detections']} text detections."
                )
            except Exception as exc:  # noqa: BLE001 - labels must not fail the upload
                floorplan.warnings.append(f"Room labels skipped: {exc}")

    if review == "on" or (review == "auto" and llm.enabled() and _review_on_upload()):
        try:
            source, found, _notes = review_plan(floorplan)
            applied = sum(1 for a in found if a.applied)
            floorplan.warnings.append(
                f"Review ({source}): {applied} room name(s) assumed, "
                f"{len(found) - applied} suggestion(s) to check.")
        except Exception as exc:  # noqa: BLE001 - a review must not fail the upload
            floorplan.warnings.append(f"Review skipped: {exc}")

    BLUEPRINTS[blueprint_id] = {
        "filename": file.filename,
        "path": str(dest),
        "status": "draft_ready",
        "floorplan": floorplan,
        "graph": None,
    }
    return BlueprintSummary(id=blueprint_id, filename=file.filename,
                            status="draft_ready", floorplan=floorplan)


class OCRDetection(BaseModel):
    text: str
    confidence: float
    box: list[list[float]]  # 4 (x, y) corners, original image pixels
    center: list[float]


class OCRResponse(BaseModel):
    image_size: tuple[int, int]
    detections: list[OCRDetection]


@router.post("/example", response_model=BlueprintSummary)
def example_blueprint():
    """A small made-up house, to try the app without a plan."""
    from app.parsers.example import house

    blueprint_id = str(uuid.uuid4())
    BLUEPRINTS[blueprint_id] = {"filename": "Example house", "path": "example.dxf", "status": "draft_ready",
                                "floorplan": house()}
    return BlueprintSummary(id=blueprint_id, filename="Example house", status="draft_ready",
                            floorplan=BLUEPRINTS[blueprint_id]["floorplan"])


@router.post("/ocr", response_model=OCRResponse)
async def ocr_blueprint(file: UploadFile = File(...)):
    """Stage 3 of the CV pipeline: OCR a raster blueprint for room labels and
    dimension strings. Returns text + confidence + pixel-space boxes, so the
    verification overlay can draw them straight onto the source image."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
        raise HTTPException(415, "OCR expects a raster image (png/jpg/bmp/tif/webp).")

    tmp = UPLOAD_DIR / f"ocr_{uuid.uuid4()}{suffix}"
    tmp.write_bytes(await file.read())
    try:
        return read_text(str(tmp))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"OCR failed: {exc}")
    finally:
        tmp.unlink(missing_ok=True)


@router.get("/{blueprint_id}", response_model=BlueprintSummary)
def get_blueprint(blueprint_id: str):
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp:
        raise HTTPException(status_code=404, detail="Blueprint not found")
    return BlueprintSummary(id=blueprint_id, filename=bp["filename"], status=bp["status"])


@router.get("/{blueprint_id}/floorplan", response_model=NormalizedFloorplan)
def get_floorplan(blueprint_id: str):
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp or not bp.get("floorplan"):
        raise HTTPException(status_code=404, detail="Floorplan not found")
    return bp["floorplan"]


@router.get("/{blueprint_id}/image")
def get_blueprint_image(blueprint_id: str):
    """The source raster, so a UI can overlay/click on it (PDFs are rasterised)."""
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp:
        raise HTTPException(status_code=404, detail="Blueprint not found")
    path = Path(bp["path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Source file no longer on disk")
    if path.suffix.lower() in RASTER_EXTS and path.suffix.lower() != ".pdf":
        return FileResponse(path)

    # PDF (or anything cv2 can read): hand back a PNG of page 1.
    import cv2

    rgb = load_raster(str(path))
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise HTTPException(status_code=422, detail="Could not rasterise the source file")
    return Response(content=buffer.tobytes(), media_type="image/png")


class CalibrationRequest(BaseModel):
    """Either give the scale directly, or two image points + the real distance."""

    pixels_per_meter: float | None = None
    pixel_a: tuple[float, float] | None = None  # source-image pixels, y-down
    pixel_b: tuple[float, float] | None = None
    distance_m: float | None = None
    distance_text: str | None = None  # printed dimension, e.g. 12'-6" or 3500


@router.post("/{blueprint_id}/calibrate", response_model=BlueprintSummary)
def calibrate_blueprint(blueprint_id: str, req: CalibrationRequest):
    """Correct the raster scale after a human measured a known dimension.

    Rescales the parsed geometry in place (it is linear in px/m), so walls, rooms,
    openings, the 3D mesh and any confirmed graph all move to the new scale.
    """
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp:
        raise HTTPException(status_code=404, detail="Blueprint not found")
    floorplan = bp.get("floorplan")
    if floorplan is None:
        raise HTTPException(status_code=409, detail="Blueprint has no parsed floorplan")

    try:
        if req.pixels_per_meter is not None:
            ppm = req.pixels_per_meter
        else:
            distance_m = req.distance_m
            if distance_m is None and req.distance_text:
                distance_m = parse_dimension_m(req.distance_text)
                if distance_m is None:
                    raise ValueError(
                        f"Could not read a length from {req.distance_text!r}. "
                        "Try 3500, 3.5 m, or 12'-6\"."
                    )
            if req.pixel_a is None or req.pixel_b is None or distance_m is None:
                raise ValueError(
                    "Provide pixels_per_meter, or pixel_a + pixel_b + "
                    "distance_m (or distance_text)."
                )
            ppm = pixels_per_meter_from_points(req.pixel_a, req.pixel_b, distance_m)
        old_ppm = floorplan.pixels_per_meter
        bp["floorplan"] = rescale_floorplan(floorplan, ppm)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    # Furniture keeps its real size but moves with the plan.
    if bp.get("design") is not None and old_ppm:
        for item in bp["design"].items:
            item.x, item.y = item.x * old_ppm / ppm, item.y * old_ppm / ppm

    # A confirmed graph was built at the old scale: rebuild it from the new one.
    if bp.get("graph") is not None:
        bp["graph"] = build_skg(bp["floorplan"])
        store.save(blueprint_id, bp["graph"])

    return BlueprintSummary(
        id=blueprint_id, filename=bp["filename"],
        status=bp["status"], floorplan=bp["floorplan"],
    )


class LabelResponse(BlueprintSummary):
    detections: int
    labelled: int
    unlabelled: int


@router.post("/{blueprint_id}/labels", response_model=LabelResponse)
def run_labels(blueprint_id: str,
               min_confidence: float = Query(0.5, ge=0.05, le=0.99)):
    """Read room names from the source raster and attach them to rooms (Phase 3).

    On demand because PaddleOCR costs ~1 min/image on CPU. Labels are what makes
    `area of the kitchen` work instead of requiring `room_7`.
    """
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp:
        raise HTTPException(status_code=404, detail="Blueprint not found")
    floorplan = bp.get("floorplan")
    if floorplan is None:
        raise HTTPException(status_code=409, detail="Blueprint has no parsed floorplan")
    if Path(bp["path"]).suffix.lower() == ".dxf":
        raise HTTPException(
            status_code=422,
            detail="OCR labels are for raster plans; the DXF parser reads room names itself.",
        )
    if not ocr_available():
        raise HTTPException(
            status_code=422,
            detail="PaddleOCR is not installed (pip install paddleocr paddlepaddle).",
        )

    try:
        stats = label_floorplan(bp["path"], floorplan, min_confidence=min_confidence)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surface OCR/runtime failures as 422
        raise HTTPException(status_code=422, detail=f"OCR failed: {exc}") from exc

    floorplan.warnings.append(
        f"OCR labels: named {stats['labelled']}/{stats['rooms']} rooms "
        f"from {stats['detections']} text detections."
    )
    # Names are query keys: rebuild a confirmed graph so /api/query/ sees them.
    if bp.get("graph") is not None:
        bp["graph"] = build_skg(floorplan)
        store.save(blueprint_id, bp["graph"])

    return LabelResponse(
        id=blueprint_id, filename=bp["filename"], status=bp["status"],
        floorplan=floorplan,
        detections=stats["detections"],
        labelled=stats["labelled"],
        unlabelled=stats["rooms"] - stats["labelled"],
    )


class DimensionCandidate(BaseModel):
    text: str
    value_m: float
    confidence: float
    center: tuple[float, float]


class DimensionResponse(BaseModel):
    image_size: tuple[int, int]
    dimensions: list[DimensionCandidate]


@router.get("/{blueprint_id}/dimensions", response_model=DimensionResponse)
def list_dimensions(blueprint_id: str,
                    min_confidence: float = Query(0.5, ge=0.05, le=0.99)):
    """OCR the source and return dimension strings that parse to a length.

    A printed dimension does not say which line it measures, so this is a
    pick-list for calibration: click the two ends of the dimension, then send the
    text near that line as `distance_text` to `/calibrate`.
    """
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp:
        raise HTTPException(status_code=404, detail="Blueprint not found")
    if Path(bp["path"]).suffix.lower() == ".dxf":
        raise HTTPException(
            status_code=422,
            detail="DXF is already in metres; pass ?units=mm|cm|m|in|ft at upload if needed.",
        )
    if not ocr_available():
        raise HTTPException(
            status_code=422,
            detail="PaddleOCR is not installed (pip install paddleocr paddlepaddle).",
        )

    try:
        result = read_floorplan_text(bp["path"])
    except Exception as exc:  # noqa: BLE001 - surface OCR/runtime failures as 422
        raise HTTPException(status_code=422, detail=f"OCR failed: {exc}") from exc

    dimensions = [
        DimensionCandidate(
            text=det.text, value_m=value,
            confidence=det.confidence, center=det.center,
        )
        for det in result.detections
        if det.confidence >= min_confidence
        and (value := parse_dimension_m(det.text)) is not None
    ]
    dimensions.sort(key=lambda candidate: -candidate.confidence)
    return DimensionResponse(image_size=result.image_size, dimensions=dimensions)


class RoomEdit(BaseModel):
    id: str
    label: str | None = None
    delete: bool = False


class BlueprintEdits(BaseModel):
    """Human verification edits applied before (or after) confirm."""

    rooms: list[RoomEdit] = []
    delete_openings: list[int] = []  # indexes into floorplan.openings
    exits: list[str] | None = None   # room ids; replaces the exit set


@router.patch("/{blueprint_id}", response_model=BlueprintSummary)
def edit_blueprint(blueprint_id: str, edits: BlueprintEdits):
    """Apply verification edits: rename/delete rooms, drop wrong doors, mark exits.

    This is the editing step the confirm flow was missing (Phase 5): corrections
    are made on the draft floorplan, then `/confirm` builds the graph from it. A
    confirmed graph is rebuilt immediately so queries see the edits.
    """
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp:
        raise HTTPException(status_code=404, detail="Blueprint not found")
    floorplan = bp.get("floorplan")
    if floorplan is None:
        raise HTTPException(status_code=409, detail="Blueprint has no parsed floorplan")

    rooms_by_id = {room.id: room for room in floorplan.rooms}

    # Validate everything before mutating, so a bad edit cannot half-apply.
    unknown = [edit.id for edit in edits.rooms if edit.id not in rooms_by_id]
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown room id(s) {unknown}; known: {sorted(rooms_by_id)}",
        )
    if edits.delete_openings and any(
        index < 0 or index >= len(floorplan.openings) for index in edits.delete_openings
    ):
        raise HTTPException(
            status_code=422,
            detail=f"Opening index out of range; blueprint has "
                   f"{len(floorplan.openings)} openings.",
        )
    deleted = {edit.id for edit in edits.rooms if edit.delete}
    if edits.exits is not None:
        remaining = set(rooms_by_id) - deleted
        unknown_exits = [room_id for room_id in edits.exits if room_id not in remaining]
        if unknown_exits:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown exit room id(s) {unknown_exits}; known: {sorted(remaining)}",
            )

    _snapshot(bp)
    renamed = 0
    for edit in edits.rooms:
        if edit.delete:
            continue
        if edit.label is not None:
            room = rooms_by_id[edit.id]
            room.label = edit.label.strip() or None
            room.label_source = "human" if room.label else None
            room.label_confidence = 1.0 if room.label else None
            room.label_reason = "set by a person" if room.label else None
            renamed += 1

    if deleted:
        floorplan.rooms = [room for room in floorplan.rooms if room.id not in deleted]
        floorplan.exits = [room_id for room_id in floorplan.exits if room_id not in deleted]

    drop = set(edits.delete_openings)
    removed_openings = len(drop)
    if drop:
        floorplan.openings = [
            opening for index, opening in enumerate(floorplan.openings)
            if index not in drop
        ]

    if edits.exits is not None:
        floorplan.exits = list(dict.fromkeys(edits.exits))

    floorplan.warnings.append(
        f"Manual edits: renamed {renamed}, deleted {len(deleted)} room(s), "
        f"removed {removed_openings} opening(s), exits {floorplan.exits or 'not set'}."
    )

    if bp.get("graph") is not None:
        bp["graph"] = build_skg(floorplan)
        store.save(blueprint_id, bp["graph"])

    return BlueprintSummary(
        id=blueprint_id, filename=bp["filename"], status=bp["status"],
        floorplan=floorplan,
    )


# --- Organic corrections: people and the LLM ---------------------------------
def _review_on_upload() -> bool:
    import os

    return os.getenv("LLM_REVIEW_ON_UPLOAD", "0").strip().lower() in {"1", "true", "yes", "on"}



HISTORY_LIMIT = 30


def _snapshot(bp: dict) -> None:
    """Keep the plan as it was, so any edit (a person's or the LLM's) can be undone."""
    history = bp.setdefault("history", [])
    history.append(bp["floorplan"].model_copy(deep=True))
    del history[:-HISTORY_LIMIT]


def _draft(blueprint_id: str) -> tuple[dict, NormalizedFloorplan]:
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp:
        raise HTTPException(status_code=404, detail="Blueprint not found")
    floorplan = bp.get("floorplan")
    if floorplan is None:
        raise HTTPException(status_code=409, detail="Blueprint has no parsed floorplan")
    return bp, floorplan


def _refresh_graph(blueprint_id: str, bp: dict) -> None:
    if bp.get("graph") is not None:
        bp["graph"] = build_skg(bp["floorplan"])
        store.save(blueprint_id, bp["graph"])


def _prune_assumptions(floorplan: NormalizedFloorplan, ops: list) -> None:
    """Drop suggestions a person has overtaken: names for rooms they named,
    the same opening or stair already dealt with, and, once numbers have
    shifted (something was deleted or merged), anything that points at them."""
    rooms = {room.id: room for room in floorplan.rooms}
    same_numbers = {"set_label", "set_opening_kind", "confirm_stair", "mark_exit", "swap_rooms", "add_opening"}
    renumbered = any(op.op not in same_numbers for op in ops)
    done = {(kind, getattr(op, kind)) for op in ops for kind in ("opening", "stair") if hasattr(op, kind)}
    keep = []
    for a in floorplan.assumptions:
        op = a.op or {}
        if op.get("op") == "set_label":
            room = rooms.get(op.get("room"))
            if room is None or (room.label_source == "human" and not a.applied):
                continue
        elif a.op and any((kind, op.get(kind)) in done for kind in ("opening", "stair")):
            continue
        elif renumbered and not (a.op is None and a.target in rooms):
            continue
        keep.append(a)
    floorplan.assumptions = keep


class CorrectionRequest(BaseModel):
    text: str
    dry_run: bool = False  # only show what would change


class EditOpsRequest(BaseModel):
    ops: list[dict] = []
    accept: list[int] = []  # positions in floorplan.assumptions to accept


class CorrectionResponse(BlueprintSummary):
    understood: list[str]     # the ops in words, so a misread is visible
    changes: list[str]
    notes: list[str]
    interpreted_by: str
    applied: bool
    can_undo: bool


def _apply_and_record(blueprint_id: str, bp: dict, floorplan: NormalizedFloorplan,
                      ops: list, text: str, by: str, notes: list[str],
                      dry_run: bool = False) -> CorrectionResponse:
    target = floorplan.model_copy(deep=True) if dry_run else floorplan
    if not dry_run:
        _snapshot(bp)
    try:
        result = apply_ops(target, ops, source="human")
    except EditError as exc:
        if not dry_run:
            bp["history"].pop()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not dry_run:
        floorplan.corrections.append(Correction(
            text=text, ops=[op.model_dump(exclude_none=True) for op in ops],
            interpreted_by=by, notes=[*notes, *result.notes]))
        _prune_assumptions(floorplan, ops)
        if result.messages:
            floorplan.warnings.append(f"Correction ({by}): " + "; ".join(result.messages) + ".")
        _refresh_graph(blueprint_id, bp)
    return CorrectionResponse(
        id=blueprint_id, filename=bp["filename"], status=bp["status"],
        floorplan=target, understood=[describe_op(op) for op in ops],
        changes=result.messages, notes=[*notes, *result.notes],
        interpreted_by=by, applied=not dry_run,
        can_undo=bool(bp.get("history")),
    )


@router.post("/{blueprint_id}/corrections", response_model=CorrectionResponse)
def correct_blueprint(blueprint_id: str, body: CorrectionRequest):
    """Fix the plan in plain words: "room 3 is the sauna", "rooms 1, 3 and 4
    are one bathroom", "the stair in the living room is a fireplace",
    "opening 12 is a door", "delete room 7", "the hall is the exit".

    The LLM (USE_LLM=1) reads the sentence against the plan; without it,
    rules do. The answer says what was understood, and POST /{id}/undo
    reverts it. Names a person gives are never overwritten by OCR, fixtures
    or the LLM review.
    """
    bp, floorplan = _draft(blueprint_id)
    if body.text.strip().lower() in {"undo", "undo that", "revert", "go back"}:
        return undo_blueprint(blueprint_id)
    try:
        reading = interpret(body.text, floorplan)
    except EditError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _apply_and_record(blueprint_id, bp, floorplan, reading.ops, body.text,
                             reading.by, reading.notes, dry_run=body.dry_run)


@router.post("/{blueprint_id}/edits", response_model=CorrectionResponse)
def edit_ops(blueprint_id: str, body: EditOpsRequest):
    """Apply structured ops (see app/edits.py), or accept review suggestions by
    their position in `floorplan.assumptions`."""
    bp, floorplan = _draft(blueprint_id)
    try:
        ops = parse_ops(body.ops) + assumption_ops(floorplan.assumptions, body.accept)
    except Exception as exc:  # noqa: BLE001 - pydantic errors as 422
        raise HTTPException(status_code=422, detail=f"Bad op: {exc}") from exc
    if not ops:
        raise HTTPException(status_code=422, detail="No ops given.")
    accepted = [floorplan.assumptions[i] for i in body.accept
                if 0 <= i < len(floorplan.assumptions)]
    text = "; ".join(describe_op(op) for op in ops)
    if accepted:
        text = "accepted: " + text
    return _apply_and_record(blueprint_id, bp, floorplan, ops, text, "structured", [])


@router.post("/{blueprint_id}/undo", response_model=CorrectionResponse)
def undo_blueprint(blueprint_id: str):
    """Revert the last correction, edit or review."""
    bp, _ = _draft(blueprint_id)
    history = bp.get("history") or []
    if not history:
        raise HTTPException(status_code=409, detail="Nothing to undo.")
    bp["floorplan"] = history.pop()
    _refresh_graph(blueprint_id, bp)
    return CorrectionResponse(
        id=blueprint_id, filename=bp["filename"], status=bp["status"],
        floorplan=bp["floorplan"], understood=["undo"], changes=["reverted the last change"],
        notes=[], interpreted_by="structured", applied=True, can_undo=bool(history),
    )


class ApplySuggestion(BaseModel):
    id: str                 # a suggestion's `id` from GET /{id}/suggestions


@router.get("/{blueprint_id}/suggestions")
def plan_suggestions(blueprint_id: str):
    """Small improvements that leave the walls alone: swap two rooms' uses,
    add a window or a door, move a door (see app/analysis/improve.py)."""
    bp = BLUEPRINTS.get(blueprint_id)
    if bp is None or bp.get("floorplan") is None:
        raise HTTPException(status_code=404, detail="Blueprint not found.")
    return improve.report(bp["floorplan"])


@router.post("/{blueprint_id}/suggestions/apply", response_model=CorrectionResponse)
def apply_suggestion(blueprint_id: str, body: ApplySuggestion):
    """Apply one suggestion; POST /{id}/undo reverts it. Suggestions are worked
    out again from the plan as it is now, so a stale one cannot be applied."""
    bp, floorplan = _draft(blueprint_id)
    chosen = next((s for s in improve.suggest(floorplan) if s.id == body.id), None)
    if chosen is None:
        raise HTTPException(status_code=409, detail="That suggestion no longer fits the plan; refresh the list.")
    return _apply_and_record(blueprint_id, bp, floorplan, parse_ops(chosen.ops),
                             f"improvement: {chosen.title}", "structured", [])


class ReviewRequest(BaseModel):
    apply: bool = True           # name unnamed rooms on their own when confident
    min_confidence: float = 0.6


class ReviewResponse(BlueprintSummary):
    source: str                  # "llm" or "rules"
    applied: int
    suggestions: int
    notes: list[str]


@router.post("/{blueprint_id}/review", response_model=ReviewResponse)
def review_blueprint(blueprint_id: str, body: ReviewRequest | None = None):
    """Let the LLM (or, without one, simple rules) make the calls geometry
    cannot: what each room is, and which stairs/doors/windows look wrong.

    Room names are applied only to rooms nobody named; doubts about
    detections stay as suggestions (`floorplan.assumptions`) that a person
    accepts with POST /{id}/edits {"accept": [i]}.
    """
    body = body or ReviewRequest()
    bp, floorplan = _draft(blueprint_id)
    _snapshot(bp)
    source, found, notes = review_plan(floorplan, apply=body.apply,
                                       min_confidence=body.min_confidence)
    applied = sum(1 for a in found if a.applied)
    if not applied:
        bp["history"].pop()   # the plan is as it was: nothing for "undo" to take back
    if applied:
        named = ", ".join(f"{a.target} = {a.claim}" for a in found if a.applied)
        floorplan.warnings.append(f"Review ({source}) assumed: {named}.")
    _refresh_graph(blueprint_id, bp)
    return ReviewResponse(
        id=blueprint_id, filename=bp["filename"], status=bp["status"],
        floorplan=floorplan, source=source, applied=applied,
        suggestions=len(found) - applied, notes=notes,
    )


class HudRoom(BaseModel):
    id: str
    label: str | None
    centroid: tuple[float, float]
    polygon: list[Point]


class HudOverlay(BaseModel):
    blueprint_id: str
    query: str | None
    intent: str | None
    path: list[str]
    rooms: list[HudRoom]
    pixels_per_meter: float | None
    bounds: tuple[float, float, float, float]


@router.get("/{blueprint_id}/hud", response_model=HudOverlay)
def query_hud(blueprint_id: str):
    """Geometry for drawing the last query's answer over the plan (Phase 6).

    `path` is the room sequence (empty for non-path answers such as area);
    `rooms` carries every room polygon + centroid so a 2D canvas or the 3D scene
    can highlight the route without a second round-trip.
    """
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp:
        raise HTTPException(status_code=404, detail="Blueprint not found")
    floorplan = bp.get("floorplan")
    if floorplan is None:
        raise HTTPException(status_code=409, detail="Blueprint has no parsed floorplan")
    last = bp.get("last_query")
    if last is None:
        raise HTTPException(status_code=404, detail="No query has run for this blueprint yet.")

    result = last["result"]
    if result.get("path"):
        path = list(result["path"])
    elif result.get("room"):
        path = [result["room"]]
    else:
        path = []

    rooms = [
        HudRoom(
            id=room.id, label=room.label,
            centroid=(sum(p.x for p in room.polygon) / len(room.polygon),
                      sum(p.y for p in room.polygon) / len(room.polygon)),
            polygon=room.polygon,
        )
        for room in floorplan.rooms
        if len(room.polygon) >= 3
    ]
    return HudOverlay(
        blueprint_id=blueprint_id, query=last.get("text"), intent=last.get("intent"),
        path=path, rooms=rooms,
        pixels_per_meter=floorplan.pixels_per_meter, bounds=floorplan.bounds,
    )


class EgressRoom(BaseModel):
    room_id: str
    label: str | None
    reachable: bool
    path: list[str] | None
    hops: int | None
    approx_distance_m: float | None


class NarrowOpening(BaseModel):
    index: int
    width_m: float


class EgressReport(BaseModel):
    blueprint_id: str
    exits: list[str]
    provisional_exits: bool
    min_door_width_m: float
    narrow_doors: list[NarrowOpening]
    rooms: list[EgressRoom]
    basis: list[str]


@router.get("/{blueprint_id}/egress", response_model=EgressReport)
def egress_report(blueprint_id: str,
                  min_door_width_m: float = Query(0.9, gt=0, le=3.0)):
    """Per-room route to the nearest exit + door widths below a caller threshold.

    This is a graph report, not a code compliance verdict: hops are room-to-room
    steps, `approx_distance_m` is straight-line between room centroids (a proxy,
    not a walking distance), and the width threshold is the caller's assumption.
    """
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp:
        raise HTTPException(status_code=404, detail="Blueprint not found")
    floorplan = bp.get("floorplan")
    if floorplan is None:
        raise HTTPException(status_code=409, detail="Blueprint has no parsed floorplan")
    skg = store.get(blueprint_id)
    if skg is None:
        raise HTTPException(
            status_code=409,
            detail="Confirm the blueprint first: egress runs on the graph.",
        )

    centroids = {
        room_id: geometry.centroid
        for room_id, geometry in skg.room_geometry.items()
    }

    def route(room_id: str) -> EgressRoom:
        try:
            result = skg.check_egress(room_id)
        except ValueError:
            return EgressRoom(room_id=room_id, label=_label_of(floorplan, room_id),
                              reachable=False, path=None, hops=None,
                              approx_distance_m=None)
        path = result["path"]
        distance = sum(
            centroids[a].distance(centroids[b])
            for a, b in zip(path, path[1:])
            if a in centroids and b in centroids
        )
        return EgressRoom(
            room_id=room_id, label=_label_of(floorplan, room_id), reachable=True,
            path=path, hops=result["hops"], approx_distance_m=round(distance, 2),
        )

    narrow = [
        NarrowOpening(index=index, width_m=opening.width_m)
        for index, opening in enumerate(floorplan.openings)
        if opening.kind == "door" and opening.width_m < min_door_width_m
    ]
    return EgressReport(
        blueprint_id=blueprint_id,
        exits=sorted(skg.exits),
        provisional_exits=not skg.exits,
        min_door_width_m=min_door_width_m,
        narrow_doors=narrow,
        rooms=[route(room.id) for room in floorplan.rooms],
        basis=[
            "Routes are graph hops between rooms, not measured walking distance; "
            "approx_distance_m is straight-line between room centroids.",
            "Door widths are the detected/entered opening widths; verify them against "
            "the drawn plan before citing compliance.",
            f"The {min_door_width_m:g} m threshold is the caller's assumption, not a "
            "quoted code value; pass ?min_door_width_m= to change it.",
            "Exits are the rooms the user marked; when none are marked, leaf rooms are "
            "used provisionally (provisional_exits=true).",
        ],
    )


def _label_of(floorplan, room_id: str) -> str | None:
    return next((room.label for room in floorplan.rooms if room.id == room_id), None)


def glb_disposition(name: str) -> str:
    """A download name from the plan's own (which may hold any characters)."""
    from urllib.parse import quote

    stem = Path(name).stem if Path(name).suffix.lower() in SUPPORTED_EXTS | {".ifc"} else name
    return f"inline; filename*=UTF-8''{quote(stem or 'house', safe='')}.glb"


@router.get("/{blueprint_id}/glb")
def blueprint_glb(blueprint_id: str,
                  roof: bool = Query(True, description="Add a simple gable roof "
                                     "(node 'roof'; the viewer can hide it)."),
                  ceiling: bool = Query(True, description="Add a flat ceiling at wall "
                                        "height (node 'ceiling'; the viewer shows it in VR).")):
    """Convenience alias: extrude the stored floorplan and return the GLB bytes."""
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp:
        raise HTTPException(status_code=404, detail="Blueprint not found")
    floorplan = bp.get("floorplan")
    if floorplan is None:
        raise HTTPException(status_code=409, detail="Blueprint has no parsed floorplan")

    from app.mesh.builder import MeshOptions, build_glb

    try:
        result = build_glb(floorplan, MeshOptions(include_roof=roof, include_ceiling=ceiling))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Could not build mesh: {exc}") from exc
    return Response(
        content=result.glb, media_type="model/gltf-binary",
        # Rebuilt after every correction: never let the browser reuse an old one.
        headers={"Content-Disposition": glb_disposition(bp["filename"]),
                 "Cache-Control": "no-store"},
    )


@router.post("/{blueprint_id}/confirm")
def confirm_blueprint(blueprint_id: str):
    """Lock the (possibly human-corrected) draft graph in as ground truth:
    build the SKG from the parsed floorplan and register it in the graph
    store so /api/query/ can answer against it."""
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp:
        raise HTTPException(status_code=404, detail="Blueprint not found")
    if not bp.get("floorplan"):
        raise HTTPException(status_code=409, detail="Nothing to confirm: blueprint has no parsed floorplan.")
    graph = build_skg(bp["floorplan"])
    store.save(blueprint_id, graph)
    bp["graph"] = graph
    bp["status"] = "confirmed"
    return {"id": blueprint_id, "status": "confirmed"}
