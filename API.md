# Spatial Copilot — API Reference

Base URL (local demo): `http://<host>:8000` (or `https://<host>:8000` when TLS is on — required for WebXR on phones).

- **Interactive docs (Swagger UI):** `GET /docs` — served from local static assets, no CDN needed.
- **Machine-readable spec:** `GET /openapi.json`.
- **Auth:** none. This is a local-network demo build; CORS is wide open (`*`). Do not expose it publicly.
- **Content types:** JSON unless noted. File upload uses `multipart/form-data`. GLB responses use `model/gltf-binary`.

## Conventions

- All coordinates and lengths are normalised to **metres**. Plan geometry lives in 2D (`x`, `y`); the 3D mesh maps plan `y` onto world `z` and extrudes height along world `y`, with the floor pinned to `y = 0`.
- Every response that carries a warning list (`warnings: string[]`) surfaces parser/mesh caveats inline — read them; they flag guessed units, inferred rooms, missing room layers, etc.
- Error responses use FastAPI's standard shape: `{"detail": "<message>"}` with an appropriate HTTP status (see each endpoint).

---

## Core data models

These Pydantic shapes appear across endpoints (`app/models.py`).

### `Point`
```json
{ "x": 1.23, "y": 4.56 }
```

### `Wall`
```json
{ "start": { "x": 0.0, "y": 0.0 }, "end": { "x": 8.0, "y": 0.0 }, "thickness_m": 0.25 }
```
`thickness_m` is the measured wall thickness (raster engines, double-line DXF); `null` means
the mesh uses `wall_thickness_m`.

### `Room`
| Field | Type | Notes |
|---|---|---|
| `id` | string | e.g. `"room_0"` |
| `label` | string \| null | OCR/text label if found (e.g. `"Kitchen"`), else null |
| `polygon` | `Point[]` | exterior ring, counter-clockwise, no repeated closing point |
| `area_m2` | float | polygon area in m² |
| `inferred` | bool | true if derived from wall loops rather than a dedicated rooms layer |
| `label_source` | string \| null | where the name came from: `human`, `drawing` (DXF text), `ocr`, `fixtures`, `llm`, `rules`. Automatic passes never overwrite `human` |
| `label_confidence` | float \| null | for automatic names |
| `label_reason` | string \| null | why an automatic pass chose it, e.g. `"a bathtub drawn in a 6.2 m² room"` |

### `Opening`
A door or window: the segment across the gap in a wall (metres, y-up). Produced by the
YOLO engine; empty for DXF and the OpenCV engine.
| Field | Type | Notes |
|---|---|---|
| `kind` | `"door" \| "window"` | |
| `start`, `end` | `Point` | the two wall ends the opening spans (the gap), not the door leaf |
| `width_m` | float | segment length, i.e. the clear opening width |
| `wall_index` | int \| null | index into `walls` when the opening is close to a detected wall |
| `confidence` | float | model score (1.0 for non-ML parsers) |
| `verified` | bool | a person confirmed or corrected it |

### `NormalizedFloorplan`
The single intermediate representation every parser converges to.
| Field | Type | Notes |
|---|---|---|
| `source_format` | string | e.g. `"dxf"`, `"raster"`, `"sample"` |
| `units` | string | always `"m"` after normalisation |
| `bounds` | `[minx, miny, maxx, maxy]` | 4-tuple, metres |
| `walls` | `Wall[]` | |
| `rooms` | `Room[]` | may be empty (rooms not yet inferred — see Phase 3) |
| `openings` | `Opening[]` | doors/windows from every parser (DXF names/arcs, OpenCV wall gaps, YOLO masks) |
| `stairs` | `Stair[]` | raster plans: `polygon` (footprint, m), `treads`, `tread_depth_m`, `width_m`, `room_id`, `confidence`, `verified` |
| `fixtures` | `Fixture[]` | raster plans: `kind` (`round` = toilet/basin, `bathtub`), `center`, `size_m`, `room_id` |
| `assumptions` | `Assumption[]` | latest review: `target`, `claim`, `reason`, `confidence`, `source` (`llm`/`rules`), `op` (the edit it implies), `applied` |
| `corrections` | `Correction[]` | what people said, in order: `text`, `ops`, `interpreted_by` (`llm`/`rules`/`structured`), `notes` |
| `pixels_per_meter` | float \| null | raster only: the px/m the image was measured at (drives `/calibrate`); null for DXF/sample |
| `exits` | `string[]` | room ids the user marked as building exits (via `PATCH`); egress prefers them over the leaf-room guess |
| `warnings` | `string[]` | parser caveats |

---

## System

### `GET /`
Redirects (307) to the app, `/static/ui/index.html`. The API docs are at `/docs`.

### `GET /health`
Liveness check.
- **200** → `{"status": "ok"}`

---

## Blueprints — ingestion (`/api/blueprints`)

### `POST /api/blueprints/upload`
Upload a blueprint file, parse it into a `NormalizedFloorplan`, and store it as a draft.

- **Input:** `multipart/form-data`
  - `file` (required) — `.dxf`, or a raster `.png .jpg .jpeg .bmp .tif .tiff .webp .pdf`
    (PDF is rasterised at ~200 DPI, first page only).
- **Query params (raster only):**
  | Param | Default | Notes |
  |---|---|---|
  | `pixels_per_meter` | uncalibrated | real-world scale; omit to estimate from wall thickness (flagged in `warnings`) |
  | `engine` | `auto` | `auto` = YOLO when a checkpoint exists, else OpenCV · `yolo` = force the model (walls + rooms + doors + windows) · `opencv` = force pure geometry (walls + enclosed regions) |
  | `conf` | `0.25` | YOLO detection confidence (0.05–0.95) |
  | `labels` | `off` | `on` = run PaddleOCR and name rooms during the upload. Slow (~40–110 s/image on CPU), so it is off by default; prefer `POST /{id}/labels` after checking the parse. |
  | `units` | file `$INSUNITS` | DXF only: `mm`, `cm`, `m`, `in` or `ft` overrides a missing/wrong unit header. A plan footprint outside 2–500 m raises a warning suggesting this. |
- **Output (200):** `BlueprintSummary`
  ```json
  {
    "id": "2f0b0ec8-...",
    "filename": "floorplan.dxf",
    "status": "draft_ready",
    "floorplan": { /* NormalizedFloorplan, or null */ }
  }
  ```
  `status` is one of `"processing" | "draft_ready" | "confirmed"`.
- **Errors:**
  - **415** — unsupported file type.
  - **422** — file parsed but no walls/rooms found, malformed DXF, `engine=yolo` with no
    usable checkpoint, or an unknown `engine` value.

`engine=auto` falls back to OpenCV (and logs why) if the model raises on an unusual drawing;
`engine=yolo` surfaces the error instead.

### `POST /api/blueprints/example`
A small made-up house (six rooms), stored like an upload. No body. **Output (200):** `BlueprintSummary`.

### `POST /api/blueprints/{blueprint_id}/redesign`
`{"text": "a bigger kitchen and a second bathroom"}` gives `{ "reply", "read_by", "wish", "versions": [{ "title", "changes",
"notes", "rooms", "walls": {"built", "down"}, "floorplan" }] }`, best first, at most three. The plan is not changed.
**422** with the reason when the wish is not understood or cannot be done.
`POST .../redesign/{n}/use` makes version `n` (from 1) the plan; `/undo` takes it back. **409** when there is no such
version or the plan was changed since.

### `GET /api/blueprints/{blueprint_id}/suggestions`
Small improvements worked out from the plan: `{ "suggestions": [{ "id", "title", "why", "change", "rooms", ... }] }`.
`POST .../suggestions/apply` with `{"id": "..."}` makes one; `/undo` takes it back.

### `GET /api/blueprints/{blueprint_id}`
Fetch the current state/summary of a stored blueprint.
- **Path param:** `blueprint_id` (UUID string from upload).
- **Output (200):** `BlueprintSummary` (the `floorplan` field is omitted/`null` on this route — use `/floorplan` for geometry).
- **Errors:** **404** — unknown blueprint id.

### `GET /api/blueprints/{blueprint_id}/floorplan`
Fetch the parsed geometry for a blueprint.
- **Path param:** `blueprint_id`.
- **Output (200):** `NormalizedFloorplan`.
- **Errors:** **404** — unknown id, or no floorplan parsed.

### `POST /api/blueprints/{blueprint_id}/confirm`
Lock the (human-verified) draft as ground truth: builds the SKG from the parsed floorplan
(`app/skg/from_floorplan.py`) and registers it in the graph store (`app/skg/store.py`) so
`POST /api/query/` can answer against it. Queries are intended to run only against confirmed graphs.
- **Path param:** `blueprint_id`.
- **Output (200):** `{"id": "<blueprint_id>", "status": "confirmed"}`
- **Errors:** **404** — unknown id. **409** — blueprint has no parsed floorplan to build from.

### `GET /api/blueprints/{blueprint_id}/image`
The source raster, for a verification overlay or the calibration page. PDFs are rasterised to
PNG (first page) on the fly.
- **Output (200):** `image/*` bytes.
- **Errors:** **404** — unknown id or source file gone. **422** — the file cannot be rasterised.

### `POST /api/blueprints/{blueprint_id}/calibrate`
Fix the raster scale after a human measured a known dimension (Phase 2). Geometry is linear in
`pixels_per_meter`, so the parsed floorplan is **rescaled in place** — no re-parse, no model
run — and walls, rooms, opening widths, room areas, the 3D mesh and any confirmed graph all move
to the new scale together.

- **Input (JSON):** either the scale directly, or a two-point measurement:

  ```json
  { "pixels_per_meter": 48.5 }
  ```
  ```json
  { "pixel_a": [120, 340], "pixel_b": [640, 340], "distance_m": 4.2 }
  ```
  or give the printed dimension instead of converting it yourself:

  ```json
  { "pixel_a": [120, 340], "pixel_b": [640, 340], "distance_text": "12'-6\"" }
  ```

  `distance_text` accepts feet-inches (`12'-6"`, `6"`, `12'-6 1/2"`), metric with a
  unit (`3500 mm`, `350 cm`, `3.5 m`, `3,5 m`) and bare architectural numbers
  (`3500` = mm). Ambiguous strings (`12`, `1:100`, `13.6 m²`) are rejected with 422
  rather than guessing.

  `pixel_a`/`pixel_b` are in **source-image pixels** (y-down, as the browser sees them).
  `distance_m` is the real length between the clicked points.
- **Output (200):** `BlueprintSummary` with the rescaled `floorplan`
  (`pixels_per_meter` updated, `warnings` gains a `Scale calibrated: …` line).
- **Errors:**
  - **404** — unknown blueprint id.
  - **409** — blueprint has no parsed floorplan.
  - **422** — no measurement supplied, identical points, a distance ≤ 5 cm, an implausible
    scale, or a DXF floorplan (already in metres, nothing to calibrate).

  A confirmed graph is rebuilt automatically at the new scale. UI: `/static/calibrate.html`
  (also linked from the 3D viewer as **Calibrate scale**).

### `POST /api/blueprints/{blueprint_id}/labels`
Read room names from the stored source raster with PaddleOCR and attach them to the parsed
rooms (Phase 3). On demand because OCR costs ~40–110 s/image on CPU; run it after checking the
parse. Labels are what let `area of the kitchen` work instead of `room_7`.

Assignment rules (conservative — a missed label is cosmetic, a wrong one corrupts queries):
- a text centre inside a room polygon names that room; if several land in one room, the most
  confident wins, then the shorter text;
- a still-unnamed room may take the nearest unclaimed text within **0.35 m** (labels sit on the
  wall line); one detection never names two rooms;
- dimension strings/paper sizes/north arrows are rejected (`12'-6"`, `3.5`, `A4`, `SCALE`, …);
- duplicate names get a suffix (`Bedroom`, `Bedroom 2`);
- common Finnish CubiCasa abbreviations are expanded (`OH` → `Living Room`, `MH` → `Bedroom`,
  `KPH`/`PESU` → `Bathroom`, `SK` → `Utility Room`, `VH` → `Closet`, …).

- **Path param:** `blueprint_id`.
- **Query param:** `min_confidence` (default `0.5`, 0.05–0.99).
- **Output (200):** `BlueprintSummary` + `detections`, `labelled`, `unlabelled`;
  `floorplan.rooms[].label` is populated, and a confirmed graph is rebuilt so queries see the
  names. `floorplan.warnings` gains an `OCR labels: named N/M rooms …` line.
- **Errors:**
  - **404** — unknown blueprint id.
  - **409** — no parsed floorplan.
  - **422** — DXF source (already has metre coordinates), no raster scale, or OCR unavailable
    (`pip install paddleocr paddlepaddle`).

  UI: `/static/calibrate.html` → **Read room labels**.

### `GET /api/blueprints/{blueprint_id}/dimensions`
OCR the source raster and return the dimension strings that parse to a length
(Phase 2 follow-up). A printed dimension does not say which line it measures, so this is a
pick-list: click the two ends of that dimension line, then send the text near it as
`distance_text` to `/calibrate`.

- **Query param:** `min_confidence` (default `0.5`).
- **Output (200):**
  ```json
  { "image_size": [1826, 1349],
    "dimensions": [ { "text": "10'-6\"", "value_m": 3.2004,
                      "confidence": 0.96, "center": [842.0, 511.5] } ] }
  ```
- **Errors:** **404** unknown id · **422** DXF source, OCR not installed, or OCR failed.
  Slow (~40–110 s/image on CPU) — call it only when calibrating.

### `PATCH /api/blueprints/{blueprint_id}`
Human verification edits (Phase 5): rename or delete detected rooms, drop a wrong door/window
detection, and mark which rooms are building exits. Edits land on the draft floorplan and, if
the blueprint is already confirmed, the graph is rebuilt immediately so queries see them. All
ids/indexes are validated **before** anything is applied, so a bad edit cannot half-apply.

- **Input (JSON):** every field optional
  ```json
  {
    "rooms": [ { "id": "room_3", "label": "Kitchen" },
               { "id": "room_7", "delete": true } ],
    "delete_openings": [2],
    "exits": ["room_0"]
  }
  ```
  `delete_openings` indexes into `floorplan.openings`. `exits` replaces the exit set (send `[]`
  to clear it); the egress check stops guessing leaf rooms once any exit is marked.
- **Output (200):** `BlueprintSummary` with the edited `floorplan`; `warnings` gains a
  `Manual edits: …` line.
- **Errors:** **404** unknown id · **409** no parsed floorplan · **422** unknown room id,
  opening index out of range, or an exit naming a deleted/unknown room.

### Edit ops
Every change below goes through the same ops (`app/edits.py`). Opening and stair numbers are
indexes into `floorplan.openings` / `floorplan.stairs` as they were before the batch. A batch is
all-or-nothing. Rooms can be referred to by id (`room_3`), number (`3`), or label, typos included.
```json
{"op":"set_label","room":"room_3","label":"Sauna"}
{"op":"merge_rooms","rooms":["room_1","room_3"],"label":"Bathroom"}
{"op":"delete_room","room":"room_7"}
{"op":"set_opening_kind","opening":4,"kind":"door"}
{"op":"delete_opening","opening":4}
{"op":"delete_stair","stair":0}
{"op":"confirm_stair","stair":0}
{"op":"mark_exit","room":"room_2","exit":true}
```
`merge_rooms` unions the polygons, bridging the wall between them; it refuses rooms that do not
touch. Its area is the sum of the rooms' floor areas, and stairs, fixtures and exits follow the
surviving id. Automatic sources (LLM, rules) may only `set_label`, and only on rooms no person named.

### `POST /api/blueprints/{blueprint_id}/corrections`
A correction in plain words. With `USE_LLM=1` the local model maps it to ops against a measured
description of the plan; invalid or inapplicable ops are dropped with a note. Without the LLM,
or when its answer is unusable, rules read it.
- **Input:** `{"text": "rooms 1, 3 and 4 are one bathroom; the stair in the WC is a bench", "dry_run": false}`.
  The text `"undo"` is the same as `POST /undo`.
- **Output (200):** `BlueprintSummary` plus `understood` (the ops in words), `changes`, `notes`
  (e.g. "room_3 is 1.2 m², small for a Bedroom"), `interpreted_by`, `applied`, `can_undo`.
  The correction is appended to `floorplan.corrections`, and a confirmed graph is rebuilt.
- **Errors:** **404** · **409** no floorplan · **422** not understood (the detail gives examples)
  or an op that cannot apply (unknown room, rooms not adjacent, ...).

### `POST /api/blueprints/{blueprint_id}/edits`
Structured ops, or accept review suggestions: `{"ops": [...], "accept": [2, 5]}`. `accept` takes
positions in `floorplan.assumptions`. Same output as `/corrections`.

### `POST /api/blueprints/{blueprint_id}/undo`
Reverts the last correction, edit, `PATCH` or review (up to 30 steps). **409** when there is
nothing to undo.

### `POST /api/blueprints/{blueprint_id}/review`
Assumptions the geometry cannot make: room types, and doubtful detections.
- **Input (optional):** `{"apply": true, "min_confidence": 0.6}`.
- **Behaviour:** the LLM (or, without one, rules) returns room types with a confidence and a
  reason, plus issues (`stair 0` → delete, `opening 4` → door, ...). With `apply`, room types at or
  above `min_confidence` name rooms that have no name or only an automatic one. Issues are only
  suggestions, accepted with `/edits {"accept": [i]}`.
- **Output (200):** `BlueprintSummary` plus `source` (`llm`/`rules`), `applied`, `suggestions`, `notes`.
  Upload runs this review only with `?review=on`, or `?review=auto` (the default) when
  `USE_LLM=1` and `LLM_REVIEW_ON_UPLOAD=1` (a CPU model adds about a minute).

### `GET /api/llm/status`
`{"enabled", "model", "url", "reachable", "model_available", "models", "last_error"}`. Configure
the LLM with `USE_LLM=1`, `OLLAMA_MODEL` (e.g. `qwen3.5:4b`; unset picks a pulled model),
`OLLAMA_URL` / `OLLAMA_HOST`, `OLLAMA_TIMEOUT` (300), `OLLAMA_NUM_CTX` (4096), `OLLAMA_THINK` (0)
and `OLLAMA_KEEP_ALIVE` (30m). Corrections and queries try rules first and use the model only
for what the rules cannot read.

### `POST /api/blueprints/ocr`
Stage 3 of the CV pipeline: OCR a **raster** blueprint for room labels and dimension strings.
Returns text + confidence + pixel-space boxes so the verification overlay can draw them
directly onto the source image. Uses PaddleOCR (lite), loaded once per process.

- **Input:** `multipart/form-data`
  - `file` (required) — a raster image (`.png .jpg .jpeg .bmp .tif .tiff .webp`).
- **Output (200):**
  ```json
  {
    "image_size": [600, 503],
    "detections": [
      { "text": "kitchen", "confidence": 1.0,
        "box": [[112,64],[157,64],[157,113],[112,113]],
        "center": [134.5, 88.5] }
    ]
  }
  ```
  `box` is 4 `(x, y)` corners; `center` is the box centroid. Both are in original
  image pixel coordinates.
- **Errors:**
  - **415** — file is not a raster image (e.g. a `.dxf`).

### `GET /api/blueprints/{blueprint_id}/glb`
Extrude the stored floorplan with the default mesh options and return the GLB bytes
(`model/gltf-binary`). Shortcut for the `/api/mesh/to-glb` POST → URL round-trip; rebuilds on
every call, so it always reflects `PATCH`/`/calibrate` edits (sent with `Cache-Control: no-store`).

- **Query:** `roof` (default `true`): add a simple gable roof as the node `roof`. It is assumed,
  not read from the plan: the outline's minimum rotated rectangle, ridge along the long side,
  30° pitch, 0.4 m overhang, gable ends closed. The viewer hides it while orbiting and shows it
  in VR; its *Roof* button overrides that.
- Doors and windows that rest on no wall in line with them (e.g. one detected inside a room or
  across a corridor) are left out of the 3D model instead of getting a floating lintel. The mesh
  warnings say how many.
- **Errors:** **404** unknown id · **409** no parsed floorplan · **422** mesh could not be built.

### `GET /api/blueprints/{blueprint_id}/hud`
Overlay payload for the **last query** on this blueprint: the room sequence to highlight plus
every room polygon/centroid, so a 2D canvas or the 3D scene can draw it without a second call.

- **Output (200):**
  ```json
  { "blueprint_id": "…", "query": "path from the kitchen to the bedroom",
    "intent": "find_path", "path": ["room_3", "room_5"],
    "rooms": [ { "id": "room_3", "label": "Kitchen",
                 "centroid": [2.1, 3.4],
                 "polygon": [ { "x": 0.0, "y": 0.0 }, "…" ] } ],
    "pixels_per_meter": 100.0, "bounds": [0.0, 0.0, 8.0, 6.0] }
  ```
  `path` is empty for answers that are not routes (e.g. area). Coordinates are plan metres.
- **Errors:** **404** unknown id or no query has run yet · **409** no parsed floorplan.

### `GET /api/blueprints/{blueprint_id}/egress`
Per-room route to the nearest exit plus door widths below a threshold. Runs on the
**confirmed graph**, so `/confirm` first.

- **Query param:** `min_door_width_m` (default `0.9`).
- **Output (200):**
  ```json
  { "blueprint_id": "…", "exits": ["room_0"], "provisional_exits": false,
    "min_door_width_m": 0.9, "narrow_doors": [ { "index": 2, "width_m": 0.8 } ],
    "rooms": [ { "room_id": "room_1", "label": "Bedroom", "reachable": true,
                 "path": ["room_1", "room_0"], "hops": 1, "approx_distance_m": 3.42 } ],
    "basis": [ "Routes are graph hops between rooms, not measured walking distance…" ] }
  ```
  `approx_distance_m` is straight-line between room centroids — a proxy, not a walking
  distance. `basis` states every assumption (width threshold, provisional exits) so nothing
  reads as a quoted code value.
- **Errors:** **404** unknown id · **409** no parsed floorplan or not confirmed.

---

## Mesh / 3D (`/api/mesh`)

### `POST /api/mesh/to-glb`
Extrude a stored blueprint's floorplan (or a built-in sample) into a 3D GLB, save it under `app/static/glb/`, and return its URL + geometry metadata.

- **Input:** JSON `MeshRequest`
  | Field | Type | Default | Notes |
  |---|---|---|---|
  | `blueprint_id` | string \| null | null | build from an uploaded blueprint |
  | `sample` | bool | false | build the synthetic sample instead |
  | `wall_height_m` | float | `2.7` | extrusion height for walls |
  | `wall_thickness_m` | float | `0.15` | default for walls with no measured `thickness_m` |
  | `include_floors` | bool | true | extrude room polygons as floor slabs |
  | `include_ceiling` | bool | false | add a ceiling slab at wall height |
  | `include_openings` | bool | true | cut detected doors/windows out of the walls |
  | `door_height_m` | float | `2.05` | void height for doors |
  | `window_sill_m` | float | `0.90` | bottom of the window void (sill is kept) |
  | `window_head_m` | float | `2.10` | top of the window void (lintel is kept) |

  Provide either `blueprint_id` **or** set `sample: true`.
  Openings come from the parsed floorplan (any parser); `include_openings: false` gives a
  solid-wall model for comparison. Heights/thickness must be positive and the window sill
  below the head, else 422.
- **Output (200):** `MeshResponse`
  ```json
  {
    "id": "c52491d1-...",
    "url": "/static/glb/c52491d1-....glb",
    "triangle_count": 348,
    "wall_area_m2": 16.33,
    "floor_area_m2": 0.0,
    "bounds": [minx, miny, minz, maxx, maxy, maxz],
    "warnings": ["No room polygons; no floor slab generated."]
  }
  ```
  `bounds` is a 6-tuple in world metres (floor sits at `miny = 0`).
- **Errors:**
  - **400** — neither `blueprint_id` nor `sample` provided.
  - **404** — unknown blueprint id, or it has no parsed floorplan.
  - **422** — nothing to extrude (no walls and no rooms).

### `GET /api/mesh/sample/glb`
Build (and cache) the synthetic sample GLB and return the raw bytes. Used by the viewer as its default scene — no upload required.
- **Output (200):** raw GLB bytes, `Content-Type: model/gltf-binary`.

---

## Query (`/api/query`)

### `POST /api/query/`
Accept a natural-language (or transcribed voice) command, translate it into one of a fixed set of structured graph queries, and execute it deterministically against the SKG. **The LLM never computes geometry** — it only picks a template and fills slots; all math happens in `app/skg/engine.py`.

- **Input:** JSON `QueryRequest`
  ```json
  { "blueprint_id": "2f0b0ec8-...", "text": "find the path from kitchen to bedroom" }
  ```
- **Output (200):** `QueryResponse`
  ```json
  {
    "structured_query": {
      "intent": "find_path",
      "room_from": "kitchen",
      "room_to": "bedroom",
      "room": null
    },
    "result": { /* intent-specific; see below */ }
  }
  ```
  `intent` ∈ `"find_path" | "compute_area" | "check_egress" | "unknown"`. Slot fields (`room_from`, `room_to`, `room`) are filled per intent; unused slots are `null`.
  - `find_path` → `result` carries a `path` (ordered room ids) and `hops` (edge count).
  - `compute_area` → `result` carries the resolved `room` id and `area_m2`.
  - `check_egress` → `result` carries nearest-exit `path`, `hops`, and `provisional_exits`
    (true when no exits were explicitly marked, so leaf rooms stand in — treat the route as a hint).
- **Errors:**
  - **422** — the text didn't match any query template, the named room is unknown/ambiguous,
    or there is no path between the two rooms.
  - **404** — no graph stored for that `blueprint_id` (blueprint not confirmed yet).
- **Status:** the app uses `/api/voice/{id}/ask`, which understands far more; this one is kept for scripts.
  Rules first, a running Ollama for the rest; neither ever computes geometry.

---

## Voice assistant (`/api/voice`)

The assistant answers one command at a time with a sentence to speak and actions for the views.
Rules read the usual phrasings; the LLM (when on) only routes the rest to one of the same
intents. Numbers come from the plan and the room graph. Works before `/confirm` (on a draft graph).

### `POST /api/voice/{blueprint_id}/ask`
- **Input:** `{ "text": "how do I get to the sauna", "here": {"x": 2.0, "y": 3.0} | null,
  "room": "room_0" | null, "allow_edits": true }`. `here` is where the user stands in plan metres
  (the viewer computes it from the GLB's `plan_origin` node); `room` is an alternative.
- **Output (200):**
  ```json
  {
    "text": "how do I get to the sauna",
    "reply": "From here to the sauna, go through the hall: 2 doors, about 9 metres.",
    "intent": "find_path",
    "actions": [
      {"type": "route", "rooms": ["room_0", "room_1", "room_3"], "points": [[2, 3], [5, 1.5], ...], "distance_m": 8.9},
      {"type": "highlight", "rooms": ["room_0", "room_1", "room_3"]}
    ],
    "result": {"path": ["room_0", "room_1", "room_3"], "hops": 2, "approx_distance_m": 8.9},
    "understood_by": "rules",
    "changed": false,
    "here": "room_0"
  }
  ```
  `intent` ∈ `go_to, find_path, check_egress, compute_area, total_area, where_am_i, where_is,
  room_info, list_rooms, count_rooms, describe_plan, roof, view, scenery, doors, furnish, cost, improve, daylight,
  ventilation, dark_rooms, correction, undo, help, unknown`.
  Action types: `teleport {room, point}`, `route {rooms, points, distance_m, exit?}`,
  `highlight {rooms}`, `roof {on}`, `view {mode: top|reset}`, `furnish {picked, look}` (furniture changed),
  `catalogue {group}` (show the furniture bar), `reload` (the plan changed).
  The body may carry `picked`, the id of the selected piece of furniture: "it" means that one.
  With `intent: "cost"`, `result` is the estimate described under *Cost*.
  A sentence the assistant cannot use still answers 200, with `intent: "unknown"` and a hint.
  Route lengths go room centre → door → room centre: an estimate, not a measured walk.
- **Errors:** 404 unknown blueprint, 409 no parsed plan, 422 empty text.

### `POST /api/voice/{blueprint_id}/listen`
Multipart: `audio` (webm/ogg/mp4/wav, under 10 MB) and optional form fields `x`, `y`, `room`,
`allow_edits`. Transcribes with Whisper on the server, then answers as `/ask`.
**503** when faster-whisper is not installed (the pages then use browser speech recognition).

### `POST /api/voice/transcribe?blueprint_id=`
Multipart `audio` → `{ "text", "language", "seconds" }`. With `blueprint_id`, the plan's room
names bias the transcription.

### `GET /api/voice/status`
`{ "stt": {"engine": "whisper" | "browser", "model", "installed", "enabled", "loaded", "hint"},
"tts": {"engine": "browser"}, "llm": {"enabled", "model", "reachable"} }`.
Settings: `WHISPER_MODEL` (default `base.en`), `WHISPER_DEVICE` (`cpu`), `USE_WHISPER=0`.

### GLB anchors
`GET /api/blueprints/{id}/glb` also carries empty nodes: `plan_origin` (plan point (0, 0)) and
`anchor_<room id>` (a point inside each room, on the floor). Plan (x, y) is world
(origin.x + x, 0, origin.z − y).

---

## Site screening (`/api/site`)

### `POST /api/site/report`
Deterministic screening (WORKPLAN Phase 10, minimal): per-window compass orientation
(from each window's matched wall + a north offset), glazing and window-to-floor ratio per
room, summer-noon sun height from latitude, and a cross-ventilation check. **No LLM and no
invented code numbers** — every limit is stated as a rule of thumb in `basis`.

Requires window openings (any parser that found windows: DXF, OpenCV or YOLO).

- **Input (JSON):**
  ```json
  { "blueprint_id": "…", "latitude": 55.0,
    "north_offset_deg": 0.0, "sill_m": 0.9, "head_m": 2.1 }
  ```
  - `latitude` (required, −90…90) — the only site coordinate used; longitude would shift
    clock time, which this proxy does not model.
  - `north_offset_deg` — rotate plan `+y` to true north (clockwise). Omitted/0 adds an
    `north_assumed` info finding.
  - `sill_m` / `head_m` — assumed window heights (glazing area = width × (head − sill)).
- **Output (200):**
  ```json
  { "blueprint_id": "…", "latitude": 55.0, "north_offset_deg": 0.0,
    "sill_m": 0.9, "head_m": 2.1, "summer_noon_altitude_deg": 58.4,
    "windows": [ { "index": 4, "room_id": "room_3", "bearing_deg": 180.0,
                   "sector": "S", "width_m": 1.6, "area_m2": 1.92 } ],
    "rooms": [ { "room_id": "room_3", "label": "Living", "floor_area_m2": 18.4,
                 "glazing_area_m2": 1.92, "window_to_floor": 0.104,
                 "sectors": ["S"] } ],
    "findings": [ { "severity": "warning", "category": "summer_sun_south",
                    "message": "Summer noon sun stands 58° high: …", "room_id": null } ],
    "basis": [ "Window height is assumed 0.9 m sill to 2.1 m head; …" ] }
  ```
  Findings are ranked warnings-first. `approx` values are explicit proxies:
  no energy, shading, or HVAC numbers are produced.
- **Errors:** **404** unknown id · **409** no parsed floorplan · **422** no windows, or
  invalid latitude/heights.

---

## Buildings (`/api/buildings`)

A building is a stack of blueprints, one per floor. Every level is also an ordinary
blueprint (plan, corrections, voice) under its own id.

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/buildings/status` | `{ifc: bool, radiance: {...}}` — which optional pieces are installed |
| `POST` | `/api/buildings/ifc` | multipart `file` (`.ifc`): one level per storey with doors; returns the building |
| `POST` | `/api/buildings` | `{name, blueprint_ids: [...]}` bottom first; upper floors auto-aligned (stairs over stairs, else outlines) |
| `POST` | `/api/buildings/split/{blueprint_id}` | a sheet with several floors side by side → one level each |
| `GET` | `/api/buildings/{id}?full=` | levels `{blueprint_id, name, elevation_m, height_m, offset{x,y}}`, `warnings`, `latitude`, `north_offset_deg`; `full=1` adds each floor plan |
| `POST` | `/api/buildings/{id}/levels` | `{blueprint_id, height_m?, name?, align?}` adds a floor on top |
| `PATCH` | `/api/buildings/{id}/levels/{i}` | `{name?, elevation_m?, height_m?, offset_x?, offset_y?}`; raising a floor or making it taller lifts the floors above |
| `DELETE` | `/api/buildings/{id}/levels/{i}` | removes a floor; the floors above come down |
| `GET` | `/api/buildings/{id}/glb?roof=&ceiling=` | all floors in one GLB; nodes `L{i}_walls`, `L{i}_floors`, `L{i}_stairs`, `L{i}_plan_origin`, `L{i}_anchor_<room>`, and `roof`/`ceiling` on the top floor |

## Light & air (`/api/environment`)

`POST /api/environment/blueprint/{id}` (one floor) or `POST /api/environment/building/{id}`
(every floor; stack ventilation through the stairs). Body, all optional:

```json
{"latitude": 10.0, "north_offset_deg": 0, "climate": "warm_humid|composite|hot_dry|cold",
 "sky_lux": 10000, "wind_mps": 2, "delta_t_k": 3, "openable_fraction": 0.5,
 "glazing_factor": 0.6, "grid_m": 0.5, "storey_height_m": 2.7,
 "engine": "auto|builtin|radiance", "quality": "fast|accurate"}
```

Response:

```json
{"engine": "radiance", "sky_lux": 10000, "climate": "composite",
 "levels": [{"index": 0, "name": "Ground floor", "elevation_m": 0, "offset": [0, 0],
             "grid_m": 0.5, "points": [[x, y, daylight_factor_percent], ...],
             "rooms": [{"room_id": "room_3", "name": "Kitchen", "floor_area_m2": 12.1,
                        "window_area_m2": 2.4, "openable_area_m2": 1.2, "window_to_floor": 0.2,
                        "sectors": ["S"],
                        "daylight": {"avg_df": 1.6, "min_df": 0.4, "avg_lux": 160,
                                     "target_df": 2, "status": "slightly low", ...},
                        "ventilation": {"mode": "cross|through|single-sided|stack|none",
                                        "ach": 6.2, "airflow_m3h": 180, "status": "good", ...}}],
             "windows": [...]}],
 "stack": {...} | null, "flows": [{"level": 0, "kind": "cross|through|stack", ...}],
 "findings": [{"severity": "warning|info", "category": "...", "level": 0,
               "room_id": "...", "message": "..."}],
 "notes": ["..."], "basis": ["..."]}
```

Points are in the floor's building coordinates; subtract `offset` for the blueprint's own
plan. `GET /api/environment/status` tells whether Radiance is installed. The last report
is kept per blueprint, and the voice assistant answers light and air questions from it.

## Furniture (`/api/design`)

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/design/catalogue?text=&group=&limit=` | rated pieces, best first: `{source, rated, groups, products: [{id, name, group, rating, ratings, photo, ...}]}` |
| `POST` | `/api/design/catalogue/{item_id}/add` | downloads its 3D model once and puts it in the library; **502** without internet |
| `GET` `POST` | `/api/design/products` | list; add from a photo or `.glb` (multipart `file`, optional `name`, `kind`, `shape`, `width_m`, `depth_m`, `height_m`) |
| `POST` | `/api/design/products/from-link` | `{url}`: what a product page publishes for sharing |
| `PATCH` `DELETE` | `/api/design/products/{id}` | change or delete one of your own |
| `GET` | `/api/design/products/{id}/file` | the photo or model |
| `GET` `PUT` | `/api/design/blueprint/{id}` | what is placed in a plan: `{design: {items, surfaces}, ...}` with warnings |
| `POST` | `/api/design/blueprint/{id}/add` | `{product` or `catalogue, room?, target?}`: place a piece in a room, or a material on `floor`, `wall` or `roof` |
| `POST` | `/api/design/blueprint/{id}/place` | a free spot for a piece, without placing it |

## Cost (`/api/cost`)

Kerala only. `{id}` is a blueprint; when it belongs to a building, every floor counts.

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/cost/{id}` | the estimate |
| `PUT` | `/api/cost/{id}` | settings, all optional: `{finish: basic\|standard\|premium, district: "EKM", wall: block\|laterite\|brick\|aac, rate, labour_rate, labour_total, transport, prices: {cement: 400}}` |
| `POST` | `/api/cost/{id}/here` | `{lat, lon}` → the district of the nearest town; the position is not stored |
| `GET` | `/api/cost/rates` | every figure with its source and date |
| `POST` | `/api/cost/rates/update` | reads the sources again |

Rates are rupees per square foot, except `prices` (per unit) and `labour_total` and `transport` (for the job). The estimate
carries `total`, `low`, `high`, `per_sqft`, `area_sqft`, `floors`, `place`, `labour {cost, trades}`,
`materials {cost, items}`, `other`, `transport`, `warnings`, and `vary`: *Charges for labour and transportation may vary.*

## Static assets (`/static`)

Mounted from `app/static/`. Notable paths:

- `/static/ui/index.html` — the app (built from `frontend/`).
- `/static/calibrate.html?id=<blueprint>` — two clicks to set the scale.
- `/static/viewer.html` — the Three.js / WebXR viewer (orbit on desktop, tap-to-teleport in VR). Accepts query params:
  - `?src=<glb-url>` — load a specific GLB (e.g. the `url` from `POST /api/mesh/to-glb`).
  - `?name=<label>` — display label for the loaded model.
  - No params → loads the sample via `/api/mesh/sample/glb`.
- `/static/glb/<id>.glb` — generated meshes written by `POST /api/mesh/to-glb`. Regenerated on demand; gitignored.
- `/static/swagger-ui/…` — vendored Swagger UI assets for `/docs`.
