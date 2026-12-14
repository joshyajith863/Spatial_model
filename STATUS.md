# Spatial Copilot — Status

_Last updated: 2026-11-05. Source of truth for "what works right now" — keep it in sync with
`README.md` (user-facing status table) and `WORKPLAN.md` (the full plan)._

**Verify any claim here yourself:**

```bash
pytest            # 32 tests
uvicorn app.main:app --port 8000   # then open http://localhost:8000/docs
```

```bash
python scripts/eval_raster.py --limit 100    # wall-extraction IoU table
python main.py                               # interactive loader (train / load / serve)
```

---

## ✅ Completed

### Foundation
- [x] **App boots** — `uvicorn app.main:app` starts; verified `/health`, `/docs`, `/openapi.json`,
      `/static/viewer.html` all return 200.
- [x] **Test suite runs** — `tests/` + `pytest.ini`, **27 passing**: engine, mesh, translator,
      floorplan→SKG bridge, API round-trip (incl. error paths).
- [x] **Circular import fixed** — `StructuredQuery` moved to `app/models.py`, so `app/voice/`
      no longer imports the HTTP layer (was flagged in `WORKPLAN.md` Phase 0).
- [x] **`requirements.txt` regrouped** (web / 3D / perception / YOLO / tests) + `.gitignore`
      extended (`.pytest_cache`, `.ruff_cache`, `.mypy_cache`, `.env`).
- [x] **Docs consolidated** — `README.md`, `API.md`, `WORKPLAN.md` updated to match code
      (the query endpoint is no longer documented as a 501 stub).
- [x] **Nested duplicate project merged in** — the structure from `Spatial_model/Spatial_model`
      (tests, SKG store, rule-based translator, floorplan bridge) folded into this repo.

### Reasoning core (deterministic)
- [x] **SKG engine** (`app/skg/engine.py`) — `add_room`, `add_door`, `mark_exit`,
      `resolve_room` (fuzzy-ish id/label match), `compute_area`, `find_path`, `check_egress`
      (explicit exits, leaf-node fallback flagged `provisional_exits`).
- [x] **Graph store** (`app/skg/store.py`) — in-memory `blueprint_id -> SKG`.
- [x] **Floorplan → SKG bridge** (`app/skg/from_floorplan.py`) — rooms become nodes; detected
      doors become edges, with proximity as the fallback for rooms no door reaches.
- [x] **Query layer end-to-end** (`POST /api/query/`) — text → translator → deterministic SKG
      dispatch. No longer a 501 stub; 404 (no graph) / 422 (unparseable, unknown room,
      no path) behave correctly.
- [x] **Translators** — regex rule-based (`app/voice/rule_based_translator.py`, default, offline)
      and Ollama LLM (`app/voice/translator.py`, opt-in `USE_LLM=1`, always falls back to rules).

### Ingestion → 3D
- [x] **DXF parser** (`app/parsers/dxf_parser.py`) → `NormalizedFloorplan` (the single IR).
- [x] **Mesh builder** (`app/mesh/builder.py`) — extrudes walls + room floors → GLB, one
      centralised y-flip, footprint centred, floor pinned to y=0 for VR teleport. Degenerate
      walls tolerated; empty plan raises.
- [x] **Mesh endpoints** — `POST /api/mesh/to-glb`, `GET /api/mesh/sample/glb`.
- [x] **Blueprint ingestion** — `POST /api/blueprints/upload` (DXF-only, 415 otherwise,
      rejects path-traversal filenames), `GET .../floorplan`, `POST .../confirm`.
- [x] **Confirm builds the graph** — `/confirm` now runs `build_skg()` and registers it in the
      store, so a confirmed blueprint is immediately queryable (409 if nothing to confirm).
- [x] **WebXR viewer** (`app/static/viewer.html`) — orbit/zoom on desktop, Enter VR +
      tap-to-teleport in a headset; sample GLB needs no upload.
- [x] **Swagger UI served locally** (`/docs`) — no CDN dependency.

### Perception (built; CPU-only)
- [x] **Segmenter** (`app/cv/segmenter.py`) — CubiCasa5K ResNet34-UNet, no GPU required.
- [x] **OCR** (`app/cv/ocr.py` + `POST /api/blueprints/ocr`) — PaddleOCR, returns text,
      confidence, and pixel-space boxes for the verification overlay.
- [x] **YOLO dataset prep** — `scripts/convert_cubicasa_yolo.py` (CubiCasa5K → YOLO seg),
      verified on a `--split valid --limit 6` smoke run.
- [x] **Train / eval harnesses built** — `scripts/train_yolo.py` (`--dry-run` validated),
      `scripts/eval_yolo.py` (per-class IoU + winner table).

---

## 🚧 Remaining — required for the demo (WORKPLAN Phases 0–6)

### Phase 0 — Verify the foundation
- [ ] Run **one real DXF** through `POST /api/mesh/to-glb` and open it in `viewer.html`.
      (Code path is tested synthetically; a real file has not been pushed through in this session.)
- [x] Phase 1 work pushed to GitHub (`experiment` branch).
- [ ] Still to do: run one **real DXF** through the viewer (Phase 1 covers raster; DXF is only
      tested synthetically).

### Phase 1 — Raster walls with OpenCV
- [x] **Raster/PDF ingestion** — PNG/JPG/BMP/TIF/WEBP + single-page PDF (PyMuPDF @ ~200 DPI),
      wired into `POST /api/blueprints/upload` (optional `pixels_per_meter` query param).
- [x] **Preprocess** — grayscale → Gaussian blur → global OTSU (adaptive fallback when the
      split looks implausible, e.g. uneven scans), dark-border crop, speckle removal.
      Deskew exists but is **opt-in and off by default**: measured worse (IoU 0.467 → 0.381).
- [x] **Wall isolation** — distance transform, ridge half-thickness histogram,
      thick/thin split at `0.5 × p85` (tuned; a plain Otsu split was ~4× worse),
      thin-stroke removal and component filtering.
- [x] **Vectorisation** — morphological skeleton → 8-connected polyline walk →
      `approxPolyDP` simplify → `Wall` centreline segments in metres.
- [x] **Rooms from raster** — enclosed background regions (not touching the border),
      area-filtered (≥1 m²) so text counters/furniture loops don't become rooms.
- [x] **Evaluation table** — `scripts/eval_raster.py` scores the extractor against
      CubiCasa5K wall masks on the **full 748-image validation split**:

      | metric | value |
      |---|---|
      | wall IoU (mean / median) | **0.430 / 0.393** |
      | precision / recall | 0.588 / 0.611 |
      | runtime | ~122 ms per plan (CPU) |
      | best / worst image | 0.856 / 0.000 |

      Recall sits near the annotation ceiling: ground-truth wall polygons are drawn
      ~1.6× thicker than the printed lines, so only ~60% of GT wall area is ink at all.
      Failures are dominated by very thin-line scans and heavy hatching (see
      `runs/raster_eval/summary.json`).

### Phase 2 - Scale calibration
- [x] **Two-point calibration** — `POST /api/blueprints/{id}/calibrate` takes
      `{pixel_a, pixel_b, distance_m}` (or a direct `pixels_per_meter`) and rescales the parsed
      floorplan in place: geometry is linear in px/m, so no re-parse and no model run
      (`app/cv/scale.py`). Areas scale with the square of the length factor.
- [x] **Calibration UI** — `app/static/calibrate.html` (linked from the 3D viewer): shows the
      source image with the current walls overlaid, two clicks + a real distance, then rebuild
      the 3D model in one button.
- [x] API accepts `?pixels_per_meter=` at upload and the parser applies it **before** mesh + graph
      build; `pixels_per_meter` is recorded on the floorplan so later calibration is possible.
- [x] A confirmed graph is rebuilt automatically when the scale changes.
- [x] Safe default: estimate from median wall thickness (assumed 0.20 m), clamped, and always
      flagged in `floorplan.warnings` - so areas are never silently nonsense.
- [x] **Printed dimensions** — `app/cv/dimensions.py` parses `12'-6"`, `6"`,
      `12'-6 1/2"`, `3500`, `350 cm`, `3.5 m`, `3,5 m` into metres (ambiguous strings are
      rejected, never guessed). `/calibrate` accepts `distance_text`; `GET /{id}/dimensions`
      returns OCR'd dimension candidates so you can pick the text next to your two clicks.

### Phase 3 — Rooms and real adjacency  ← blocks queries on real files
- [x] **First-cut rooms for raster** — enclosed background regions, area-filtered, `inferred=True`.
- [x] **DXF rooms from the wall network** — `parse_dxf` polygonizes wall layers with each wall end
      extended by 0.45 m, so a normal 0.9 m door opening closes and room faces stop at the door
      line; wall cavities and slivers are filtered by width (`_rooms_from_walls`).
- [x] **Raster ingestion wired into the API** — `?engine=auto|yolo|opencv`; `auto` uses the
      fine-tuned checkpoint when present and silently degrades to OpenCV if the model fails
      on an unusual drawing (`?conf=` tunes the threshold).
- [x] **OpenCV rooms split at openings** — rooms are regions enclosed by the wall mask, the
      vectorised wall rectangles and a closer across every detected door/window, so doorways
      no longer merge rooms and furniture/text no longer split them (falls back to the raw
      drawing when the walls do not close).
- [x] **PaddleOCR room labels** — `app/cv/labeling.py` + `POST /api/blueprints/{id}/labels`
      (and `?labels=on` on upload; off by default because OCR is ~40–110 s/image on CPU).
      Assignment: point-in-polygon with a 0.35 m rescue for text sitting on the wall line, one
      detection per room, most-confident/shorter text wins; dimension strings and paper sizes
      are rejected, duplicates suffixed (`Bedroom`, `Bedroom 2`), and common Finnish
      abbreviations expanded (`OH` → Living Room, `MH` → Bedroom, …). Calibrate page has a
      **Read room labels** button; a confirmed graph is rebuilt so `area of the kitchen` works.
      Verified on a real plan: 10/18 rooms named from 58 detections, query by name resolved.
      OCR submodels for photographed paper (doc orientation, unwarping, textline orientation)
      are disabled: plans are flat drawings, and the models cost ~3× the runtime.
- [x] **Door-verified adjacency** — detected `Opening`s connect the rooms they touch
      (`app/skg/from_floorplan.py`); rooms no door reaches still fall back to proximity.

### Phase 4 — Openings, floors, ceilings in 3D
- [x] `Opening` schema type (kind, gap segment, width, owning wall, confidence)
      in `app/models.py`; `NormalizedFloorplan.openings`.
- [x] **Doors/windows detected** — `app/cv/yolo_floorplan.py` takes the model's door/window
      masks and snaps each to the wall gap it covers (facing wall ends,
      `app/parsers/openings.py`), so a drawn swing arc doesn't drag the segment into the
      room; gaps the model missed are classified from the image. Openings carry `wall_index`
      (parallel wall only) and `width_m`; `/confirm` builds graph edges from doors.
- [x] **DXF doors vs windows** — block/layer names and bare swing arcs, placed in the wall gap
      they occupy; double-line walls paired into centre lines with thickness; walls inside
      blocks read; rooms split at every opening.
- [x] **OpenCV doors vs windows** — straight wall runs with measured thickness
      (`raster.vectorize_walls`); each gap between facing wall ends is a window when thin
      lines span it (read from greyscale, so blurred JPEG hairlines survive), else a door.
- [x] **Ground-truth scoring** — `tests/test_plan_quality.py` checks every door, window,
      room and sill/lintel on one plan drawn as PNG and three DXF styles, plus the YOLO path
      with a stand-in model.
- [x] **Openings cut into the walls** — no CSG dependency: `app/mesh/builder.py` slices the
      wall height at each door/window edge, subtracts the openings active in that band from
      the 2D plan (Shapely), and extrudes the band. The wall is first filled back across
      each opening (parsers leave a gap there), so doors keep a lintel and windows a sill
      and a head; per-wall `thickness_m` is used when the parser measured it. `include_openings`, `door_height_m`,
      `window_sill_m`, `window_head_m` are mesh request fields.
- [x] Optional ceiling (`include_ceiling`) and floor slabs from room polygons.

### Phase 5 — Human verification UI
- [ ] Canvas overlay of detected walls/rooms on the source image.
- [x] **Editing API** — `PATCH /api/blueprints/{id}` renames/deletes rooms, removes wrong
      door/window detections and marks exits (validated up front; confirmed graph rebuilt).
      The canvas editor that calls it is still open.
- [x] **Confirm** gates queries and now has an editing step before it (`PATCH`, then
      `/confirm` builds the graph from the corrected floorplan).
- [ ] Log corrections to disk.

### Phase 6 — Query layer upgrade
- [ ] Wire Ollama as the translator (code exists; **untested against a live Ollama**).
- [ ] Fuzzy room matching via `rapidfuzz`.
- [x] **HUD overlay payload** — `GET /api/blueprints/{id}/hud` returns the last query's room
      path + every room polygon/centroid (plan metres), so a canvas or scene can draw it; the
      front-end that renders it is still open.
- [x] Tag exits explicitly during verification (`PATCH … {"exits": [...]}`) instead of
      treating leaf rooms as exits; leaf rooms remain a provisional fallback.
- [ ] Optional: browser Web Speech API for speech-to-text.

---

## 🟨 Optional / later (Phases 7–10)

- [x] **Fine-tune YOLO11n-seg** on CubiCasa5K (Colab T4, `--epochs 50`, stopped at epoch 39;
      checkpoint `runs/segment/cubicasa/weights/best.pt`, gitignored). Validation at the best
      epoch: box mAP50 **0.837** / mask mAP50 **0.703** / mask mAP50-95 **0.401**;
      precision 0.849 / recall 0.790 (box).
- [x] **Evaluate YOLO vs. the raster pipeline** — `scripts/eval_yolo.py --no-unet`, full
      748-image validation split, per-class mask IoU:

      | class | YOLO11n-seg (39 ep) | Phase 1 raster |
      |---|---|---|
      | floor | **0.864** | room polygons, not comparable |
      | wall | **0.586** | 0.430 |
      | door | **0.737** | not extracted |
      | window | **0.724** | not extracted |
      | mean | **0.728** | — |

      YOLO wins wall extraction (+0.156 IoU) and is the only source for doors/windows,
      so it is the default for raster ingestion once a checkpoint is present.
- [x] **Attempted the last 11 epochs — it regressed; do not retry.** The 50-epoch zip
      (`spatial_runs-20261203T075010Z`) is the same experiment continued across Drive sessions:
      epochs 1–7 match the installed run, diverge at epoch 8, and the **mask branch collapses at
      epoch 31** (mask mAP50-95 0.396 → 0.309, mask mAP50 0.701 → 0.652) while the box branch
      holds at ~0.60. Best in that run: **0.3956 @ epoch 30**; its `best.pt` is that epoch,
      stripped, with `epoch=-1`. The installed 39-epoch checkpoint (**0.4033 @ ep 33**,
      0.4008 @ ep 39) stays. Cause: resuming from stripped / partially-uploaded Drive
      checkpoints — no optimizer or EMA state, so AdamW restarts its moments and the
      segmentation head destabilises. If ever retraining: one continuous session,
      `--save-period 5`, and only resume from an unstripped `last.pt` (27 MB, not 5.7 MB).
- [x] **`python main.py inspect`** — prints epoch / run dir / metrics straight from a `.pt`,
      so a checkpoint downloaded from Drive can be identified before trusting it.
- [x] **HTTPS for WebXR** — `python main.py serve --certfile cert.pem --keyfile key.pem`
      (uvicorn TLS); the banner prints `https://` URLs. The cert itself still comes from
      `mkcert` (see README) — a phone won't trust a self-signed one without its root CA.
- [x] **Vendor Three.js** — `app/static/vendor/three/` (three.module.js + GLTFLoader,
      OrbitControls, VRButton, BufferGeometryUtils); the import map is local, no CDN.
- [x] **SDG-11 egress report** — `GET /api/blueprints/{id}/egress` returns per-room route to
      the nearest exit (graph hops + straight-line centroid proxy), doors narrower than a
      caller threshold, and a `basis` list that labels every assumption as an assumption.
      No code numbers are invented.
- [x] **GLB alias** — `GET /api/blueprints/{id}/glb` returns the extruded floorplan directly
      as `model/gltf-binary`, rebuilt per call so edits show up immediately.
- [x] **Phase 10 — daylight / ventilation / solar screening (minimal)** — `POST /api/site/report`
      is deterministic and assumption-labelled: façade orientation from each window's wall
      normal + north offset, window-to-floor ratio per room, summer-noon altitude from latitude,
      and a cross-ventilation spread check. It is a screening proxy — no energy, shading, hourly
      sun paths, roof/wall properties, or longitude.
- [ ] **Sustainability Advisor** — deferred spec in `WORKPLAN.md` appendix; ship rule-based
      first, LLM phrasing later.

---

## ⚠️ Known gaps / risks

- [ ] **Rooms are empty on DXF files without a room layer** — the raster path infers rooms
      (enclosed regions), and DXF now polygonizes the wall network with door-width gaps bridged
      (`_rooms_from_walls`), but a plan whose walls do not form closed loops still yields none.
      The bundled test DXF is a wall-section detail (~0.8 m), so it legitimately has no rooms.
- [ ] **Double-line walls** — DXF room faces are bounded by the drawn wall lines, so rooms are
      slightly smaller than the axis-line area; wall cavities are filtered by width.
- [ ] **DXF scale is still trusted unless corrected** — `$INSUNITS` is used as-is; the upload
      now accepts `?units=mm|cm|m|in|ft` to override it, and a footprint outside 2–500 m raises a
      warning, but there is no automatic unit inference. Raster plans have real two-point
      calibration (`POST /api/blueprints/{id}/calibrate` + `/static/calibrate.html`).
- [ ] **Adjacency falls back to proximity** — with the YOLO engine, edges come from detected
      doors; DXF files and rooms where no door was detected still use the 0.3 m proximity rule.
- [ ] **Egress exits are provisional** — leaf rooms stand in unless exits are explicitly marked;
      results are labelled `provisional_exits: true`.
- [ ] **Perception model drift** — the YOLO checkpoint was trained on CubiCasa5K; plans unlike
      that dataset score worse than the OpenCV path (use `?engine=opencv`).
- [ ] **Openings come only from the YOLO engine** — DXF and OpenCV uploads have no `openings`, so
      their walls stay solid in 3D.
- [ ] **CPU-only throughput** — YOLO ~1.2 s/plan, OpenCV ~0.12 s/plan; fine one-at-a-time,
      not for batch.
- [ ] **No auth, open CORS, in-memory storage** — local-network demo only, never expose publicly.
- [x] **`fitz` (PyMuPDF) installed** — PDF pages rasterise at ~200 DPI in `app/cv/raster.py`;
      added to `requirements.txt`.
- [ ] **Raster wall clutter** — furniture strokes that pass the thickness test become spurious
      wall segments (typically 150–600 per plan). Phase 3/5 filtering + human corrections.

---

## 📌 Open work (uncommitted in git)

Nothing pending from this session. Phase 1 (raster ingest → walls → rooms → eval) is committed on
`experiment`; `main.py` (interactive loader) and its README section are in the same commit.

Untracked leftovers still sitting in the working tree (deliberately not committed):

- `Spatial_model/` — the old nested duplicate, safe to delete
- `normalized-floorplan.patch` — superseded scratch patch
