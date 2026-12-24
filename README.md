# Spatial Copilot

**A multimodal AI assistant that turns static 2D blueprints into interactive 3D environments and tactical overlays — no expensive hardware, no paid APIs.**

---

## The Problem

Traditional architectural inspection relies on manual spatial analysis and static CAD files. Recent visual LLMs can *inspect* floorplan images, but using a pure LLM for spatial reasoning introduces severe **spatial hallucinations** — wrong room measurements, broken pathfinding, incorrect building-code calculations.

## The Core Idea

Decouple **language understanding** from **spatial mathematics**. The LLM never guesses dimensions or routes. Instead:

1. Computer vision extracts the exact blueprint layout.
2. The layout is stored as a deterministic **Spatial Knowledge Graph (SKG)**.
3. The LLM is used *only* to translate human voice commands into structured graph queries.

```
[ 2D Blueprint PDF / Image ]
            │
            ▼
┌──────────────────────────────┐
│  Perception Pipeline         │ ──► walls, doors, windows, text annotations
│  (YOLOv10-seg + PaddleOCR)   │
└───────────┬──────────────────┘
            │
            ▼
┌──────────────────────────────┐
│  Spatial Knowledge Graph     │ ──► ground truth for paths, area math, code rules
│  (NetworkX + Shapely)        │
└───────────┬──────────────────┘
            │
      ┌─────┴─────────────────────────────┐
      ▼                                   ▼
┌─────────────────────┐      ┌─────────────────────────┐
│  2D Tactical HUD     │      │  WebXR 3D Environment   │
│  • Voice queries     │      │  • Auto-extruded GLB    │
│  • A* pathfinding    │      │  • Voice teleportation  │
└─────────────────────┘      └─────────────────────────┘
```

## Why This Works

The reasoning layer (SKG math) is deterministic and hallucination-free by construction — it's plain graph theory and geometry, not model inference. The perception layer (CV extraction) is probabilistic and *can* misread geometry, so extracted layouts are surfaced as an editable overlay for human confirmation before being locked into the graph. This is what makes the "zero hallucination" claim honest: it describes the reasoning step, not the perception step.

## Pipeline

| Stage | What runs | Cost profile |
|---|---|---|
| Ingestion | OpenCV deskew/normalize | Milliseconds, once per upload |
| Perception | YOLOv10-seg (detection + segmentation in one pass) + PaddleOCR (lite model) | Seconds, once per upload |
| Human verification | Editable overlay, confidence-flagged detections | One-time, per upload |
| Graph construction | NetworkX + Shapely | Milliseconds, cached after build |
| Voice → query | Small quantized text LLM, constrained to fixed query templates (no VLM per command) | Sub-second, every interaction |
| Pathfinding | A* over the graph | Microseconds |
| Rendering | Pre-extruded GLB (built once) + 2D HUD overlay | No per-query cost |

The expensive steps (perception, graph build) run once per blueprint. Everything on the interactive path — voice queries, pathfinding, rendering — is cheap, cached, or template-constrained.

## Key Components

- **Perception Engine** — YOLOv10-seg + PaddleOCR convert raster blueprints into vector geometry (walls, doors, windows, room labels, dimension strings).
- **Spatial Knowledge Graph (SKG)** — computes floor areas, door clearances, and egress paths mathematically. Built with `NetworkX` (topology) and `Shapely` (geometry).
- **Voice-Driven Query Translator** — a small local LLM maps natural-language commands (*"find the evacuation route from the kitchen"*) to structured graph queries (`find_path(from, to)`, `compute_area(room)`, `check_egress(room)`). It never touches the math directly.
- **Dual Display System**
  - *2D Tactical HUD* — animated flow paths, safety exits, room highlights over the source plan.
  - *WebXR 3D Pipeline* — auto-extruded `.glb` mesh, viewable via mobile WebXR, with voice-controlled teleportation to avoid vection-induced motion sickness.
- **SDG Advisory Engine** — automated checks against UN Sustainable Development Goals:
  - **SDG 11** (Resilient Cities) — egress routes, fire exits, accessibility.
  - **SDG 7 & 13** (Clean Energy & Climate) — window-to-wall ratio, daylight autonomy, HVAC duct pressure drops.
  - **SDG 3** (Good Health) — ventilation pathways, circulation bottlenecks.

## Scale Calibration

Raster plans carry no units, so real-world scale comes from a fallback chain:

1. `?pixels_per_meter=` at upload, if the caller already knows it.
2. **Two-point calibration** — `POST /api/blueprints/{id}/calibrate` with two image points and
   the real distance between them. The bundled page at `/static/calibrate.html` (linked from the
   3D viewer) shows the source image with the parsed walls drawn on top: click two ends of a
   known dimension, type the length, and every coordinate, area, opening width, mesh and graph
   rescales together (`app/cv/scale.py` — no re-parse, no model run).
3. Otherwise the parser estimates px/m from median wall thickness (assumed 0.20 m) and flags it
   in `warnings` — never silently wrong.

Printed dimensions are supported too: `POST .../calibrate` accepts the text itself
(`12'-6"`, `3500`, `3.5 m`) instead of a converted number, and
`GET /api/blueprints/{id}/dimensions` lists the dimension strings OCR found so you can pick
the one next to your two clicks.

## Cleaning up raster results

After either engine, `app/parsers/corners.py` tidies what reads as errors in 2D and 3D:
- **Corner overhangs:** log-house corners are drawn with the logs crossing, and scans overshoot.
  A free wall end that runs up to 0.7 m past a crossing wall is cut back to that wall's outer
  face, giving a clean filled corner. Tee junctions and door jambs are left alone.
- **Doors across walls:** a door read from its swing arc can come out perpendicular to its wall.
  It is turned to lie along the wall (or the window line) it crosses, at most 1.2 m wide, and a
  window under it gives up that stretch. A doorway that only reaches into a wall at its end (a
  door right at a corner) does not cross it and is left alone.
- **Doors at a corner (YOLO engine):** two doors on adjacent walls can both land on one wall,
  because a door symbol's leaf lies along the other wall. Doors that overlap or nearly touch on
  one wall line, or that do not sit on a wall line at all, are placed again jointly: each side of
  each door symbol is read against the wall mask for a gap with wall carrying on in line, and
  every door takes its best gap that no other door has. A door already sitting in one of its own
  gaps keeps it; the other one moves.
- **Windows on top of windows:** overlapping windows on one line are merged.

## Corrections and the LLM

Geometry stays deterministic: walls, rooms, areas, doors, stairs and every number come from the
parsers and Shapely. A local LLM (Ollama) is used only for the calls rules cannot make, and
people can correct anything in plain words. Both go through one set of edit ops
(`app/edits.py`), so every change is validated, recorded, and can be undone.

- **Correct it in words** (`POST /api/blueprints/{id}/corrections`, the *Correct it* box in the
  web app): "room 3 is the sauna", "rooms 1, 3 and 4 are one bathroom", "the stair in the WC is
  a bench", "the window between the kitchen and the hall is a door", "delete room 7", "the hall
  is the exit". The LLM maps the sentence onto the plan's real ids; without it, rules do.
  Typos and loose names are tolerated ("bedrom", "the toilet", "3"). The reply says what was
  understood, and *Undo* reverts it.
- **AI review** (`POST /api/blueprints/{id}/review`): the LLM reads a measured description of
  the plan (areas, sizes, doors, windows, which rooms connect, fixtures, stairs, earlier
  corrections) and assumes room types, with a confidence and a reason. It also flags doubtful
  detections (a "stair" in a sauna, a "window" between two rooms). Names are applied on their
  own only to rooms nobody named, above 60% confidence, and are drawn with a "?" until a person
  confirms. Doubts about structure are never applied on their own: each one has an *Accept*
  button. Without an LLM, simple rules make low-confidence suggestions instead.
- **A person always wins.** Each room records where its name came from (`label_source`:
  human, drawing, OCR, fixtures, LLM, rules). OCR, fixtures and the review never overwrite a
  name a person gave. A name that looks unlikely (a 1 m² "Bedroom") is kept, with a note.

Start Ollama with a model pulled (a small one is enough on a laptop CPU, e.g.
`ollama pull qwen3:4b`), then start the app. A running Ollama is found on its own; the
start-up banner prints an `llm :` line saying which model it will use:

```bash
python main.py serve --llm qwen3:4b
```

`--llm` picks the model (leave it out to use whichever one is pulled), `--llm off` uses rules
only, and `--ollama-url http://other-pc:11434` points at another machine. With plain uvicorn,
use the environment variables `USE_LLM` (1/0; unset = use Ollama if it is running),
`OLLAMA_MODEL` and `OLLAMA_URL`.

Tuned for a CPU without much RAM:
- Rules go first. Clear sentences ("room 3 is the sauna") and ordinary questions are answered
  instantly; only what the rules cannot read goes to the model.
- "Thinking" is off (`OLLAMA_THINK=0`). Qwen3 would otherwise reason for minutes before answering.
- The model stays loaded for 30 minutes (`OLLAMA_KEEP_ALIVE`). The context is 4096 tokens
  (`OLLAMA_NUM_CTX`); a plan description is about 1k.
- The timeout is 300 s (`OLLAMA_TIMEOUT`). An AI review takes about a minute on a CPU, so
  uploads do not run it unless `LLM_REVIEW_ON_UPLOAD=1`. Use the *AI review* button instead.

`OLLAMA_URL` / `OLLAMA_HOST` point at another machine. `GET /api/llm/status` shows whether the
server is reachable, which models are pulled, and whether the chosen one is among them. Any LLM
failure falls back to rules; the app never stops working without one.

## Voice assistant

Talk to the plan in the app (section 4) or inside the 3D / VR viewer. Hold the 🎤 button (or
**Space** on a keyboard, the **grip** button on a VR controller) while you talk; the answer is
spoken back and the view moves.

| Say | What happens |
|---|---|
| *take me to the kitchen* | teleports you into the kitchen (VR), or flies the camera over it |
| *how do I get to the bedroom* | the route from where you stand is drawn through the doors, with its length |
| *where is the nearest exit* | route to an exit (mark exits by saying *the hall is an exit*) |
| *where am I* / *how big is this room* | the room you are standing in |
| *where is the sauna* / *tell me about the hall* | position, size, doors, windows, neighbours |
| *what rooms are there* / *how many bedrooms* / *describe the house* | a short summary |
| *hide the roof* / *top view* / *reset view* | view controls |
| *this room is the sauna* / *rooms 1 and 2 are one bathroom* | a correction (say *undo* to revert) |

How it fits together:
- **Understanding:** rules read the usual phrasings instantly; the local LLM (Ollama, when on)
  only picks one of these intents and copies the room names for anything else. Every number,
  route and area comes from the plan and the room graph, never from the model.
- **Where you are:** the GLB carries an empty node at each room (`anchor_<room id>`) and at the
  plan origin (`plan_origin`), so the viewer sends its position in plan metres and the server
  finds the room you are in; "here" and "this room" mean that room.
- **Speech in:** with `pip install faster-whisper` the server transcribes on your CPU (Whisper
  `base.en`, set `WHISPER_MODEL` for another), offline, biased toward the plan's room names. This
  is what works in a VR headset browser. Without it the pages use the browser's own speech
  recognition (Chrome/Edge; it sends audio to the browser maker, and headsets do not have it).
- **Speech out:** the browser's `speechSynthesis`; untick *speak replies* to keep it quiet.
- **In VR:** the reply also shows on a small panel in front of you. Microphones need HTTPS on
  anything but `localhost`, the same as WebXR (see *Running on your local network*). Allow the
  microphone once before entering VR: the permission prompt can hide behind the headset view.

## Built-in wardrobes (raster plans)

Plans draw a wardrobe as a strip about 0.6 m deep against a wall, split into a row of empty cabinet cells (often with a dashed hanging rail). `app/cv/cabinets.py` finds such strips. Each one:

* is two or more clean rectangular cells, or one cell at least 1.2 m long with a rail;
* is 0.35–0.9 m deep;
* stands along a wall, inside the building.

Some things are deliberately not taken:

* kitchen counters, whose cells are broken up by sinks and stoves;
* beds, which are a single deep box;
* sauna benches and stair treads, which are too shallow.

They appear as `cabinets` in the plan JSON, as pale blocks in the 2D plan, and as 2.1 m blocks in 3D (node `cabinets`, assumed height). Turn them off with `MeshOptions(include_cabinets=False)`. Remove a wrong one with the edit `{"op": "delete_cabinet", "cabinet": N}`.

## Completing walls from the drawing (raster plans)

The model often finds only part of a wall. Three passes complete it from the image itself:

* **Follow the drawn wall.** Each wall end is extended while the image keeps drawing solid wall there. Hatching over a wall, such as a fireplace, is crossed when the wall resumes in line. Blank paper (a doorway) and window glyphs stop it, and nothing grows past the rooms' bounding box, so terrace rails and site lines stay out.
* **Fill short gaps beside openings.** A gap of up to 0.6 m between a door or window and the next thing in line is filled with wall. That keeps a porch front made of door, window and door in one wall instead of leaving it as a hole.
* **Read what is still open.** Each longer open stretch of a wall line (0.6 to 6 m) is read pixel by pixel:
  * solid ink becomes wall;
  * in an outer wall, a mid-grey fill across the whole thickness becomes a window;
  * blank paper stays open, as a doorway.

Doors or windows the model put on solid wall are dropped. An unlabelled gap wider than 1.3 m is treated as an open passage rather than a door.

## Window and door ends

An opening is cut only inside its wall:

* **Corners.** Where a window or door runs into a crossing wall, the cut stops 8 cm short, so the corner stays solid.
* **Free ends.** Where an opening runs past the end of its wall with nothing beyond it, a 15 cm pier closes that end. Without it, a sill and lintel would hang open.
* **Slits.** A gap of up to 12 cm between an opening and the wall next to it is filled in, so it does not show as a full-height crack.

## Roof (assumed)

Plans do not show the roof, so the 3D/VR model carries two assumed ones and the *Roof*
button cycles **pitched → flat → off** (it remembers your choice; `?roof=flat` in the viewer
URL, or say *make the roof flat*):

- **Pitched**: a 30° hipped tiled roof that follows the outline wing by wing (valleys
  where wings meet, open over courtyards), with a flat top on very wide wings.
- **Flat**: a concrete slab on the wall tops with a 0.9 m parapet.

## Look: textured walls and outdoors (optional)

Two viewer buttons make VR feel less like a grey model; both are drawn in the browser
(no downloads, works offline and on a headset) and remembered between visits:

- **Walls: textured**: plastered walls and ceilings, wooden floors and stairs, clay tiles on
  the pitched roof, concrete on the flat one. (`?look=textured`, or say *textured walls*.)
- **Outdoors**: sky, grass, hills, trees, coconut palms and shrubs around the house, kept
  clear of the walls. Automatic = on in VR, off on the desktop. (`?outdoors=on|off`, or
  say *show the trees*.)

Cost: about 18 draw calls and 27k triangles for the Duplex with everything on (7 draw
calls plain), four small textures, no real-time shadows: well within what a standalone
headset like a Quest renders at full frame rate.

## Quality: high on a PC with a graphics card

The viewer has a **Quality** button. *High* adds what a dedicated GPU (NVIDIA, AMD,
Apple M-series, Intel Arc) handles easily:

- soft sun shadows (a 4k shadow map fitted to the building),
- light and reflections from a sky dome (blue above, warm bounce from the ground),
- filmic tone mapping, so bright walls and dark corners both keep detail,
- ambient occlusion: soft darkening where walls meet floors and each other (desktop only;
  post-processing does not run inside a WebXR session, the rest does),
- glass that reflects the sky, waxed floors, steel door handles.

Automatic: high when the browser reports a dedicated GPU; standard on phones, standalone
headsets, integrated/unknown GPUs and software rendering. The button (or
`?quality=high|standard`) overrides it and is remembered. A Quest on **Link / Air Link**
runs the PC's browser, so it gets high quality in VR too.

## Doors and windows in 3D

Every door cut gets a **frame** (lining and casings on both faces), a **panelled oak leaf**
and **lever handles** on both sides; doorways wider than 1.3 m get a pair of leaves, and
openings over 2.4 m (garages, open passages) a frame only. Every window gets a **pane of
glass**.

- **Click a door** (or point the VR controller at it and pull the trigger, within 4 m) and
  it swings open, away from you; again to close it. Say *open the doors* / *close the doors*
  for all of them.
- In the GLB each leaf is its own node (`door_N`, `L{i}_door_N` per floor) with its pivot on
  the hinge, so other tools can animate it too. `MeshOptions(include_doors=False,
  include_glass=False)` leaves them out.

## Suggested improvements

**Improve the plan** in the app (or say *how can I improve this plan*) lists small changes that
leave every wall where it is. *Show on plan* marks the rooms and the new opening; *Apply* makes
the change in 2D and 3D, and *Undo* takes it back.

- **Swap two rooms.** Every pair of named rooms of similar size (up to 1.6 times) is tried and
  the plan scored before and after: windows in living spaces, room sizes, the walk from bedrooms
  to a bathroom, the kitchen beside the living room, bedrooms next to a garage, and so on. Moving
  a kitchen or bathroom counts against the swap, because pipes move too. Only clear gains are
  offered, with any trade-off written out. Halls, garages, saunas and boiler rooms stay put.
- **Add a window** to a living space that has none, or in a side wall so air can cross the room.
- **Add a door** to a room without one, or to a bedroom reached only through another private room.
- **Move a door** when a WC opens onto the kitchen or living room and a hall is next to it.

Name the rooms first (*Correct it*, OCR or the AI review): most rules need to know what a room is.
These are rules of thumb, not a building-code or structural check.

API: `GET /api/blueprints/{id}/suggestions`, `POST .../suggestions/apply` with `{"id": "..."}`.
The rules live in `app/analysis/improve.py`.

## Furnish the house

In the 3D view, **Furnish** opens a panel for trying real products in the house, on the screen and in VR.

- **Add a product** by uploading a photo (JPG, PNG, WebP) or a 3D file (`.glb`), or by pasting a link. A link
  uses only what the page publishes for sharing: photo, name, price and sometimes the size. Many big shops
  refuse programs; save the photo and upload it instead.
- **Check the size.** When neither you nor the page gives it, a typical size is filled in and the panel says so.
- **Tiles, flooring, wallpaper, roofing:** one photo repeats at its real size on the floor or inside walls of a
  room (or the whole floor), or on the roof. The assumed roof is off on the screen until you turn it on.
- **Furniture** with a GLB is shown as it is. With only a photo it is a simple shape of the right size and
  colour. A few starter pieces are built in.
- **Place in the room** finds a free spot; drag to move, `R` turns 15°, `Delete` removes. Sofas, beds, cabinets
  and pictures snap to walls (hold `Alt` to stop that). An amber outline means the piece goes through a wall,
  overlaps another piece or stands in a doorway.

Products are kept in `data/products`. The design lives with the uploaded plan, in memory, so it is gone when the
server restarts: use **Save file** and **Load file**. In VR you can look and walk, but not move furniture yet.

Links are fetched by the server, so `app/design/links.py` opens public web addresses only (checked again at every
redirect), never the local network. It connects directly and does not use a company proxy.

API: `/api/design/products` (list, add, `/from-link`, edit, delete) and `/api/design/blueprint/{id}` (`GET`, `PUT`,
`POST /place`).

## Floors and buildings

A house with several floors is a **building**: one plan per floor, stacked.

- **IFC** (`.ifc`, from Revit, ArchiCAD and similar): every storey comes in at once, with real
  heights, window sills and heads, fixed or opening windows, stairs, and the site latitude.
  Needs `pip install ifcopenshell`.
- **One plan per floor** (DXF or image): open the ground floor, then *Floors → Add floor*
  with the plan of the floor above. It is placed stairs over stairs; failing that, the
  outlines are lined up. Heights and a fine x/y shift can be changed per floor.
- **Several floors on one sheet**: the upload says so; *Split into floors* cuts the sheet
  into one plan per floor and stacks them.

A two-storey example is in `data/samples/Duplex_Apartment.ifc` (the *Duplex Apartment*
BIM sample model, a widely used open IFC test file: two mirrored flats over two floors).

The 3D view shows the whole building; the floor buttons cut it away above a floor so you
can look in. In VR you teleport up the stairs. Voice commands work on the floor you are on.

## Light & air

*Light & air* works out, for every room on every floor:

- **Daylight**: the daylight factor on a 0.5 m grid at desk height under an overcast sky,
  drawn as a heat map on the 2D plan and on the floors in 3D/VR, with the average in lux
  and a verdict against BS 8206-2 / EN 17037 style targets (kitchen 2%, living 1.5%,
  bedroom 1%). Two engines:
  - *Formulas* (always there, instant): sky component from each window plus the BRE
    split-flux inter-reflected component. Good for comparing rooms; misses light borrowed
    from other rooms.
  - *Radiance ray tracing* (`pip install pyradiance`, about 15 s a floor): the real
    lighting simulation engine behind Ladybug/Honeybee, on a model built from the plan.
- **Ventilation**: air changes per hour with windows open (CIBSE AM10 / BS 5925): cross
  ventilation between windows on different sides, through-flow via a door, single-sided,
  and stack ventilation up the stairwell between floors; window area against the National
  Building Code of India share for the climate (1/6 warm-humid ... 1/12 cold). Fixed glazing
  counts for light but not for air; rooms without an opening window are told to fit a fan.

Set *North* (degrees clockwise from the top of the drawing) for the window directions to
be right. The results are estimates for comparing options, not a compliance certificate.
Ask the voice assistant: *how bright is the kitchen*, *is bedroom 1 well ventilated*,
*which rooms are dark*.

## Academic Foundations

- **Perception** — *CubiCasa5K* (Kalervo et al., 2021)
- **Graph topology** — *HouseGAN* (Nauata et al., 2020)
- **3D lifting** — *Plan2Scene* (Cruz et al., 2021)
- **Generative benchmarks** — *HouseDiffusion* (Shabani et al., CVPR 2023), *LayoutGPT* (Feng et al., 2023)

## Status

The reasoning core (SKG geometry), the 3D/WebXR pipeline, and the query layer are built and
verified; raster perception now runs a fine-tuned YOLO11-seg model (walls, rooms, doors,
windows) with an OpenCV fallback. Contributions and issue reports welcome.

> **Full checklist:** [`STATUS.md`](STATUS.md) — what's done vs. what's left, phase by phase
> (backed by the plan in [`WORKPLAN.md`](WORKPLAN.md)).

### What works today
- **SKG geometry engine** (`app/skg/engine.py`) — `add_room`, `compute_area`, `find_path`,
  `check_egress` over NetworkX + Shapely. The deterministic math core.
- **Query layer** (`POST /api/query/`) — text → `app/voice/` translator (regex rules; Ollama
  opt-in via `USE_LLM=1`) → deterministic dispatch in `app/skg/engine.py`. Graphs are built
  from the parsed floorplan on `POST /api/blueprints/{id}/confirm` and held in
  `app/skg/store.py`. Covered by `tests/`.
- **DXF ingestion** (`app/parsers/dxf_parser.py`) — parses walls/rooms/bounds/units into a
  `NormalizedFloorplan`. Verified on a real blueprint (257 walls extracted).
  **Doors vs windows** come from block and layer names (`DOOR`, `A-DOOR`, `TUER`… /
  `WINDOW`, `WIN`, `A-GLAZ`, `FENSTER`…) and from bare door-swing arcs; each is placed in the
  wall gap it sits in (exact width), gaps with no entity become doors at confidence 0.5.
  Double-line walls are paired into one centre line with the measured thickness, walls inside
  blocks are read, and rooms are split at every door and window.
- **3D / WebXR pipeline** — `app/mesh/builder.py` extrudes a floorplan to a GLB;
  `POST /api/mesh/to-glb` + `GET /api/mesh/sample/glb` serve it; `app/static/viewer.html`
  renders it with orbit (desktop) and tap-to-teleport (VR). Verified end-to-end with both the
  sample and a real DXF.
- **Perception (CPU-only)** — two engines behind one endpoint:
  - `app/cv/yolo_floorplan.py` — fine-tuned **YOLO11n-seg** (trained in this repo, 39 epochs on
    CubiCasa5K): walls as centrelines, rooms from floor-minus-walls/doors, and **doors/windows
    as `Opening` segments matched to their wall**. Mask IoU on the 748-image validation split:
    floor 0.864, wall 0.586, door 0.737, window 0.724 (mean 0.728).
  - `app/cv/raster.py` — pure OpenCV, no checkpoint needed; used when no model is present
    or with `?engine=opencv`. Walls are straight runs with their measured thickness;
    **doors/windows are the gaps between facing wall ends** (thin glazing lines across the gap
    = window, empty gap = door); rooms are regions enclosed by walls *and* openings, so
    doorways no longer merge rooms and furniture no longer splits them.
  - Both engines share the wall extraction, so the YOLO engine's walls are straight and
    measured too; wall gaps the model did not label are added from the image (confidence 0.5).
  - Scored by `tests/test_plan_quality.py` against a plan with known walls, 4 doors,
    4 windows and 4 rooms, drawn as PNG (25–200 px/m, blurred JPEG) and as three DXF styles.
- **`/docs`** — Swagger UI served from local assets, so it renders on networks that block CDNs.
- **Scale calibration** — `/static/calibrate.html` overlays the parsed walls on the source image,
  takes two clicks + a real distance, and rescales the floorplan, mesh and graph in place
  (areas by the square of the factor).
- **Verification edits** — `PATCH /api/blueprints/{id}` renames/deletes rooms, removes wrong
  door/window detections, and marks exits; a confirmed graph is rebuilt so queries reflect the
  corrections immediately. All ids are validated before anything is applied.
- **Query HUD payload** — `GET /api/blueprints/{id}/hud` returns the last query's room path plus
  every room polygon/centroid (plan metres); `GET /api/blueprints/{id}/egress` gives each room's
  route to the nearest exit, doors below a caller-set width, and a `basis` list that marks every
  assumption as one (graph hops and centroid distances are proxies, not walking distances).
- **GLB alias** — `GET /api/blueprints/{id}/glb` returns the extruded plan directly as
  `model/gltf-binary`, rebuilt per call so verification edits are reflected.
- **Site screening** — `POST /api/site/report` (latitude + north offset) reports window
  orientation per façade, window-to-floor ratio per room, summer-noon sun height, and a
  cross-ventilation check. Every threshold is labelled a rule of thumb in `basis`; it is a
  proxy, not an energy/daylight simulation.
- **Room labels (OCR)** — `POST /api/blueprints/{id}/labels` (or `?labels=on` at upload) runs
  PaddleOCR on the source raster and names rooms. Text inside a polygon names it; text on the
  wall line is rescued within 0.35 m; dimension strings/paper sizes are rejected; duplicate
  names are numbered; common Finnish CubiCasa abbreviations expand (`OH` → Living Room,
  `MH` → Bedroom, `SK` → Utility Room). A confirmed graph is rebuilt, so `area of the kitchen`
  works. ~40–110 s/image on CPU, so it is on demand — the calibration page has a
  **Read room labels** button.

### Known gaps / risks
- **DXF rooms need closed wall loops.** The parser now polygonizes wall layers with each wall end
  extended by 0.45 m, so a normal door opening closes and rooms stop at the door line — but a plan
  whose walls don't form loops (or a detail/section drawing) still yields no rooms.
- **DXF units are trusted unless corrected.** `$INSUNITS` is used as-is; the upload accepts
  `?units=mm|cm|m|in|ft` to override a missing/wrong header, and a footprint outside 2–500 m
  raises a warning, but there is no automatic unit inference. Raster plans have real two-point
  calibration (`/static/calibrate.html`), and without it fall back to a wall-thickness estimate
  flagged in `warnings`.
- **Query translation is regex-only by default.** `POST /api/query/` works end-to-end; with
  `USE_LLM=1` it goes through the shared Ollama client (see *Corrections and the LLM*), which
  is tested against a stand-in server, not a real model on this machine.
- **Model domain.** The YOLO checkpoint was trained on CubiCasa5K; plans unlike that dataset
  (hand sketches, heavy hatching) score worse than the OpenCV path — use `?engine=opencv`.
  Other YOLO-seg checkpoints work too: classes are matched by name (`wall`; `*door` → door;
  `*window` → window; `floor`/`room`), so e.g. a FloorPlanCAD model's `single_door`,
  `double_door`, `bay_window` are read correctly and its furniture classes ignored. With
  `engine=auto`, a YOLO result with no rooms falls back to OpenCV (a warning says so).
- **Stairs (raster only).** Found as at least 4 equal, evenly spaced treads (0.55-1.8 m wide,
  0.15-0.45 m deep), not crossed by a tile grid; wider slats (terraces, canopies) and tiling
  are ignored. 3-tread flights are not reported (a box with a centre line looks the same),
  so on coarse scans short flights are missed. Stairs are drawn in the 2D view only; the 3D
  model and route queries do not use them yet.
- **Wet rooms from fixtures (raster).** Unlabelled rooms up to 9 m² holding a toilet- or
  basin-sized round outline (0.25-0.55 m) are named *WC* (<= 3 m²) or *Bathroom*; rooms up to
  12 m² with a bathtub-shaped outline are *Bathroom*. Round sauna stoves and similar shapes
  can be read as fixtures, and on coarse scans (a toilet under ~8 px) nothing is found. OCR
  labels, when run, win; the Finnish wet-room abbreviations (KH, KYLPYH, PESUH, KHH, PKH,
  VAATEH) are now expanded too.
- **Outside structure is removed.** On raster plans, walls are trimmed to the stretches that
  face a room, and doors/windows more than ~0.6 m from every room are dropped (terrace edges,
  canopy beams, site lines). Needs at least 2 rooms; with fewer, nothing is touched. A room
  the parser missed can lose an exterior wall this way.
- **Opening detection is rule-based outside YOLO.** DXF reads door/window names and arcs;
  the OpenCV engine classifies wall gaps by the lines drawn across them. A window drawn as a
  filled/hatched block inside an unbroken wall is not seen by OpenCV, sliding doors drawn as
  parallel lines read as windows, and a gap wider than 3 m is not treated as an opening.
  Openings are cut into the GLB with the wall filled back across them, so windows keep a sill
  and head and doors a lintel.
- **Medium-thickness strokes joined to walls count as walls (OpenCV).** This keeps interior
  walls that are a third as thick as exterior ones, but counters or built-ins drawn in heavy
  lines that touch a wall can be taken as walls. Re-run `scripts/eval_raster.py` on CubiCasa
  to compare against the earlier wall IoU (0.430).
- **Site screening is a proxy.** `POST /api/site/report` computes orientation, glazing ratios,
  summer-noon altitude and a ventilation spread; it is not an energy/daylight simulation, it
  uses latitude only, and every threshold is a stated rule of thumb.
- **OCR labels are only as good as the drawing and the room polygons.** Very small, rotated or
  stylised text can be missed (a plan with no printed text correctly yields zero labels), and a
  label is assigned to whichever detected room contains it — if rooms were merged or missed,
  names follow the geometry. Cost is ~40–110 s/image on CPU.
- **CPU-only throughput.** YOLO ~1.2 s/plan and OpenCV ~0.12 s/plan on this laptop — fine
  one-at-a-time, not for batch.

### Measured environment
Python 3.12.10, Windows, Intel Iris Xe (no CUDA); torch 2.14.1+cpu, torchvision 0.29.1+cpu,
segmentation-models-pytorch 0.5.0.

## Running on your local network

No deployment needed — this runs on one machine; other devices (phone for WebXR, laptop for
the HUD) connect over Wi-Fi.

### Web app (simplest way to use it)

```bash
python main.py serve --port 8000 --open
```

Open `http://localhost:8000/`. The page has three steps: **upload** a DXF, image or PDF (for
images, pick the engine and optionally the pixels per metre), **check** the counts of rooms,
doors and windows on a 2D plan (doors green, windows blue) or in the **3D model** tab, then
**ask** the assistant (by voice or typing) something like *how do I get from the living room
to the bath*; the route lights up on the plan and in 3D (see *Voice assistant*). The
**Details** tab lists every opening with its width and confidence, plus the parser's notes.

The app is React (`frontend/`), and its built files are committed in `app/static/ui/`, so
running it needs no Node. Only to change it:

```bash
cd frontend
npm install
npm run dev      # live reload on http://localhost:5173, API proxied to :8000
npm run build    # rewrites app/static/ui/
```

### One-command loader

`main.py` wraps the three common jobs (train / load / host) behind a menu or subcommands:

```bash
python main.py                                   # interactive menu
python main.py train --epochs 5 --batch 8        # live per-epoch progress bars
python main.py train --dry-run                   # validate config only
python main.py train --resume runs/segment/cubicasa/weights/last.pt
python main.py load segmenter --image plan.png   # load UNet, optional test inference
python main.py load yolo --weights runs/segment/cubicasa/weights/best.pt
python main.py serve --port 8000 --open          # API + WebXR viewer
python main.py download                          # fetch pretrained UNet weights
python main.py check                             # environment / dataset status
python main.py inspect                           # epoch/metrics of every checkpoint found
```

`python main.py inspect path/to/best.pt` reads the checkpoint itself (epoch, run dir,
validation metrics), which is how you tell a 39-epoch `best.pt` from a stale copy before
trusting it.

Raster uploads pick their engine automatically — the trained checkpoint when one is present,
OpenCV otherwise:

```bash
curl -F "file=@plan.png" \
  "http://localhost:8000/api/blueprints/upload?engine=yolo&pixels_per_meter=60"
```

`engine=auto|yolo|opencv`, `conf=0.25`; the response's `floorplan.openings` carries the
detected doors/windows (kind, width, owning wall).

If `python` points at the system interpreter, use the venv explicitly:
`.\venv\Scripts\python.exe main.py`.

### Train without a GPU (notebooks)

Two notebooks drive the same code, so nothing can drift from `main.py`:

| Notebook | Where | What it does |
|---|---|---|
| `main.ipynb` | local Jupyter / Colab | same menu as `main.py`: check, train, load, serve |
| `kaggle.ipynb` | Kaggle (GPU T4/P100) | clone repo → install deps → build CubiCasa5K dataset → train → evaluate → save weights |

`kaggle.ipynb` keeps the 1.5 GB dataset in `/kaggle/temp` (scratch, wiped per session) and only
the checkpoints in `/kaggle/working`, so it fits Kaggle's 20 GB output budget. Turn
*Settings → Internet* **on** before running it — the switch stays greyed out until your Kaggle
account has a verified phone number. `COLAB.md` has the Colab CLI equivalent.

### Manual setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

pytest                          # run the test suite (tests/)
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

`--host 0.0.0.0` is what makes it reachable from other devices on the LAN — `127.0.0.1`
would only work on the host machine. Find your LAN IP with `ipconfig` (Windows) or
`ifconfig` (macOS/Linux); look for `192.168.x.x`.

- Host machine: `http://localhost:8000`
- Other devices: `http://<your-local-ip>:8000`
- API docs: `http://<your-local-ip>:8000/docs`
- 3D viewer: `http://localhost:8000/static/viewer.html`

The viewer loads a GLB automatically — the built-in sample by default, or your own via
`viewer.html?src=<url>` (upload a DXF → `POST /api/mesh/to-glb` → pass the returned `url`, or
use the `GET /api/blueprints/{id}/glb` alias directly).
Desktop shows orbit + zoom; in a headset press **Enter VR**, point at the floor, and pull the
trigger to teleport.

### HTTPS is required for WebXR on phones (not optional)

`navigator.xr` is **undefined on insecure origins**, so a phone hitting
`http://192.168.x.x:8000` silently falls back to desktop-only. This is the most common
demo-day failure — fix it **before** demo day. `localhost` counts as secure, so desktop VR
works over `http://localhost:8000` with no cert. For a phone you need a real secure context:

```bash
# 1. Install mkcert (once) and create a locally-trusted cert for your machine:
choco install mkcert          # or: winget install mkcert   (Windows)
mkcert -install
mkcert 192.168.x.x localhost  # your actual LAN IP + localhost

# 2. Run the server over TLS (uvicorn flags are passed through):
python main.py serve --certfile cert.pem --keyfile key.pem
```

The phone must trust the cert — AirDrop `rootCA.pem` to an iOS device and enable it under
Settings → General → About → Certificate Trust Settings. If that's too fiddly, a tunnel
(`cloudflared tunnel --url http://localhost:8000` or `ngrok http 8000`) gives a public HTTPS
URL but needs internet; prefer `mkcert` on a local-only network.

### Demo notes
- All presenting devices must be on the **same Wi-Fi** — this won't work across networks or
  on mobile data. Some corporate/campus/guest networks block device-to-device traffic; a
  phone hotspot or home router is most reliable.
- The 3D viewer no longer depends on a CDN: Three.js and its addons are vendored under
  `app/static/vendor/three/` and loaded via the import map in `viewer.html`. Keep that folder
  in the repo (or re-download the same pinned version) when deploying.

### Repo gotcha: stale `__pycache__` after branch switches
We were once bitten by a "missing" parser that wasn't — after switching branches, git removed
the `.py` source but a leftover `__pycache__/*.pyc` made it look present, while the real code
lived unmerged on another branch. If code seems to exist but won't import, check the actual
branch has the `.py` file (`.pyc` files are gitignored; never rely on them).

## API

See [`API.md`](API.md) for the full REST reference — every endpoint with input/output
formats, plus the planned (not-yet-implemented) routes. Interactive Swagger UI is at `/docs`.

## License

TBD.
