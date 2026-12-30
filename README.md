# Spatial Copilot

Turn a floor plan into a house you can walk through, light, furnish and price. Everything runs on your own
computer and everything is done from one small chat box.

- **Reads** DXF, PNG/JPG, PDF and IFC plans: walls, rooms, doors, windows, stairs, bathrooms, wardrobes.
- **Shows** it as a 2D plan, a 3D model and in VR, with one or several floors.
- **Redesigns** the inside from a wish in plain words, with versions to compare.
- **Checks** daylight and ventilation, and suggests small improvements you accept or decline.
- **Furnishes** it with 251 rated pieces of real furniture, or your own products.
- **Estimates** the building cost, for Kerala.
- **Understands** plain words, typed or spoken. A local language model (Ollama) helps, but is not needed.

Every length, area, route and price comes from geometry and published figures, never from the language model.

## Start

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py serve --port 8000 --open
```

Open `http://localhost:8000/` and say **Open the example house**, or drop your own plan on the page.
No Node is needed: the built app is in `app/static/ui/`.

Updating an older copy:

```bash
git restore app/static/ui
```
```bash
git pull
```

Then restart the server and press Ctrl+F5 in the browser.

Optional extras, each only for what it names:

| Install | For |
|---|---|
| a YOLO checkpoint (below) | better reading of images; without one OpenCV is used |
| `pip install ifcopenshell` | IFC files |
| `pip install pyradiance` | ray-traced daylight; without it, daylight formulas |
| `pip install faster-whisper` | speech recognition on your computer, also inside a headset |
| [Ollama](https://ollama.com) and `ollama pull qwen3.5:4b` | sentences the rules cannot read, and the plan review |

## Use it

The plan fills the window. Around it, on see-through panels:

| Where | What |
|---|---|
| top left | the views (2D plan, 3D, Light, Cost, Details, VR) and the floors |
| under that | suggestions, one at a time: **Accept**, **Decline**, **Show on plan** |
| top right | full screen |
| bottom left | the chat: type, hold the microphone, or attach a file with **+** |
| bottom right | **Furniture**, which draws up a bar that scrolls sideways |

Type `/` or `\` (or press the menu button) for every command. `/estimate` and `\estimate` both work, and so
do ordinary sentences.

| Group | For example |
|---|---|
| Plan | *open a plan*, *open the example house*, *room 3 is the kitchen*, *calibrate the scale*, *review the plan*, *undo* |
| Explore | *take me to the kitchen*, *how do I get to the bedroom*, *where is the nearest exit*, *how big is the hall*, *enter VR* |
| Ask | *is this house good for a family of five*, *which bedroom is better for my parents*, *where should the desk go*, *why?* (needs Ollama) |
| Look | *hide the roof*, *make the roof flat*, *open the doors*, *show the trees*, *textured walls*, *top view*, *full screen* |
| Furnish | *show me sofas*, *put a bed in the bedroom*, *move it left 50 cm*, *turn it*, *push it against the wall*, *save the design* |
| Improve | *a bigger kitchen and a second bathroom*, */redesign ...*, *use version 2*, */suggest*, *accept*, *decline*, *check the light and air*, *which rooms are dark* |
| Cost | */estimate*, *use my location*, *transport is 20,000*, *labour is 480 per sq ft*, *premium finish*, *update the rates* |
| Floors | *add a floor above*, *split into floors*, *go upstairs*, *floor height is 3 m* |
| Chat | *read replies aloud*, *status*, *clear the chat* |

Commands done in the page are in `frontend/src/commands.js`; the rest are understood by the server
(`app/voice/`), so they also work by voice in VR.

Plans and designs are kept in memory: **they are gone when the server restarts**. Say *save the design* to keep
the furniture as a file.

## Building cost (Kerala)

`/estimate` gives the cost of the whole building, every floor, with a low and a high figure.

**It is a rough estimate for Kerala only. Charges for labour and transportation may vary.** Outside Kerala it says
so and gives no figure. Land, permits, design fees, compound wall, well, septic tank, connections, modular kitchen,
wardrobes and loose furniture are not included.

- **Area** is measured on the plan: rooms and walls, all floors.
- **Total**: built-up area × the all-in rate per sq ft, the average of several Kerala builders' guides.
- **Labour**: the average of the guides per sq ft, split over the trades and moved by the district's official wages.
- **Materials**: quantities (walls, floors and tiled bathroom walls from the plan; cement, steel, sand by rules of
  thumb) at the official price in the district, or the state average where the district has none.
- **Rest**: wiring, plumbing, doors, windows and the contractor: what remains of the total.
- **Transport** is added only when you give it: *transport is 20,000* or *3 trips at 4,500*.

Tell it anything you know and it is used instead: *labour is 6 lakh*, *cement is 400 a bag*, *mason wage is 1300*,
*the walls are laterite*, *the builder's rate is 2300 per sq ft*. *Use the published prices* takes it all back.

**Where the site is:** say *the site is in Thrissur*, or *use my location* for GPS. GPS works on `localhost` or
HTTPS, picks the district of the nearest town, and the position itself is not stored. A site close to a district border
can get the neighbouring district.

**The figures** were read on 24 December 2026 and are in `app/cost/rates.json` with their sources:

- Government of Kerala, Economics and Statistics:
  [Market Price of Building Materials and Labour Wage Rates, Q1 2026-27](https://ecostat.kerala.gov.in/publication-detail/market-price-of-building-materials-and-labour-wage-rates-for-the-first-quarter-of-2026---27) (all 14 districts)
- Kerala guides: [Areena Constructions](https://areenaliving.com/house-construction-cost-kerala/),
  [Valluvassery Builders](https://valluvasserybuilders.com/insights/house-construction-cost-kerala-2026),
  [Rzian Homez](https://rzianz.com/house-construction-cost-in-kerala/),
  [R+A Architects](https://www.rplusaarchitects.com/blog/architecture-4/cost-of-building-a-house-in-kerala-2026-updated-91),
  [NoBroker](https://www.nobroker.in/blog/low-cost-house-construction-in-kerala)
- Quantities and the split of labour over trades (all India):
  [Construction Estimator India](https://constructionestimatorindia.com/how-much-material-is-required-for-a-1000-sq-ft-house/),
  [Houseyog](https://www.houseyog.com/blog/building-material-cost-list/)

*Update the rates* reads those pages again and keeps the result in `data/cost/rates.json`. A page that cannot be
read, or a figure that jumps more than threefold, leaves the old figure in place. `python -m app.cost.scrape`
rewrites the figures that ship with the app.

## Furniture

*Show me sofas*, or the **Furniture** button, opens 251 pieces, best rated first: photo, stars, size. Click one and it
is placed in the room you are in, at its real size, away from doors. Its 3D model is downloaded the first time
(internet needed) and kept in `data/products`; offline, a plain starter piece is used.

- **In words**: *put two chairs in the kitchen*, *move it to the bedroom*, *replace it with a table*, *the sofa is 210 cm
  wide*, *remove all furniture*. "It" is the piece that is selected. *Undo* goes back through furniture and plan
  changes in order.
- **By hand** in 3D: drag to move, `R` turns 15°, `Delete` removes. Sofas, beds, cabinets and pictures snap to walls
  (hold `Alt` to stop that). An amber outline: it goes through a wall, overlaps something or blocks a doorway.
  A picture always hangs on a free bit of wall you can see, never inside a wall or a wardrobe or over a window.
- **The plan's own wardrobes** move the same way, by hand or in words (*move the wardrobe to the bedroom*, *turn it*, *the wardrobe is 1.5 m wide*).
  They stay part of the plan, so the 2D plan and VR follow; *undo* puts them back, and *remove all furniture* leaves them.
- **Your own products**: attach a photo or a `.glb` file, or paste a link. A link uses only what the page publishes
  for sharing, and many big shops refuse programs: then save the photo and attach that.
- **Tiles, flooring, wallpaper, roofing**: attach a photo and say *use the red tiles on the kitchen floor*. The
  picture repeats at its real size.

In VR you can look and walk, but not move furniture yet.

The ratings are Amazon's, as collected in 2023; they are not live. There are no prices. No shop site is
scraped: photos, sizes and models come from an open data set (see *Credits*). `scripts/build_catalogue.py` rebuilds the list.

A piece's 3D model (0.3 to 40 MB) is downloaded the first time it is used, by the computer the server runs on. A dropped
connection is tried three times. If it still fails, the message (and the server window) says why: no connection, too
slow, or a certificate problem (those the computer itself trusts, such as an antivirus's, are accepted). A plain piece
of the same kind is put in the room instead; it needs no internet.

Links are fetched by the server, so `app/design/links.py` opens public web addresses only (checked at every
redirect), never the local network.

## Redesign from your words

Say what you want from the house: *a bigger kitchen and a second bathroom*. Up to three versions open at the top
left. **Now / 1 / 2 / 3** compares them on the plan: new walls in pink, walls to take down dashed red, changed rooms
in yellow. Each lists the new room sizes, the metres of wall, the doors and windows, and the rough difference in cost
(Kerala rates; pipes and fittings not counted). *Accept* makes it the plan in 2D and 3D, *undo* brings the old one back.

| Wish | Say |
|---|---|
| Size | *make the kitchen bigger*, *the bedroom 2 m² bigger*, *kitchen 20 m2*, *a smaller hallway* |
| New room | *another bathroom*, *3 bedrooms*, *add a storage* |
| Open up, remove | *open up the kitchen and the living room*, *remove the office* |
| Change use, swap | *turn the office into a bedroom*, *swap the bedroom and the office* |
| Leave alone | *..., but keep the bedroom* |

`/redesign` followed by a wish always asks for versions. Common wordings are read by rules; with Ollama running,
freer ones (*my mother is moving in*) go to the model, which only works out what is wanted. Geometry draws every
wall, and a version is dropped if a room would be cut off, too small or too narrow, lose its only window, or be
reached only through a bedroom. When part of a wish does not fit, the rest is offered and the reason is given.

**These are sketches.** The program cannot tell which walls carry the house: an engineer must check before a wall is
moved. It rearranges what is inside the outer walls of one floor; it does not build outwards, change several floors
together, or design a house from nothing. Several wishes on a large plan can take up to half a minute.

API: `POST /api/blueprints/{id}/redesign` with `{"text": "..."}`, then `POST .../redesign/{n}/use`. The code is in
`app/analysis/`: `wishes.py` reads the sentence, `reshape.py` moves walls, `redesign.py` finds and scores the versions.

## Suggested improvements

Small changes that leave every wall where it is pop up at the top left. *Show on plan* marks the rooms and
the new opening, *Accept* makes the change in 2D and 3D, *Decline* drops it, and *undo* takes it back. Closed the
pop-ups? `/suggest` works them out again. Doubts from the plan review appear in the same place.

- **Swap two rooms.** Every pair of named rooms of similar size (up to 1.6 times) is tried and
  the plan scored before and after: windows in living spaces, room sizes, the walk from bedrooms
  to a bathroom, the kitchen beside the living room, bedrooms next to a garage, and so on. Moving
  a kitchen or bathroom counts against the swap, because pipes move too. Only clear gains are
  offered, with any trade-off written out. Halls, garages, saunas and boiler rooms stay put.
- **Add a window** to a living space that has none, or in a side wall so air can cross the room.
- **Add a door** to a room without one, or to a bedroom reached only through another private room.
- **Move a door** when a WC opens onto the kitchen or living room and a hall is next to it.

Name the rooms first (*room 3 is the kitchen*, or *review the plan*): most rules need to know what a room is.
These are rules of thumb, not a building-code or structural check.

API: `GET /api/blueprints/{id}/suggestions`, `POST .../suggestions/apply` with `{"id": "..."}`.
The rules live in `app/analysis/improve.py`.

## Floors and buildings

A house with several floors is a **building**: one plan per floor, stacked.

- **IFC** (`.ifc`, from Revit, ArchiCAD and similar): every storey comes in at once, with real
  heights, window sills and heads, fixed or opening windows, stairs, and the site latitude.
  Needs `pip install ifcopenshell`.
- **One plan per floor** (DXF or image): open the ground floor, then say *add a floor above*
  and choose its plan. It is placed stairs over stairs; failing that, the
  outlines are lined up. Adjust with *floor height is 3 m* and
  *shift this floor right 20 cm*.
- **Several floors on one sheet**: the upload says so; *split into floors* cuts the sheet
  into one plan per floor and stacks them.

A two-storey example is in `data/samples/Duplex_Apartment.ifc` (the *Duplex Apartment*
BIM sample model, a widely used open IFC test file: two mirrored flats over two floors).

The 3D view shows the whole building; the floor buttons cut it away above a floor so you
can look in. In VR you teleport up the stairs. Voice commands work on the floor you are on.

## Light & air

*Check the light and air* works out, for every room on every floor:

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

Say *check the light, north is 30* (degrees clockwise from the top of the drawing) for the window
directions to be right, and *... for a warm humid climate* for yours. The results are estimates for comparing options, not a compliance certificate.
Then ask: *how bright is the kitchen*, *is bedroom 1 well ventilated*,
*which rooms are dark*.

## Voice and VR

Hold the microphone in the chat while you talk, or the **grip** button on a VR controller. Say *read replies
aloud* to hear the answers. Everything the server understands can be spoken: rooms, routes, corrections, furniture,
light, cost.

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
- **Understanding:** rules read the usual phrasings instantly; for other commands the local model
  (Ollama, when on) picks one of these intents and copies the room names. Every number,
  route and area comes from the plan and the room graph, never from the model.
- **Open questions** go to the model with the plan as facts (see *Questions about the plan* below).
- **Where you are:** the GLB carries an empty node at each room (`anchor_<room id>`) and at the
  plan origin (`plan_origin`), so the viewer sends its position in plan metres and the server
  finds the room you are in; "here" and "this room" mean that room.
- **Speech in:** with `pip install faster-whisper` the server transcribes on your CPU (Whisper
  `base.en`, set `WHISPER_MODEL` for another), offline, biased toward the plan's room names. This
  is what works in a VR headset browser. Without it the pages use the browser's own speech
  recognition (Chrome/Edge; it sends audio to the browser maker, and headsets do not have it).
- **Speech out:** the browser's own voice.
- **In VR:** the reply also shows on a small panel in front of you. Microphones need HTTPS on
  anything but `localhost`, the same as WebXR (see *Running on your local network*). Allow the
  microphone once before entering VR: the permission prompt can hide behind the headset view.

## Corrections and the language model

Geometry stays deterministic: walls, rooms, areas, doors, stairs and every number come from the
parsers and Shapely. A local LLM (Ollama) is used only for the calls rules cannot make, and
people can correct anything in plain words. Both go through one set of edit ops
(`app/edits.py`), so every change is validated, recorded, and can be undone.

- **Correct it in words** (`POST /api/blueprints/{id}/corrections`, or just say it in
  the chat): "room 3 is the sauna", "rooms 1, 3 and 4 are one bathroom", "the stair in the WC is
  a bench", "the window between the kitchen and the hall is a door", "delete room 7", "the hall
  is the exit". The LLM maps the sentence onto the plan's real ids; without it, rules do.
  Typos and loose names are tolerated ("bedrom", "the toilet", "3"). The reply says what was
  understood, and *undo* reverts it.
- **Questions about the plan** (`app/llm/answer.py`): "is this house good for a family of five?", "why?",
  "could a wheelchair user live here?". Rules first work out what follows from the plan (how many people it
  suits, which doors are too narrow, how the bedrooms compare, good and weak points); the model puts that into
  words, and remembers the last three turns. A sentence with a measure or price that is not in those facts is
  left out, and so is a command the app does not know. A question never changes the plan. With `qwen3.5:4b` on
  four CPU cores an answer took 5 to 25 seconds. It is a small model: treat matters of opinion as a second
  opinion, not as advice from an architect.
- **Review** (*review the plan*, `POST /api/blueprints/{id}/review`): the LLM reads a measured description of
  the plan (areas, sizes, doors, windows, which rooms connect, fixtures, stairs, earlier
  corrections) and assumes room types, with a confidence and a reason. It also flags doubtful
  detections (a "stair" in a sauna, a "window" between two rooms). Names are applied on their
  own only to rooms nobody named, above 60% confidence, and are drawn with a "?" until a person
  confirms. Doubts about structure are never applied on their own: each one is a
  suggestion to accept or decline. Without an LLM, simple rules make low-confidence suggestions instead.
- **A person always wins.** Each room records where its name came from (`label_source`:
  human, drawing, OCR, fixtures, LLM, rules). OCR, fixtures and the review never overwrite a
  name a person gave. A name that looks unlikely (a 1 m² "Bedroom") is kept, with a note.

Start Ollama with a model pulled (a small one is enough on a laptop CPU, e.g.
`ollama pull qwen3.5:4b`), then start the app. A running Ollama is found on its own; the
start-up banner prints an `llm :` line saying which model it will use:

```bash
python main.py serve --llm qwen3.5:4b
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
- The timeout is 300 s (`OLLAMA_TIMEOUT`). A review takes about a minute on a CPU, so
  uploads do not run it unless `LLM_REVIEW_ON_UPLOAD=1`. Say *review the plan* instead.

`OLLAMA_URL` / `OLLAMA_HOST` point at another machine. `GET /api/llm/status` shows whether the
server is reachable, which models are pulled, and whether the chosen one is among them. Any LLM
failure falls back to rules; the app never stops working without one.

## VR, GPS and the microphone need HTTPS on other devices

Browsers allow VR, location and the microphone only on `localhost` or HTTPS. On the computer the server runs on,
nothing is needed. A phone or headset opening `http://192.168.x.x:8000` gets the 3D view but none of the three, so set
this up **before** demo day:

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
- `main.py serve` listens on the whole network. Find the address with `ipconfig` (Windows) or `ifconfig`
  (macOS/Linux), and open `https://<that address>:8000`.
- There is no log-in. Use it on a network you trust, never on the open internet.
- All presenting devices must be on the **same Wi-Fi** — this won't work across networks or
  on mobile data. Some corporate/campus/guest networks block device-to-device traffic; a
  phone hotspot or home router is most reliable.
- The 3D viewer no longer depends on a CDN: Three.js and its addons are vendored under
  `app/static/vendor/three/` and loaded via the import map in `viewer.html`. Keep that folder
  in the repo (or re-download the same pinned version) when deploying.

## How it works

```
DXF ─────────────► app/parsers ─┐
image, PDF ──────► app/cv ──────┤► NormalizedFloorplan ─► app/mesh ─────► 3D model (GLB) ─► viewer, VR
IFC ─────────────► app/parsers ─┘   (metres, y up)     ├► app/skg ──────► rooms and doors as a graph: routes, exits
                                                       ├► app/analysis ─► light, air, improvements
words, voice ────► app/voice ───► edits, answers ──────┼► app/design ───► furniture and materials
                                                       └► app/cost ─────► building cost
```

Reading a drawing can go wrong; working with what was read cannot make things up. That is why every part that was
read can be corrected in words, and why the language model never produces a number.

### Scale of an image

Raster plans carry no units, so real-world scale comes from a fallback chain:

1. `?pixels_per_meter=` at upload, if the caller already knows it.
2. **Two-point calibration** — `POST /api/blueprints/{id}/calibrate` with two image points and
   the real distance between them. *Calibrate the scale* shows the source image with the parsed walls drawn on top: click two ends of a
   known dimension, type the length, and every coordinate, area, opening width, mesh and graph
   rescales together (`app/cv/scale.py` — no re-parse, no model run).
3. Otherwise the parser estimates px/m from median wall thickness (assumed 0.20 m) and flags it
   in `warnings` — never silently wrong.

Printed dimensions are supported too: `POST .../calibrate` accepts the text itself
(`12'-6"`, `3500`, `3.5 m`) instead of a converted number, and
`GET /api/blueprints/{id}/dimensions` lists the dimension strings OCR found so you can pick
the one next to your two clicks.

### Reading an image with the model

1. **Several looks** (`app/cv/looks.py`). One pass squeezes the whole sheet into 640 px, and a small drawing or a thin
   wall is lost. So the drawing is found first, cut out of the sheet, and read again larger and mirrored. Walls and
   floors are averaged over the looks; a door or window seen in several counts once. When walls run over the edge of the
   cut-out, it is made larger and looked at again.
2. **Walls** (`app/cv/raster.py`). The wall mask becomes straight pieces with a thickness. What the pieces do not cover
   (piers between windows, slanted walls, blocks) is added; loose specks such as handwriting are left out.
3. **Doors and windows** go into the gaps of the wall line. A window lies along its wall, from wall end to wall end.
   Where the drawing shows a door's swing arc clearly, the arc gives the hinge (`app/cv/door_arc.py`), and the doorway
   must be on a side of the symbol that touches it.
4. **Rooms** (`app/cv/rooms.py`) are the spaces between the finished walls with the doorways shut. The model's floor only
   says which spaces are rooms, and where to divide one when a wall was missed. Large ground beside the house, with walls
   along less than 40 % of its edge, is not a room.

Scans over 2000 px are read at 2000 px. `scripts/eval_plans.py` scores the finished plan against labelled images.

### Cleaning up raster results

After either engine, `app/parsers/corners.py` tidies what reads as errors in 2D and 3D:
- **Corner overhangs:** log-house corners are drawn with the logs crossing, and scans overshoot.
  A free wall end that runs up to 0.7 m past a crossing wall is cut back to that wall's outer
  face, giving a clean filled corner. Tee junctions and door jambs are left alone.
- **Doors across walls:** a door read from its swing arc can come out perpendicular to its wall.
  It is turned to lie along the wall (or the window line) it crosses, at most 1.2 m wide, and a
  window under it gives up that stretch. A doorway that only reaches into a wall at its end (a
  door right at a corner) does not cross it and is left alone.
  A door across a gap between two walls or windows in line is turned into that gap.
- **Doors at a corner (YOLO engine):** two doors on adjacent walls can both land on one wall,
  because a door symbol's leaf lies along the other wall. Doors that overlap or nearly touch on
  one wall line, or that do not sit on a wall line at all, are placed again jointly: each side of
  each door symbol is read against the wall mask for a gap with wall carrying on in line, and
  every door takes its best gap that no other door has. A door already sitting in one of its own
  gaps keeps it; the other one moves. When its own doorway was read as solid wall, it goes on the wall its symbol
  stands against. The two leaves of a double door stay together.
  A door much narrower than its symbol gets the symbol's width.
- **Windows on top of windows:** overlapping windows on one line are merged.

### Built-in wardrobes (raster plans)

Plans draw a wardrobe as a strip about 0.6 m deep against a wall, split into a row of empty cabinet cells (often with a dashed hanging rail). `app/cv/cabinets.py` finds such strips. Each one:

* is two or more clean rectangular cells, or one cell at least 1.2 m long with a rail;
* is 0.35–0.9 m deep;
* stands along a wall, inside the building.

Some things are deliberately not taken:

* kitchen counters, whose cells are broken up by sinks and stoves;
* beds, which are a single deep box;
* sauna benches and stair treads, which are too shallow.

They appear as `cabinets` in the plan JSON, as pale blocks in the 2D plan, and as 2.1 m blocks in 3D (node `cabinets`, assumed height). Turn them off with `MeshOptions(include_cabinets=False)`. Remove a wrong one with the edit `{"op": "delete_cabinet", "cabinet": N}`.

### Completing walls from the drawing (raster plans)

The model often finds only part of a wall. Three passes complete it from the image itself:

* **Follow the drawn wall.** Each wall end is extended while the image keeps drawing solid wall there. Hatching over a wall, such as a fireplace, is crossed when the wall resumes in line. Blank paper (a doorway) and window glyphs stop it, and nothing grows past the rooms' bounding box, so terrace rails and site lines stay out.
* **Fill short gaps beside openings.** A gap of up to 0.6 m between a door or window and the next thing in line is filled with wall. That keeps a porch front made of door, window and door in one wall instead of leaving it as a hole.
* **Read what is still open.** Each longer open stretch of a wall line (0.6 to 6 m) is read pixel by pixel:
  * solid ink becomes wall;
  * in an outer wall, a mid-grey fill across the whole thickness becomes a window;
  * blank paper stays open, as a doorway.

Doors or windows the model put on solid wall are dropped. An unlabelled gap wider than 1.3 m is treated as an open passage rather than a door.

### Window and door ends

An opening is cut only inside its wall:

* **Corners.** Where a window or door runs into a crossing wall, the cut stops 8 cm short, so the corner stays solid.
* **Free ends.** Where an opening runs past the end of its wall with nothing beyond it, a 15 cm pier closes that end. Without it, a sill and lintel would hang open.
* **Slits.** A gap of up to 12 cm between an opening and the wall next to it is filled in, so it does not show as a full-height crack.

### Roof (assumed)

Plans do not show the roof, so the 3D and VR model carries two assumed ones: say *show the roof*, *make the roof
flat*, *make the roof pitched* or *hide the roof*:

- **Pitched**: a 30° hipped tiled roof that follows the outline wing by wing (valleys
  where wings meet, open over courtyards), with a flat top on very wide wings.
- **Flat**: a concrete slab on the wall tops with a 0.9 m parapet.

### Look: textured walls and outdoors (optional)

Two options make VR feel less like a grey model; both are drawn in the browser
(no downloads, works offline and on a headset) and remembered between visits:

- **Walls: textured**: plastered walls and ceilings, wooden floors and stairs, clay tiles on
  the pitched roof, concrete on the flat one. (Say *textured walls*.)
- **Outdoors**: sky, grass, hills, trees, coconut palms and shrubs around the house, kept
  clear of the walls. Automatic = on in VR, off on the desktop. (Say *show the
  trees*.)

Cost: about 18 draw calls and 27k triangles for the Duplex with everything on (7 draw
calls plain), four small textures, no real-time shadows: well within what a standalone
headset like a Quest renders at full frame rate.

### Quality: high on a PC with a graphics card

Say *high quality* or *standard quality*. High adds what a dedicated GPU (NVIDIA, AMD,
Apple M-series, Intel Arc) handles easily:

- soft sun shadows (a 4k shadow map fitted to the building),
- light and reflections from a sky dome (blue above, warm bounce from the ground),
- filmic tone mapping, so bright walls and dark corners both keep detail,
- ambient occlusion: soft darkening where walls meet floors and each other (desktop only;
  post-processing does not run inside a WebXR session, the rest does),
- glass that reflects the sky, waxed floors, steel door handles.

Automatic: high when the browser reports a dedicated GPU; standard on phones, standalone
headsets, integrated/unknown GPUs and software rendering. Your choice is remembered. A Quest on **Link / Air Link**
runs the PC's browser, so it gets high quality in VR too.

### Doors and windows in 3D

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

## Known limits

- **A folding or curtain opening** drawn as a zigzag can come out as a small window.
- **Images unlike the training data** (hand sketches, heavy hatching) read worse. Try *use the OpenCV engine*, correct
  the rest in words, and calibrate the scale: without it, sizes are estimated from the wall thickness.
- **Open-plan spaces** in an image come out as one room when no wall or door is drawn between, say, kitchen
  and living room.
- **DXF** needs walls that form closed loops to find rooms. A unit in the file that gives an impossible building
  (a house 80 cm wide) is corrected by itself, with a note; still wrong? Say *drawing units are mm*. Doors and windows
  are found from their blocks, swings, panes, layers, tags (`D1`, `W3`) and US size codes (`2668`); an opening
  drawn with none of these is left as a gap.
- **Stairs, bathrooms and wardrobes** in images are found by shape. Coarse scans miss some, and look-alikes slip in.
- **Room names in an image** need PaddleOCR and about a minute a page on a CPU.
- **Light, air, improvements and cost are estimates** for comparing options: not a compliance check, not a quotation.
- **Memory only, no log-in**, one user at a time in mind.
- Not tried on: a real headset, a dedicated graphics card, a real GPS receiver. These were checked with simulated ones
  or in software.

## Reading images with a trained model

Put a YOLO segmentation checkpoint anywhere under `weights/` or `runs/`, or set `SPATIAL_YOLO_WEIGHTS=/path/to/best.pt`.
Classes are matched by name (`wall`, `*door`, `*window`, `floor`/`room`). The one trained in this repository
(YOLO11n-seg, 39 epochs on CubiCasa5K) scores a mean mask IoU of 0.728 on 748 validation plans; OpenCV alone
scores 0.430 on walls.

```bash
python main.py check                             # what is installed and found
python main.py inspect                           # epoch and scores of every checkpoint found
python main.py train --epochs 5 --batch 8        # train on this computer
python main.py                                   # the same as a menu
```

No graphics card? Use `kaggle.ipynb` (Kaggle) or [`COLAB.md`](COLAB.md) (Google Colab).

## Work on it

```bash
pytest                          # server tests
```
```bash
cd frontend
npm install
npm test                        # the chat commands and hanging pictures
npm run dev                     # live reload on http://localhost:5173, API from :8000
npm run build                   # rewrites app/static/ui/, which is committed
```

- [`STATUS.md`](STATUS.md): what is completed and what is open. [`WORKPLAN.md`](WORKPLAN.md): the original plan, ticked off.
- [`API.md`](API.md): every endpoint. Swagger is at `/docs`.

## Credits

- **Furniture**: photos, sizes and 3D models from [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Data, images and models: Amazon.com. Archives: Matthieu
  Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora (Amazon.com), Jasmine Collins and Jitendra Malik (UC Berkeley).
  Changed here: textures made smaller.
- **Ratings**: [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), McAuley Lab, UC San Diego.
- **Towns**: [GeoNames](https://www.geonames.org/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); some taluk towns added here.
- **Prices and wages**: the sources under *Building cost*.
- **Training data**: CubiCasa5K (Kalervo et al., 2019). **Sample building**: the Duplex Apartment IFC test model.
- **Font**: Archivo (SIL Open Font License). **3D**: three.js (MIT).

Reading on the ideas behind it: HouseGAN (Nauata et al., 2020), Plan2Scene (Vidanapathirana et al., 2021),
HouseDiffusion (Shabani et al., 2023), LayoutGPT (Feng et al., 2023).

## License

TBD.
