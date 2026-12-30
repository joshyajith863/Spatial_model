# Spatial Copilot: status

_24 December 2026. What works right now. How to use it: [`README.md`](README.md). The original plan: [`WORKPLAN.md`](WORKPLAN.md)._

Check it yourself:

```bash
pytest
```
```bash
cd frontend && npm test
```
```bash
python main.py serve --port 8000 --open
```

---

## ✅ Completed

### Reading plans
- [x] **DXF**: walls (double lines paired, real thickness), rooms, doors told apart from windows, units
- [x] **DXF from other offices**: walls of several layers, plans inside external references, wrong units in the file,
  doors and windows known only by a tag or a size code, foundations and porches left out, notes not taken for room names
- [x] **Images and PDF**: trained YOLO model, with OpenCV when there is no model or it finds no rooms
- [x] **IFC**: every storey at once, with real heights and sills
- [x] Stairs, bathrooms and WCs from their fixtures, built-in wardrobes
- [x] Clean corners, gaps between inner and outer walls closed, window and door ends inside their wall
- [x] Doors on adjacent walls placed on the right wall
- [x] Walls, terraces and site lines outside the house left out
- [x] Room names from the drawing (PaddleOCR, on request)
- [x] Scale: from two clicks, a printed dimension, pixels per metre, or estimated and flagged

### Correcting and understanding
- [x] Any correction in plain words, checked before it is applied, with undo
- [x] Local language model through Ollama, tuned for a laptop without a graphics card; rules when it is off
- [x] Plan review: names rooms, flags doubtful parts; a person's word always wins
- [x] Suggested improvements: swap rooms, add or move a door or window
- [x] Suggestions as pop-ups at the top left with **Accept** and **Decline**, and `/suggest`

### Redesigning from text
- [x] A wish in plain words gives up to three versions: bigger, smaller, new, joined, removed, swapped rooms, new use
- [x] Versions compared on the plan, with new and removed walls, room sizes and the difference in cost
- [x] Accept, decline and undo, in the chat, by voice and in the panel
- [x] Wishes that do not fit are named, with the reason

### 3D and VR
- [x] 3D model with floors, ceilings, stairs, window glass, panelled doors that open
- [x] Pitched and flat concrete roof
- [x] Textured walls and outdoors, optional
- [x] High quality on a computer with a graphics card, standard elsewhere
- [x] VR walk-through with teleporting
- [x] Several floors: stacked, lined up at the stairs, split from one sheet, shifted, own heights

### Light and air
- [x] Daylight per room: formulas, or Radiance ray tracing; heat map in 2D, 3D and VR
- [x] Ventilation: cross, through, single-sided and up the stairwell

### Furniture
- [x] 251 rated pieces with photo, size and 3D model, in a see-through bar that scrolls sideways
- [x] Placing, moving, turning, copying, replacing and removing in words or by hand
- [x] Own products from a photo, a 3D file or a link; tiles, wallpaper, flooring, roofing
- [x] Save and load a design

### Building cost
- [x] `/estimate` (and `\estimate`): the whole building, all floors, with a low and a high figure
- [x] Kerala only; elsewhere it says so and gives no figure
- [x] Official prices and wages for the 14 districts, averaged with builders' guides read from the internet
- [x] Transport, labour, wages, material prices, finish and wall material as the user gives them
- [x] District from GPS or by name
- [x] The statement that charges for labour and transportation may vary, with every estimate
- [x] *Update the rates* reads the sources again

### The app
- [x] Open questions about the plan answered by the local language model, from facts the rules work out
- [x] Everything from one small see-through chat box at the bottom left, by typing or voice
- [x] Commands menu on `/` or `\`
- [x] The plan fills the window; 2D plan, 3D, Light, Cost and Details views; full screen
- [x] Glass panels in the style of iOS
- [x] A plain ring while it works
- [x] Example house, drag and drop, phone layout
- [x] Pictures always hang where they can be seen; the plan's own wardrobes can be moved, turned, resized and removed

### Around it
- [x] Loader (`main.py`), HTTPS, all page files served locally
- [x] Training notebooks for Kaggle and Colab; YOLO11n-seg trained for 39 epochs
- [x] Documentation brought in line with the project

---

## How it was checked

- 688 server tests and 16 frontend tests (chat commands, placing on walls) pass.
- Open questions in the chat were tried with a live Ollama and Qwen3.5 4B on four CPU cores (5 to 25 seconds an answer).
- Every command in the menu was run in a real browser (Chromium, drawing in software), with the example house and with
  real files: two DXF floors, an IFC model with two storeys, a PDF, an image, product photos, a 3D file.
- Phone size (390 × 800) and full screen were checked the same way.

The YOLO model on the 748 CubiCasa5K validation plans, and OpenCV without a model (mask IoU):

| | floor | wall | door | window | mean |
|---|---|---|---|---|---|
| YOLO11n-seg | 0.864 | 0.586 | 0.737 | 0.724 | 0.728 |
| OpenCV | | 0.430 | | | |

The finished plan, as the user gets it (`scripts/eval_plans.py`: F1, 1 is perfect), on 180 of those plans that were not
looked at while the reader was improved in December 2026:

| | walls | rooms | doors | windows | time per plan |
|---|---|---|---|---|---|
| before | 0.918 | 0.734 | 0.834 | 0.794 | 2.6 s |
| now | 0.936 | 0.737 | 0.853 | 0.851 | 3.8 s |

Rooms hardly moved: most misses are open-plan spaces that the labels divide by use, with no wall drawn between them.
The same dataset trained the model, so plans in another style will score lower.

Training on from the 39-epoch checkpoint made it worse (stripped checkpoints carry no optimiser state). If you train
again, do it in one go and resume only from a full `last.pt`.

## ⬜ Not checked on the real thing

- [ ] A VR headset, including its microphone
- [ ] A dedicated graphics card (high quality ran in software only)
- [ ] A real GPS receiver (positions were simulated)
- [ ] Product links to live shops (many refuse programs)

## ⬜ Open

- [ ] Redesign: building outwards, several floors together, a whole house from nothing
- [ ] Redesign: which walls carry the house is not known, so an engineer must check
- [ ] Redesign: free wording tried with a stand-in model only, not yet with a real Ollama model
- [ ] Moving furniture by hand inside VR
- [ ] Augmented reality on a phone
- [ ] Averaging missing or contradicting measurements with the language model
- [ ] Images: open-plan kitchen and living room come out as one room
- [ ] Some wardrobe cells in log-house plans are missed
- [ ] Plans are lost when the server restarts (kept in memory)
- [ ] No log-in: for a trusted network only

Known limits of each part are in the README under *Known limits*.
