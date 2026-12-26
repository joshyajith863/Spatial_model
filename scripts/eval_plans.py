"""
Score the finished plan (walls, rooms, doors, windows) against labelled images.

`eval_raster.py` scores masks. This runs the whole image reader, as the app does, and
compares what a user gets with the labels: a COCO file whose categories are named like
wall, window, door and room / bedroom / kitchen / bathroom (doors labelled by the box
around their swing). CubiCasa5K in that form: https://huggingface.co/datasets/phungpx/cubicassa5k-coco
(licence CC BY-NC-SA: not for commercial use, and not included here).

    python scripts/eval_plans.py --coco valid.json --images valid/ --limit 60
    python scripts/eval_plans.py --coco valid.json --images valid/ --engine opencv

Walls: share of the drawn wall and window area found, and share of the built area that is
real, both with half a wall thickness of slack. Rooms: overlap (IoU) of 0.7 or more.
Doors and windows: the middle lies on the labelled one, or within a wall thickness of it.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ROOM_WORDS = ("room", "bath", "bed", "kitchen", "living", "space")


def kind_of(name: str) -> str | None:
    name = name.lower()
    for kind in ("wall", "window", "door"):
        if kind in name:
            return kind
    return "room" if any(word in name for word in ROOM_WORDS) else None


def load_labels(coco: Path, images: Path) -> list[dict]:
    data = json.loads(coco.read_text())
    kinds = {c["id"]: kind_of(c["name"]) for c in data["categories"]}
    plans = {i["id"]: {"path": str(images / i["file_name"]), "w": i["width"], "h": i["height"],
                       "wall": [], "window": [], "door": [], "room": []} for i in data["images"]}
    for a in data["annotations"]:
        kind = kinds.get(a["category_id"])
        if kind and isinstance(a.get("segmentation"), list):
            plans[a["image_id"]][kind] += [np.array(p, float).reshape(-1, 2) for p in a["segmentation"] if len(p) >= 6]
    return [p for p in plans.values() if p["wall"]]


def _paint(shape, polygons) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    for p in polygons:
        cv2.fillPoly(mask, [np.round(p).astype(np.int32)], 1)
    return mask


def _bar(a, b, thickness) -> np.ndarray | None:
    d = b - a
    n = float(np.hypot(*d))
    if n < 1:
        return None
    side = np.array([-d[1], d[0]]) / n * max(thickness, 1) / 2
    return np.array([a + side, b + side, b - side, a - side])


def _pairs(cost: np.ndarray) -> int:
    """How many can be matched one to one, nearest first (cost under 1)."""
    cost, found = cost.copy(), 0
    while cost.size:
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        if cost[i, j] >= 1:
            break
        found += 1
        cost[i, :] = cost[:, j] = 9
    return found


def score(truth: dict, plan, height: int, width: int) -> dict:
    """`height`, `width`: of the image as the app loaded it."""
    ppm, shape = plan.pixels_per_meter, (truth["h"], truth["w"])
    fit = np.array([truth["w"] / width, truth["h"] / height])

    def px(p):
        return np.array([p.x * ppm, height - p.y * ppm]) * fit

    real = _paint(shape, truth["wall"])
    depth = cv2.distanceTransform(real, cv2.DIST_L2, 3)
    top = np.array(shape) - 1
    wall = 2 * float(np.median([max(depth[tuple(np.clip(np.round(p.mean(0))[::-1].astype(int), 0, top))], 1)
                                for p in truth["wall"]]))
    bars = [_bar(px(x.start), px(x.end), (x.thickness_m or 0.2) * ppm * fit[0]) for x in plan.walls]
    bars += [_bar(px(o.start), px(o.end), wall) for o in plan.openings if o.kind == "window"]
    built = _paint(shape, [b for b in bars if b is not None])
    real |= _paint(shape, truth["window"])
    clear = cv2.dilate(_paint(shape, truth["door"]), np.ones((3, 3), np.uint8)) == 0
    slack = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(max(2, wall / 2)) + 1,) * 2)
    b, r = (built > 0) & clear, (real > 0) & clear
    precision = float((b & (cv2.dilate(real, slack) > 0)).sum() / max(b.sum(), 1))
    recall = float((r & (cv2.dilate(built, slack) > 0)).sum() / max(r.sum(), 1))
    out = {"wall": (precision, recall)}
    for kind in ("door", "window"):
        mine = [(px(o.start) + px(o.end)) / 2 for o in plan.openings if o.kind == kind]
        cost = np.array([[max(-cv2.pointPolygonTest(q.astype(np.float32), tuple(map(float, m)), True), 0) / wall
                          for q in truth[kind]] for m in mine]).reshape(len(mine), len(truth[kind]))
        out[kind] = (_pairs(cost), len(mine), len(truth[kind]))
    want = [_paint(shape, [q])[::2, ::2] > 0 for q in truth["room"]]
    have = [_paint(shape, [np.array([px(p) for p in x.polygon])])[::2, ::2] > 0 for x in plan.rooms]
    cost = np.array([[0 if (a & b).sum() >= 0.7 * max((a | b).sum(), 1) else 9 for b in want] for a in have])
    out["room"] = (_pairs(cost.reshape(len(have), len(want))), len(have), len(want))
    return out


def one(job: tuple[dict, str]) -> dict:
    truth, engine = job
    cv2.setNumThreads(1)
    from app.cv import raster
    start = time.time()
    try:
        height, width = raster.load_raster(truth["path"]).shape[:2]
        if engine == "yolo":
            import torch
            torch.set_num_threads(1)
            from app.cv.yolo_floorplan import parse_raster_yolo as parse
        else:
            parse = raster.parse_raster
        out = score(truth, parse(truth["path"]), height, width)
    except Exception as error:                  # an unread plan counts as nothing found
        out = {"wall": (0.0, 0.0), "error": f"{type(error).__name__}: {error}"}
        out |= {k: (0, 0, len(truth[k])) for k in ("door", "window", "room")}
    return out | {"plan": Path(truth["path"]).name, "seconds": round(time.time() - start, 1)}


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def summary(rows: list[dict]) -> dict:
    out = {"plans": len(rows), "errors": sum("error" in r for r in rows),
           "seconds": float(np.mean([r["seconds"] for r in rows]))}
    out["wall"] = {"precision": float(np.mean([r["wall"][0] for r in rows])),
                   "recall": float(np.mean([r["wall"][1] for r in rows])),
                   "f1": float(np.mean([f1(*r["wall"]) for r in rows]))}
    for kind in ("room", "door", "window"):
        hit, mine, real = np.sum([r[kind] for r in rows], axis=0)
        p, r = hit / max(mine, 1), hit / max(real, 1)
        out[kind] = {"precision": float(p), "recall": float(r), "f1": float(f1(p, r))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=60, help="plans, picked at random but always the same ones")
    ap.add_argument("--engine", choices=("yolo", "opencv"), default="yolo")
    ap.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "plan_eval" / "summary.json")
    args = ap.parse_args()
    plans = load_labels(args.coco, args.images)
    random.Random(7).shuffle(plans)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with get_context("spawn").Pool(args.workers) as pool:
        rows = list(pool.imap_unordered(one, [(p, args.engine) for p in plans[:args.limit]]))
    total = summary(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": total, "plans": rows}, indent=1))
    print(f"{total['plans']} plans, {total['errors']} not read, {total['seconds']:.1f} s each")
    for kind in ("wall", "room", "door", "window"):
        print(f"  {kind:7s} F1 {total[kind]['f1']:.3f}   correct {total[kind]['precision']:.2f}   found {total[kind]['recall']:.2f}")


if __name__ == "__main__":
    main()
