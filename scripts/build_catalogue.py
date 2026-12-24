"""Build app/design/catalogue.json: real furniture with photos, sizes and 3D models.

    python scripts/build_catalogue.py --work /tmp/abo [--ratings ratings.json]

Source: Amazon Berkeley Objects (ABO), https://amazon-berkeley-objects.s3.amazonaws.com,
Creative Commons Attribution 4.0. It is an open release of product listings, so no
shop page is scraped. ABO has no star ratings; --ratings takes a JSON object
{item id: [average, number of ratings]} from elsewhere, and then only well-rated
products are kept, best first.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.design.products import guess_shape  # noqa: E402

BASE = "https://amazon-berkeley-objects.s3.amazonaws.com/"
KINDS = {"SOFA": "sofa", "CHAIR": "chair", "STOOL_SEATING": "chair", "TABLE": "table", "DESK": "table",
         "BED": "bed", "CABINET": "cabinet", "DRESSER": "cabinet", "SHELF": "cabinet", "RUG": "rug",
         "LAMP": "lamp", "WALL_ART": "picture", "HOME_MIRROR": "picture", "HOME_FURNITURE_AND_DECOR": None}
GROUP = {"DESK": "desk", "STOOL_SEATING": "stool", "HOME_MIRROR": "mirror"}
# Width, depth, height a real one has (m): drops mislabelled and wrongly scaled models.
SANE = {"sofa": ((1.1, 3.6), (0.6, 2.6), (0.55, 1.3)), "chair": ((0.3, 1.2), (0.3, 1.2), (0.4, 1.4)),
        "table": ((0.3, 2.8), (0.25, 1.6), (0.3, 1.3)), "bed": ((0.85, 2.3), (1.7, 2.6), (0.25, 1.8)),
        "cabinet": ((0.3, 2.4), (0.2, 0.8), (0.4, 2.3)), "rug": ((0.6, 4.0), (0.6, 4.0), (0.0, 0.12)),
        "lamp": ((0.15, 0.9), (0.15, 0.9), (1.15, 2.1)), "picture": ((0.25, 1.8), (0.0, 0.15), (0.25, 1.6))}
SKIP = re.compile(r"slipcover|cover only|replacement|set of [2-9]|[2-9][- ]?(?:pack|piece|count)|pack of|cushion|"
                  r"floating|wall unit|wall shel|\bkids?\b|child|dog|\bpet\b|gaming|folding|mattress|headboard|sample|swatch|toddler", re.I)
BRAND = re.compile(r"^\s*(?:amazon\s*brand|marque amazon|amazon marke)\s*[-–—:]\s*", re.I)


# Their main photo is only the brand's logo (seen by eye).
NO_PHOTO = {"B08DJQQS4K", "B08DWMY83P", "B087CPVBJF"}
MAX_MODEL_BYTES = 40_000_000      # the first use downloads it


def model_bytes(path: str) -> int:
    ask = urllib.request.Request(f"{BASE}3dmodels/original/{path}", method="HEAD")
    with urllib.request.urlopen(ask, timeout=30) as reply:
        return int(reply.headers["Content-Length"])


def fetch(name: str, work: Path) -> Path:
    path = work / name.replace("/", "_")
    if not path.exists():
        urllib.request.urlretrieve(BASE + name, path)
    return path


def rows(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def english(values) -> str | None:
    by = {v.get("language_tag", ""): v["value"] for v in values or [] if v.get("value")}
    return next((by[t] for t in ("en_US", "en_GB", "en_IN", "en_CA", "en_AU") if t in by), None)


def tidy(name: str) -> str:
    name = BRAND.sub("", re.sub(r"\s+", " ", name)).strip()
    name = re.split(r",\s*\d+(?:\.\d+)?\s*(?:\"|''|inch|in\b|cm|x)", name, flags=re.I)[0]
    head, *rest = [s.strip() for s in re.split(r",\s+", name)]
    if rest and len(head.split()) < 4:
        head += f", {rest[0]}"
    words = head.split()
    while len(" ".join(words)) > 58:
        words.pop()
    while words and words[-1].lower() in ("with", "and", "for", "in", "of", "by", "-", "–", "&"):
        words.pop()
    return " ".join(words).rstrip(" ,-–")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--ratings", type=Path)
    ap.add_argument("--per-kind", type=int, default=36)
    ap.add_argument("--min-rating", type=float, default=4.0)
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--ids", type=Path, help="also write every candidate's item id here")
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    ratings = json.loads(args.ratings.read_text()) if args.ratings else {}
    models = {r["3dmodel_id"]: r for r in rows(fetch("3dmodels/metadata/3dmodels.csv.gz", args.work))}
    images = {r["image_id"]: r["path"] for r in rows(fetch("images/metadata/images.csv.gz", args.work))}

    found: dict[str, dict] = {}
    for part in "0123456789abcdef":
        with gzip.open(fetch(f"listings/metadata/listings_{part}.json.gz", args.work), "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                kind = (d.get("product_type") or [{}])[0].get("value")
                m, photo = models.get(d.get("3dmodel_id")), images.get(d.get("main_image_id"))
                name = english(d.get("item_name"))
                if kind not in KINDS or not (m and photo and name) or d["item_id"] in found or d["item_id"] in NO_PHOTO \
                        or SKIP.search(name):
                    continue
                shape = KINDS[kind] or guess_shape(name)
                if shape not in SANE:
                    continue
                w, h, dep = (float(m[f"extent_{a}"]) for a in "xyz")
                if not all(lo <= v <= hi for v, (lo, hi) in zip((w, dep, h), SANE[shape])):
                    continue
                if int(m["faces"]) > 120_000:
                    continue
                stars = ratings.get(d["item_id"])
                found[d["item_id"]] = {
                    "id": d["item_id"], "name": tidy(name), "shape": shape, "group": "stool" if re.search(r"ottoman|footstool|\bpouf", name, re.I) else GROUP.get(kind, shape),
                    "size": [round(v, 3) for v in (w, dep, h)], "photo": photo, "model": m["path"],
                    "shop": d["domain_name"], "rating": stars[0] if stars else None,
                    "ratings": stars[1] if stars else None}
    if args.ids:
        args.ids.write_text("\n".join(sorted(found)))

    def score(p):   # few ratings count for less: pull towards an average of 4.0
        return (p["rating"] * p["ratings"] + 4.0 * 50) / (p["ratings"] + 50) if p["rating"] else 0

    # A kind with few well-known pieces also takes ones with fewer ratings; the
    # score above keeps those last, and the app shows the number.
    known = Counter(p["group"] for p in found.values() if (p["ratings"] or 0) >= args.min_count
                    and p["rating"] >= args.min_rating)
    chosen, per, looks, names, twins = [], {}, set(), set(), Counter()
    for p in sorted(found.values(), key=lambda p: (-score(p), -(p["ratings"] or 0), p["id"])):
        enough = args.min_count if known[p["group"]] >= 12 else 5
        if ratings and (not p["rating"] or p["rating"] < args.min_rating or p["ratings"] < enough):
            continue
        # One of each design: colour variants share a name's start and a size.
        look = (" ".join(p["name"].lower().split()[:3]), tuple(round(v, 1) for v in p["size"]))
        if p["group"] != "rug" and p["name"] in names:
            continue
        if look in looks or per.get(p["group"], 0) >= args.per_kind:
            continue
        # Colours of one product share its ratings: two of them are enough.
        twin = (p["group"], p["rating"], p["ratings"])
        if ratings and twins[twin] >= 2 or model_bytes(p["model"]) > MAX_MODEL_BYTES:
            continue
        twins[twin] += 1
        looks.add(look)
        names.add(p["name"])
        per[p["group"]] = per.get(p["group"], 0) + 1
        chosen.append(p)
    out = ROOT / "app/design/catalogue.json"
    body = ",\n".join(json.dumps(p, ensure_ascii=False) for p in chosen)
    out.write_text('{"source": "Amazon Berkeley Objects (c) Amazon.com, CC BY 4.0",\n'
                   f'"base": "{BASE}",\n"rated": {json.dumps(bool(ratings))},\n"products": [\n{body}\n]}}\n', "utf-8")
    print(f"{len(found)} candidates, kept {len(chosen)}: {per}; {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
