"""Real furniture to choose from: app/design/catalogue.json, made by
scripts/build_catalogue.py from Amazon Berkeley Objects (CC BY 4.0).

The file holds names, sizes and where the photo and the 3D model are. The
model itself is downloaded the first time a piece is used and its pictures are
made smaller (they are often 4096 px; a room full of those needs a big
graphics card). After that it is an ordinary product in the library.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import struct
import threading
import time
from functools import lru_cache
from pathlib import Path

from app.design import products
from app.design.products import Product, ProductError

FILE = Path(__file__).with_name("catalogue.json")
TEXTURE_PX = 1024
TRIES, RETRY_WAIT_S = 3, 1.0
log = logging.getLogger(__name__)
_busy: dict[str, threading.Lock] = {}
_guard = threading.Lock()


@lru_cache(maxsize=1)
def data() -> dict:
    return json.loads(FILE.read_text("utf-8"))


def card(p: dict) -> dict:
    w, d, h = p["size"]
    return {"id": p["id"], "name": p["name"], "shape": p["shape"], "group": p["group"], "width_m": w,
            "depth_m": d, "height_m": h, "rating": p["rating"], "ratings": p["ratings"],
            "photo": f"{data()['base']}images/small/{p['photo']}",
            "url": f"https://www.{p['shop']}/dp/{p['id']}"}


def _words(text: str) -> set[str]:
    return {re.sub(r"^wooden$", "wood", re.sub(r"(?<=\w{3})s$", "", w)) for w in re.findall(r"[a-z0-9]+", text.lower())} - {
        "the", "a", "an", "some", "with", "and", "for", "of", "in"}


GROUP_WORDS = {"sofa": "sofa couch loveseat settee sectional", "chair": "chair armchair seat", "stool": "stool barstool",
               "table": "table", "desk": "desk", "bed": "bed", "rug": "rug carpet mat", "lamp": "lamp light",
               "cabinet": "cabinet wardrobe storage cupboard dresser sideboard bookcase shelf shelve shelving bookshelf",
               "mirror": "mirror", "picture": "picture art painting print poster"}


def group_of(word_text: str) -> str | None:
    words = _words(word_text)
    return next((g for g, names in GROUP_WORDS.items() if words & _words(names)), None)


def search(text: str = "", group: str | None = None, limit: int = 60) -> list[dict]:
    """Best match first; the catalogue is already in rating order, which breaks ties."""
    want, hits = _words(text), []
    for n, p in enumerate(data()["products"]):
        if group and p["group"] != group:
            continue
        have = _words(p["name"]) | _words(GROUP_WORDS[p["group"]])
        found = len(want & have)
        if want and found < max(1, len(want) - (1 if len(want) > 2 else 0)):
            continue
        hits.append((-found, n, p))
    return [card(p) for _, _, p in sorted(hits, key=lambda h: h[:2])[:limit]]


def shape_of(item_id: str) -> str:
    return next(p["shape"] for p in data()["products"] if p["id"] == item_id)


def product_id(item_id: str) -> str:
    return hashlib.md5(f"abo:{item_id}".encode()).hexdigest()  # noqa: S324 - a name, not a secret


def shrink(glb: bytes, side: int = TEXTURE_PX) -> bytes:
    """The same GLB with its pictures at most `side` pixels wide or high."""
    from PIL import Image

    length = struct.unpack("<I", glb[12:16])[0]
    doc = json.loads(glb[20:20 + length])
    blob = glb[20 + length + 8:]
    pictures = {im["bufferView"]: im for im in doc.get("images", []) if "bufferView" in im}
    out = bytearray()
    for n, view in enumerate(doc.get("bufferViews", [])):
        start = view.get("byteOffset", 0)
        part = blob[start:start + view["byteLength"]]
        if n in pictures:
            im = Image.open(io.BytesIO(part))
            if max(im.size) > side or len(part) > 400_000:
                im.thumbnail((side, side))
                buf = io.BytesIO()
                see_through = im.mode in ("RGBA", "LA") and im.getchannel("A").getextrema()[0] < 255
                if see_through:
                    im.save(buf, "PNG")
                else:
                    im.convert("RGB").save(buf, "JPEG", quality=85)
                part = buf.getvalue()
                pictures[n]["mimeType"] = "image/png" if see_through else "image/jpeg"
        out += b"\0" * (-len(out) % 4)
        view["byteOffset"], view["byteLength"] = len(out), len(part)
        out += part
    out += b"\0" * (-len(out) % 4)
    doc["buffers"] = [{"byteLength": len(out)}]
    head = json.dumps(doc, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    total = 12 + 8 + len(head) + 8 + len(out)
    return (struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(head), b"JSON") + head
            + struct.pack("<I4s", len(out), b"BIN\0") + bytes(out))


def download(url: str) -> bytes:
    """The file at `url`. A dropped connection is tried again; the message says what went wrong."""
    import ssl

    import httpx

    host = httpx.URL(url).host
    trust: ssl.SSLContext | bool = True              # the certificates that come with Python
    for left in reversed(range(TRIES)):
        try:
            reply = httpx.get(url, timeout=120, follow_redirects=True, verify=trust)
            reply.raise_for_status()
            return reply.content
        except httpx.HTTPStatusError as exc:
            code, error = exc.response.status_code, exc
            why = f"{host} answered with error {code}."
            again = code >= 500
        except httpx.HTTPError as exc:
            error, again = exc, True
            if "CERTIFICATE" in str(exc).upper():
                why = (f"The secure connection to {host} was refused (certificate). An antivirus or a "
                       "school or office network that checks web traffic often causes this.")
                again = trust is True                # once more with those the computer itself trusts
                trust = ssl.create_default_context()
            elif isinstance(exc, httpx.TimeoutException):
                why = f"The connection to {host} is too slow."
            else:
                why = (f"The computer the server runs on could not reach {host}, or the connection dropped. "
                       "Check its internet connection and firewall.")
        log.warning("catalogue download failed: %s: %s: %s", url, type(error).__name__, error)
        if not (again and left):
            raise ProductError(f"Could not download that piece. {why}") from error
        time.sleep(RETRY_WAIT_S)
    raise AssertionError("unreachable")


def add(item_id: str) -> Product:
    """The catalogue piece as a product of the library, downloaded once."""
    piece = next((p for p in data()["products"] if p["id"] == item_id), None)
    if piece is None:
        raise KeyError(item_id)
    pid = product_id(item_id)
    with _guard:
        lock = _busy.setdefault(pid, threading.Lock())
    with lock:
        try:
            return products.get(pid)
        except KeyError:
            pass
        glb = download(f"{data()['base']}3dmodels/original/{piece['model']}")
        products.read_glb(glb)
        w, d, h = piece["size"]
        info = card(piece)
        return products.save(Product(
            id=pid, name=piece["name"], kind="furniture", shape=piece["shape"], width_m=w,
            depth_m=max(d, 0.005), height_m=max(h, 0.005), file="model", size_source="model",
            source_url=info["url"], photo_url=info["photo"], rating=piece["rating"],
            ratings=piece["ratings"]), {"model.glb": shrink(glb)})
