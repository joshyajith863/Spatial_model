"""The product library: furniture and surface materials a person collects.

A product is a photo or a 3D file (GLB) plus its real size. Photos of tiles,
wood or wallpaper repeat across a surface at that size. Furniture with a GLB
is shown as it is; furniture with only a photo is a simple stand-in of the
right size, in the photo's colour (with the photo itself on cabinet fronts,
rugs and pictures).

Files live in data/products, so the library survives a restart. Photos are
decoded and written again as JPEG/PNG, never stored as they came.
"""

from __future__ import annotations

import io
import json
import re
import struct
import threading
import uuid
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

ROOT = Path("data/products")
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_GLB_BYTES = 60 * 1024 * 1024
MAX_SIDE_PX = 1024

Kind = Literal["surface", "furniture"]
Shape = Literal["table", "chair", "sofa", "bed", "cabinet", "rug", "picture", "lamp", "plant", "box"]

# Typical sizes, metres (width, depth, height), until a person gives the real one.
DEFAULT_SIZE: dict[str, tuple[float, float, float]] = {
    "table": (1.6, 0.9, 0.75), "chair": (0.45, 0.52, 0.9), "sofa": (2.0, 0.9, 0.85),
    "bed": (1.6, 2.05, 0.95), "cabinet": (1.0, 0.6, 2.0), "rug": (2.0, 1.4, 0.01),
    "picture": (0.8, 0.03, 0.6), "lamp": (0.4, 0.4, 1.5), "plant": (0.5, 0.5, 1.2),
    "box": (0.6, 0.6, 0.6),
}
SHAPE_WORDS = [  # first match wins
    ("rug", r"\brugs?\b|carpet|doormat"), ("sofa", r"sofa|couch|loveseat|settee|sectional"),
    ("bed", r"\bbeds?\b|mattress"), ("lamp", r"\blamps?\b|lighting|lantern"),
    ("picture", r"picture|painting|poster|\btv\b|television|mirror|wall art|canvas"),
    ("plant", r"\bplants?\b|\bfern\b|\bpalm\b"),
    ("cabinet", r"cabinet|wardrobe|cupboard|bookcase|bookshel|\bshel(f|ves|ving)|dresser|sideboard|"
                r"chest of drawers|fridge|refrigerator|almirah|closet"),
    ("chair", r"chair|stool|\bbench"), ("table", r"table|\bdesk"),
]
SURFACE_WORDS = r"\btiles?\b|tiling|flooring|laminate|parquet|vinyl|wallpaper|shingle|cladding|" \
                r"marble|granite|plywood|\bpaint\b|roofing|terracotta|\bplanks?\b"


class ProductError(ValueError):
    """A file or a page that cannot become a product; the text is for people."""


class Product(BaseModel):
    id: str
    name: str
    kind: Kind
    shape: Shape = "box"               # furniture: which stand-in, and how it sits
    width_m: float = Field(gt=0, le=30)
    depth_m: float = Field(default=0.01, gt=0, le=30)
    height_m: float = Field(gt=0, le=30)  # surface: width x height is what one photo covers
    color: str = "#b0a698"
    file: Literal["image", "model"] | None = None
    size_source: Literal["person", "page", "model", "typical"] = "typical"
    source_url: str | None = None
    price: str | None = None
    photo_url: str | None = None       # a picture elsewhere, for products that are a 3D file
    rating: float | None = None        # stars out of 5, and how many people gave them
    ratings: int | None = None
    builtin: bool = False


def _basic(shape: str, name: str, color: str, size=None) -> Product:
    w, d, h = size or DEFAULT_SIZE[shape]
    return Product(id=f"basic-{shape}", name=name, kind="furniture", shape=shape, width_m=w,
                   depth_m=d, height_m=h, color=color, builtin=True)


# Something to place before any shop is visited.
BUILTIN = {p.id: p for p in [
    _basic("sofa", "Sofa", "#7c8a94"), _basic("table", "Table", "#a9794a"),
    _basic("chair", "Chair", "#8a5a35"), _basic("bed", "Double bed", "#8d7b6a"),
    _basic("cabinet", "Wardrobe", "#cbbfa9"), _basic("rug", "Rug", "#a5534a"),
    _basic("lamp", "Floor lamp", "#e8d9b5"), _basic("plant", "Plant", "#4d7a3e"),
    _basic("picture", "Picture", "#5b7f9d"),
]}

_lock = threading.Lock()


def _dir(product_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", product_id):
        raise KeyError(product_id)
    return ROOT / product_id


FITTED = "fitted-"      # a wardrobe of the plan, its size in mm: fitted-2900x600x2100


def fitted_id(width_m: float, depth_m: float, height_m: float) -> str:
    return FITTED + "x".join(str(round(v * 1000)) for v in (width_m, depth_m, height_m))


def _fitted(product_id: str) -> Product:
    size = re.fullmatch(FITTED + r"(\d{2,5})x(\d{2,5})x(\d{2,5})", product_id)
    if not size or not all(10 <= int(v) <= 30_000 for v in size.groups()):
        raise KeyError(product_id)
    w, d, h = (int(v) / 1000 for v in size.groups())
    return Product(id=product_id, name="Built-in wardrobe", kind="furniture", shape="cabinet",
                   width_m=w, depth_m=d, height_m=h, color="#e3cfae", builtin=True)


def get(product_id: str) -> Product:
    if product_id.startswith(FITTED):
        return _fitted(product_id)
    if product_id in BUILTIN:
        return BUILTIN[product_id]
    path = _dir(product_id) / "product.json"
    if not path.is_file():
        raise KeyError(product_id)
    return Product.model_validate_json(path.read_text("utf-8"))


def listing() -> list[Product]:
    mine = []
    if ROOT.is_dir():
        for path in sorted(ROOT.glob("*/product.json"), key=lambda p: -p.parent.stat().st_ctime):
            try:
                mine.append(Product.model_validate_json(path.read_text("utf-8")))
            except ValueError:
                continue
    return mine + list(BUILTIN.values())


def file_of(product_id: str) -> tuple[Path, str]:
    product = get(product_id)
    for name, mime in (("photo.jpg", "image/jpeg"), ("photo.png", "image/png"),
                       ("model.glb", "model/gltf-binary")):
        if product.file and not product.builtin and (_dir(product_id) / name).is_file():
            return _dir(product_id) / name, mime
    raise KeyError(product_id)


def save(product: Product, files: dict[str, bytes] | None = None) -> Product:
    folder = _dir(product.id)
    with _lock:
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in (files or {}).items():
            (folder / name).write_bytes(data)
        (folder / "product.json").write_text(product.model_dump_json(indent=1), "utf-8")
    return product


def delete(product_id: str) -> None:
    folder = _dir(product_id)
    if not folder.is_dir():
        raise KeyError(product_id)
    with _lock:
        for path in folder.iterdir():
            path.unlink()
        folder.rmdir()


# --- reading what a person gives -----------------------------------------------

def guess_kind(text: str) -> Kind | None:
    text = text.lower()
    if guess_shape(text) is None and re.search(SURFACE_WORDS, text):
        return "surface"
    return "furniture" if guess_shape(text) else None


def guess_shape(text: str) -> str | None:
    text = text.lower()
    if re.search(r"\btiles?\b|flooring|wallpaper", text):
        return None
    return next((shape for shape, words in SHAPE_WORDS if re.search(words, text)), None)


def read_image(data: bytes) -> tuple[str, bytes, str, float]:
    """(file name, clean bytes, main colour, width / height)."""
    from PIL import Image, ImageOps

    if len(data) > MAX_IMAGE_BYTES:
        raise ProductError("That photo is over 15 MB; save a smaller copy.")
    try:
        probe = Image.open(io.BytesIO(data))
        if probe.width * probe.height > 60_000_000:
            raise ProductError("That photo has too many pixels; save a smaller copy.")
        image = ImageOps.exif_transpose(probe)
        image.load()
    except ProductError:
        raise
    except Exception as exc:  # noqa: BLE001 - Pillow raises many kinds
        raise ProductError("That file is not a photo I can read (use JPG, PNG or WebP).") from exc
    image.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX))
    rgba = image.convert("RGBA")
    px = np.asarray(rgba).reshape(-1, 4)
    solid = px[(px[:, 3] > 128) & ~(px[:, :3].min(axis=1) > 238)][:, :3]  # not the white backdrop
    main = np.median(solid if len(solid) > 0.02 * len(px) else px[:, :3], axis=0).astype(int)
    color = "#{:02x}{:02x}{:02x}".format(*main)
    out = io.BytesIO()
    if px[:, 3].min() < 250:
        rgba.save(out, "PNG")
        return "photo.png", out.getvalue(), color, rgba.width / rgba.height
    image.convert("RGB").save(out, "JPEG", quality=88)
    return "photo.jpg", out.getvalue(), color, rgba.width / rgba.height


def read_glb(data: bytes) -> tuple[float, float, float]:
    """Check a GLB is self-contained and loadable; its size in metres (w, d, h)."""
    if len(data) > MAX_GLB_BYTES:
        raise ProductError("That 3D file is over 60 MB.")
    try:
        magic, version, _ = struct.unpack("<4sII", data[:12])
        length, chunk = struct.unpack("<I4s", data[12:20])
        doc = json.loads(data[20:20 + length])
        assert magic == b"glTF" and version == 2 and chunk == b"JSON"
    except Exception as exc:  # noqa: BLE001
        raise ProductError("That is not a GLB file (glTF 2.0, one .glb file).") from exc
    linked = [x["uri"] for part in ("buffers", "images") for x in doc.get(part, [])
              if x.get("uri") and not x["uri"].startswith("data:")]
    if linked:
        raise ProductError("That GLB points to other files; export it as one self-contained .glb.")
    packed = set(doc.get("extensionsRequired", [])) & {
        "KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_texture_basisu"}
    if packed:
        raise ProductError("That GLB is compressed in a way the viewer cannot open "
                           f"({', '.join(sorted(packed))}); export it without compression.")
    import trimesh

    try:
        scene = trimesh.load(io.BytesIO(data), file_type="glb")
        x, y, z = (float(v) for v in scene.extents)
    except Exception as exc:  # noqa: BLE001
        raise ProductError("That GLB has no shape I can measure.") from exc
    biggest = max(x, y, z)
    scale = 0.001 if biggest > 300 else 0.01 if biggest > 20 else 1.0  # exported in mm or cm
    return tuple(max(v * scale, 0.005) for v in (x, z, y))


def create(data: bytes, name: str, kind: Kind | None = None, shape: str | None = None,
           size: dict | None = None, size_source: str = "person", source_url: str | None = None,
           price: str | None = None) -> Product:
    """A product from a photo or a GLB, with sizes filled in where missing."""
    if not data:
        raise ProductError("That file is empty.")
    name = re.sub(r"\s+", " ", name or "").strip()[:120] or "Product"
    size = {k: v for k, v in (size or {}).items() if v}
    product_id = uuid.uuid4().hex
    shape = shape or guess_shape(name)
    if data[:4] == b"glTF":
        w, d, h = read_glb(data)
        measured = Product(id=product_id, name=name, kind="furniture", shape=shape or "box",
                           width_m=size.get("width_m", w), depth_m=size.get("depth_m", d),
                           height_m=size.get("height_m", h), file="model",
                           size_source=size_source if size else "model", source_url=source_url, price=price)
        return save(measured, {"model.glb": data})
    file, clean, color, aspect = read_image(data)
    kind = kind or guess_kind(name) or "furniture"
    if kind == "surface":
        w = size.get("width_m") or (size["height_m"] * aspect if size.get("height_m") else 0.6)
        h = size.get("height_m") or w / aspect
        w, d, h = w, 0.01, h
    else:
        shape = shape or "box"
        w, d, h = (size.get(k) or v for k, v in
                   zip(("width_m", "depth_m", "height_m"), DEFAULT_SIZE[shape]))
        if shape == "picture" and not size.get("height_m"):
            h = w / aspect
    return save(Product(id=product_id, name=name, kind=kind, shape=shape or "box", width_m=round(w, 3),
                        depth_m=round(d, 3), height_m=round(h, 3), color=color, file="image",
                        size_source=size_source if size else "typical", source_url=source_url,
                        price=price), {file: clean})
