"""Furnish a house: a library of products, and what is placed in each plan."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.api.blueprints import BLUEPRINTS
from app.design import catalogue, layout, links, products
from app.design.layout import Design
from app.design.products import MAX_GLB_BYTES, Product, ProductError, Shape
from app.voice import furnish

router = APIRouter()


@router.get("/products", response_model=list[Product])
def list_products():
    return products.listing()


@router.post("/products", response_model=Product)
def upload_product(file: UploadFile = File(...), name: str = Form(""),
                   kind: Literal["surface", "furniture"] | None = Form(None),
                   shape: Shape | None = Form(None),
                   width_m: float | None = Form(None, gt=0, le=30),
                   depth_m: float | None = Form(None, gt=0, le=30),
                   height_m: float | None = Form(None, gt=0, le=30)):
    """Add a product from a photo (JPG, PNG, WebP) or a 3D file (GLB)."""
    data = file.file.read(MAX_GLB_BYTES + 1)
    stem = (file.filename or "").rsplit(".", 1)[0].replace("_", " ").replace("-", " ")
    try:
        return products.create(data, name or stem, kind, shape,
                               {"width_m": width_m, "depth_m": depth_m, "height_m": height_m})
    except ProductError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class LinkRequest(BaseModel):
    url: str = Field(max_length=4000)
    kind: Literal["surface", "furniture"] | None = None


@router.post("/products/from-link", response_model=Product)
def product_from_link(body: LinkRequest):
    """Add a product from a shop page, a photo link or a .glb link."""
    try:
        url, mime, data = links.fetch(body.url.strip())
        if data[:4] == b"glTF" or mime.startswith("image/"):
            stem = url.split("?")[0].rstrip("/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
            return products.create(data, stem.replace("-", " ").replace("_", " "), body.kind,
                                   source_url=url)
        if "html" not in mime:
            raise ProductError("That link is not a product page, a photo or a GLB file.")
        page = links.read_page(data.decode("utf-8", "replace"), url)
        if not page["image"]:
            raise ProductError(f"No product photo found on that page. {links.UPLOAD_HINT}")
        kind = body.kind or products.guess_kind(page["text"][:200])
        size = links.size_in(page["text"], flat=kind == "surface") | page["size"]
        _, _, photo = links.fetch(page["image"], accept="image/jpeg,image/png,image/webp")
        return products.create(photo, page["name"], kind, products.guess_shape(page["name"]), size,
                               size_source="page", source_url=url, price=page["price"])
    except ProductError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/catalogue")
def browse(text: str = "", group: str | None = None, limit: int = Query(60, ge=1, le=400)):
    """Real furniture, best rated first. `add` one to use it."""
    data = catalogue.data()
    return {"source": data["source"], "rated": data["rated"],
            "groups": [g for g in catalogue.GROUP_WORDS if any(p["group"] == g for p in data["products"])],
            "products": catalogue.search(text, group, limit)}


@router.post("/catalogue/{item_id}/add", response_model=Product)
def add_from_catalogue(item_id: str):
    """Download a catalogue piece's 3D model (once) and put it in the library."""
    try:
        return catalogue.add(item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Not in the catalogue") from exc
    except ProductError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


class ProductPatch(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=120)
    kind: Literal["surface", "furniture"] | None = None
    shape: Shape | None = None
    width_m: float | None = Field(None, gt=0, le=30)
    depth_m: float | None = Field(None, gt=0, le=30)
    height_m: float | None = Field(None, gt=0, le=30)


def _own(product_id: str) -> Product:
    try:
        product = products.get(product_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Product not found") from exc
    if product.builtin:
        raise HTTPException(status_code=409, detail="The starter products cannot be changed.")
    return product


@router.patch("/products/{product_id}", response_model=Product)
def edit_product(product_id: str, body: ProductPatch):
    product = _own(product_id)
    change = body.model_dump(exclude_none=True)
    if product.file == "model":
        change.pop("kind", None)
    if change.keys() & {"width_m", "depth_m", "height_m"}:
        change["size_source"] = "person"
    return products.save(product.model_copy(update=change))


@router.delete("/products/{product_id}")
def delete_product(product_id: str):
    _own(product_id)
    products.delete(product_id)
    return {"deleted": product_id}


@router.get("/products/{product_id}/file")
def product_file(product_id: str):
    try:
        path, mime = products.file_of(product_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="No file for that product") from exc
    return FileResponse(path, media_type=mime, headers={"X-Content-Type-Options": "nosniff"})


# --- one plan's design ------------------------------------------------------------

class RoomFaces(BaseModel):
    id: str
    label: str | None
    floor: list[list[float]]
    walls: list[list[float | None]]
    free: list[list[float | None]] = []   # where something can hang or stand: not behind a built-in wardrobe
    bare: list[list[float | None]] = []   # the same if those wardrobes were gone, for moving them


class DesignView(BaseModel):
    design: Design
    products: list[Product]             # the ones this design uses
    notes: dict[str, list[str]]         # item id -> what is wrong with its place
    rooms: list[RoomFaces] = []         # rooms out to their wall faces, for surfaces


def _plan(blueprint_id: str):
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp or bp.get("floorplan") is None:
        raise HTTPException(status_code=404, detail="Blueprint not found")
    return bp, bp["floorplan"]


def _view(bp, fp, geometry: bool) -> DesignView:
    used: dict[str, Product] = {}
    design = furnish.current(bp)
    for ref in [*design.surfaces, *design.items]:
        if ref.product not in used:
            try:
                used[ref.product] = products.get(ref.product)
            except KeyError:
                continue
    # A product deleted from the library leaves the house too.
    design = Design(surfaces=[s for s in design.surfaces if s.product in used],
                    items=[i for i in design.items if i.product in used])
    view = DesignView(design=design, products=list(used.values()), notes=layout.check(fp, design, used))
    if geometry:
        opts = layout.MeshOptions()
        label = {r.id: r.label for r in fp.rooms}
        view.rooms = [RoomFaces(id=rid, label=label[rid],
                                floor=[[round(x, 3), round(y, 3)] for x, y in shape.exterior.coords[:-1]],
                                walls=layout.wall_faces(fp, shape, opts), free=layout.free_walls(fp, shape, opts),
                                bare=layout.free_walls(layout.without(fp), shape, opts) if fp.cabinets else [])
                      for rid, shape in layout.room_shapes(fp, opts).items() if shape.geom_type == "Polygon"]
    return view


@router.get("/blueprint/{blueprint_id}", response_model=DesignView)
def get_design(blueprint_id: str):
    return _view(*_plan(blueprint_id), geometry=True)


@router.put("/blueprint/{blueprint_id}", response_model=DesignView)
def put_design(blueprint_id: str, body: Design):
    """Replace the design; the answer says which items do not fit where they are."""
    bp, fp = _plan(blueprint_id)
    for ref in {r.product for r in [*body.surfaces, *body.items]}:
        try:
            products.get(ref)
        except KeyError as exc:
            raise HTTPException(status_code=422, detail=f"Unknown product {ref}") from exc
    moved = furnish.store(bp, body)
    return _view(bp, fp, geometry=moved)      # with a wardrobe elsewhere, other walls are free


class PlaceRequest(BaseModel):
    product: str
    room: str


@router.post("/blueprint/{blueprint_id}/place", response_model=layout.Item)
def place(blueprint_id: str, body: PlaceRequest):
    """Where in the room the product fits. Nothing is saved; the viewer adds it."""
    bp, fp = _plan(blueprint_id)
    if body.room not in {r.id for r in fp.rooms if len(r.polygon) >= 3}:
        raise HTTPException(status_code=404, detail="Room not found")
    try:
        product = products.get(body.product)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Product not found") from exc
    view = _view(bp, fp, geometry=False)
    return layout.suggest_place(fp, view.design, {p.id: p for p in view.products}, product, body.room)


class AddRequest(BaseModel):
    product: str | None = None                           # a library product, or
    catalogue: str | None = None                         # a catalogue piece
    room: str | None = None
    target: Literal["floor", "wall", "roof"] | None = None  # for materials


class AddResponse(BaseModel):
    reply: str
    actions: list[dict]
    product: Product


@router.post("/blueprint/{blueprint_id}/add", response_model=AddResponse)
def add_to_plan(blueprint_id: str, body: AddRequest):
    """Put a piece in a room, or a material on its floor, walls or the roof (one click in the app)."""
    from app.voice.assistant import Context

    bp, fp = _plan(blueprint_id)
    if body.room and body.room not in {r.id for r in fp.rooms}:
        raise HTTPException(status_code=404, detail="Room not found")
    missing = ""
    try:
        product = catalogue.add(body.catalogue) if body.catalogue else products.get(body.product or "")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Product not found") from exc
    except ProductError as exc:             # as in the chat: the plain starter piece
        product, missing = products.BUILTIN[f"basic-{catalogue.shape_of(body.catalogue)}"], str(exc)
    ctx = Context(fp=fp, graph=None, here=body.room)
    if product.kind == "surface":
        if body.target is None:
            raise HTTPException(status_code=422, detail="Say where it goes: floor, wall or roof.")
        done = furnish.cover(ctx, bp, product, body.target, body.room)
    else:
        room = furnish._room(ctx, None)
        if room is None:
            raise HTTPException(status_code=409, detail="This plan has no rooms to put it in.")
        done = furnish.add_items(ctx, bp, product, room)
    if missing:
        done.reply = f"{missing} I used a plain {product.name.lower()} instead. {done.reply}"
    return AddResponse(reply=done.reply, actions=done.actions, product=product)
