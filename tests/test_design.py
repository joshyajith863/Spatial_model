"""Furnishing: products, product links, and what is placed in a plan."""

import http.server
import io
import json
import threading

import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image
from shapely.geometry import Polygon

from app.api.blueprints import BLUEPRINTS
from app.design import layout, links, products
from app.design.layout import Design, Item
from app.main import app
from app.models import Cabinet, NormalizedFloorplan

client = TestClient(app)


def P(x, y):
    return {"x": x, "y": y}


def rect(x0, y0, x1, y1):
    return [P(x0, y0), P(x1, y0), P(x1, y1), P(x0, y1)]


def plan():
    """Two rooms, 4 x 4 m each between wall centres, a door between them, a window left."""
    walls = [((0, 0), (8, 0)), ((8, 0), (8, 4)), ((8, 4), (0, 4)), ((0, 4), (0, 0)), ((4, 0), (4, 4))]
    return NormalizedFloorplan(
        source_format="png", bounds=(0, 0, 8, 4),
        walls=[{"start": P(*a), "end": P(*b), "thickness_m": 0.2} for a, b in walls],
        rooms=[{"id": "room_0", "label": "living room", "polygon": rect(0.1, 0.1, 3.9, 3.9), "area_m2": 14.4},
               {"id": "room_1", "label": "bedroom", "polygon": rect(4.1, 0.1, 7.9, 3.9), "area_m2": 14.4}],
        openings=[{"kind": "door", "start": P(4, 1.5), "end": P(4, 2.4), "width_m": 0.9, "wall_index": 4},
                  {"kind": "window", "start": P(0, 1), "end": P(0, 3), "width_m": 2, "wall_index": 3}])


@pytest.fixture(autouse=True)
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(products, "ROOT", tmp_path / "products")


@pytest.fixture
def house():
    BLUEPRINTS["design-test"] = {"filename": "x", "status": "draft_ready", "floorplan": plan()}
    yield "design-test"
    BLUEPRINTS.pop("design-test")


def photo(colour=(180, 60, 40), size=(200, 100), fmt="PNG"):
    out = io.BytesIO()
    Image.new("RGB", size, colour).save(out, fmt)
    return out.getvalue()


def glb(extents):
    return trimesh.creation.box(extents=extents).export(file_type="glb")


def upload(data, name, **form):
    return client.post("/api/design/products", files={"file": (name, data)}, data=form)


def test_photo_becomes_a_surface_at_its_real_size():
    r = upload(photo(), "terracotta_floor-tile.png", width_m=0.6)
    assert r.status_code == 200, r.text
    p = r.json()
    assert (p["kind"], p["width_m"], p["height_m"]) == ("surface", 0.6, 0.3)  # keeps the photo's shape
    assert p["name"] == "terracotta floor tile" and p["size_source"] == "person"
    f = client.get(f"/api/design/products/{p['id']}/file")
    assert f.headers["content-type"] == "image/jpeg" and f.headers["x-content-type-options"] == "nosniff"


def test_furniture_photo_gets_a_typical_size_until_corrected():
    p = upload(photo(), "oak dining table.jpg").json()
    assert (p["kind"], p["shape"], p["size_source"]) == ("furniture", "table", "typical")
    p = client.patch(f"/api/design/products/{p['id']}", json={"width_m": 2.2}).json()
    assert p["width_m"] == 2.2 and p["size_source"] == "person"
    assert client.delete(f"/api/design/products/{p['id']}").status_code == 200
    assert p["id"] not in {x["id"] for x in client.get("/api/design/products").json()}


def test_glb_is_measured_and_centimetre_files_are_noticed():
    p = upload(glb((2.0, 0.8, 0.9)), "sofa.glb").json()
    assert (p["width_m"], p["height_m"], p["depth_m"]) == pytest.approx((2.0, 0.8, 0.9))
    p = upload(glb((200, 80, 90)), "sofa.glb").json()
    assert p["width_m"] == pytest.approx(2.0)


def test_bad_files_are_refused_in_plain_words():
    assert "not a photo" in upload(b"<svg onload=alert(1)>", "x.png").json()["detail"]
    assert "GLB" in upload(b"glTF" + b"\0" * 30, "x.glb").json()["detail"]
    doc = json.dumps({"asset": {"version": "2.0"}, "images": [{"uri": "http://10.0.0.1/x.png"}]}).encode()
    doc += b" " * (-len(doc) % 4)
    linked = b"glTF" + (2).to_bytes(4, "little") + (20 + len(doc)).to_bytes(4, "little") + \
        len(doc).to_bytes(4, "little") + b"JSON" + doc
    assert "points to other files" in upload(linked, "x.glb").json()["detail"]


def test_starter_products_cannot_be_changed_and_ids_cannot_leave_the_folder():
    assert client.delete("/api/design/products/basic-sofa").status_code == 409
    for bad in ("..", "..%2F..%2Fuploads", "nope"):
        assert client.get(f"/api/design/products/{bad}/file").status_code == 404


@pytest.mark.parametrize("url", ["http://127.0.0.1/", "http://localhost/", "http://[::1]/", "http://10.1.2.3/",
                                 "http://169.254.169.254/latest/meta-data", "http://192.168.1.1/", "http://0.0.0.0/",
                                 "http://[::ffff:127.0.0.1]/", "http://[64:ff9b::7f00:1]/", "http://2130706433/",
                                 "file:///etc/passwd", "ftp://example.com/x", "http://user@example.com/",
                                 "http://example.com:8080/", "nonsense"])
def test_links_into_the_home_network_are_not_opened(url):
    r = client.post("/api/design/products/from-link", json={"url": url})
    assert r.status_code == 422
    assert not r.json()["detail"].startswith("Could not open")


PAGE = """<html><head><title>Shop</title><meta property="og:image" content="/wrong.png">
<script type="application/ld+json">{"@context":"https://schema.org","@graph":[{"@type":"Product",
"name":"Nordic Oak Dining Table","image":["/table.png"],"description":"Solid oak. 180 x 90 x 75 cm.",
"offers":{"@type":"Offer","price":"499.00","priceCurrency":"EUR"}}]}</script></head></html>"""


@pytest.fixture
def shop(monkeypatch):
    class Shop(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            routes = {"/table": (200, "text/html", PAGE.encode()), "/table.png": (200, "image/png", photo()),
                      "/closed": (403, "text/html", b"no"), "/bare": (200, "text/html", b"<title>x</title>"),
                      "/inside": (302, "text/html", b"")}
            code, kind, body = routes[self.path]
            assert self.headers["Host"] == "shop.example"
            self.send_response(code)
            self.send_header("Content-Type", kind)
            if code == 302:
                self.send_header("Location", "http://192.168.0.1/admin")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    import httpx

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Shop)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    real = links.public_address
    monkeypatch.setattr(links, "public_address",
                        lambda host, port: "127.0.0.1" if host == "shop.example" else real(host, port))
    # The fence only allows port 80; send that to the test server's port.
    stream = httpx.Client.stream
    monkeypatch.setattr(httpx.Client, "stream", lambda self, m, url, **k: stream(
        self, m, url.replace("127.0.0.1:80/", f"127.0.0.1:{server.server_port}/"), **k))
    yield "http://shop.example"
    server.shutdown()


def test_product_page_gives_photo_name_price_and_size(shop):
    r = client.post("/api/design/products/from-link", json={"url": f"{shop}/table"})
    assert r.status_code == 200, r.text
    p = r.json()
    assert (p["name"], p["shape"], p["price"]) == ("Nordic Oak Dining Table", "table", "499.00 EUR")
    assert (p["width_m"], p["depth_m"], p["height_m"], p["size_source"]) == (1.8, 0.9, 0.75, "page")


def test_pages_that_refuse_or_redirect_inside_say_what_to_do(shop):
    def ask(path):
        return client.post("/api/design/products/from-link", json={"url": shop + path}).json()["detail"]
    assert "does not let programs" in ask("/closed") and "upload" in ask("/closed")
    assert "No product photo" in ask("/bare")
    assert "private network" in ask("/inside")


@pytest.mark.parametrize("text, flat, size", [
    ("Tile 60x60 cm", True, {"width_m": 0.6, "height_m": 0.6}),
    ("Tegel 300 × 600 mm matt", True, {"width_m": 0.3, "height_m": 0.6}),
    ('Rug 5\' or 48" x 72"', True, {"width_m": 1.2192, "height_m": 1.8288}),
    ("Sofa 210,5 x 95 x 83 cm", False, {"width_m": 2.105, "depth_m": 0.95, "height_m": 0.83}),
    ("Pack of 4 x 2", False, {}),
])
def test_sizes_in_text(text, flat, size):
    assert links.size_in(text, flat) == pytest.approx(size)


def test_rooms_reach_the_wall_faces_and_walls_leave_openings_out():
    fp = plan()
    fp.rooms[0].polygon = [type(fp.walls[0].start)(**p) for p in
                           [P(0.1, 0.1), P(3.9, 0.1), P(3.9, 1.4), P(3, 1.4), P(3, 2.5), P(3.9, 2.5), P(3.9, 3.9), P(0.1, 3.9)]]
    shape = layout.room_shapes(fp)["room_0"]          # a door swing was cut out of it
    assert shape.area == pytest.approx(3.8 * 3.8, abs=0.1)
    faces = layout.wall_faces(fp, shape)
    m2 = sum(((f[2] - f[0]) ** 2 + (f[3] - f[1]) ** 2) ** 0.5 * ((f[5] or 2.7) - f[4]) for f in faces)
    o = layout.MeshOptions()
    holes = 0.9 * o.door_height_m + 2 * (o.window_head_m - o.window_sill_m)
    assert m2 == pytest.approx(4 * 3.8 * 2.7 - holes, abs=0.35)


def test_open_plan_rooms_have_no_wallpaper_across_the_opening():
    fp = plan()
    fp.walls, fp.openings = fp.walls[:4], []
    fp.rooms[0].polygon[1].x = fp.rooms[0].polygon[2].x = 4.1
    shapes = layout.room_shapes(fp)
    assert shapes["room_0"].intersection(shapes["room_1"]).area < 0.01
    assert not any(3.5 < f[0] < 4.5 and 3.5 < f[2] < 4.5 for f in layout.wall_faces(fp, shapes["room_0"]))


def test_floor_no_room_claimed_goes_to_its_neighbour():
    fp = plan()
    fp.walls, fp.openings = fp.walls[:4], []               # one space, two rooms
    fp.rooms[0].polygon[1].x = fp.rooms[0].polygon[2].x = 4.1
    corner = type(fp.walls[0].start)
    fp.rooms[1].polygon = [corner(**p) for p in
                           [P(4.1, 0.1), P(6, 0.1), P(6, 2), P(7.9, 2), P(7.9, 3.9), P(4.1, 3.9)]]
    assert list(layout.room_shapes(fp)) == ["room_0", "room_1"]
    assert layout.room_shapes(fp)["room_1"].area == pytest.approx(3.8 * 3.8, abs=0.15)


def test_check_says_what_does_not_fit():
    fp, known = plan(), products.BUILTIN
    def notes(*items):
        return layout.check(fp, Design(items=[Item(id=f"i{n}", product=f"basic-{p}", x=x, y=y, rotation_deg=r)
                                              for n, (p, x, y, r) in enumerate(items)]), known)
    assert notes(("sofa", 2, 3.44, 0)) == {}                      # flat against the wall
    assert notes(("sofa", 0.8, 2, 0))["i0"] == ["goes through a wall"]
    assert notes(("table", 3.4, 2, 90))["i0"] == ["blocks a door"]
    assert notes(("sofa", 2, 2, 0), ("table", 2, 2.2, 0))["i0"] == ["overlaps the Table"]
    assert notes(("table", 2, 2, 0), ("chair", 2, 1.5, 0), ("rug", 2, 2, 0)) == {}  # tucked in, on a rug


def test_place_save_and_check_through_the_api(house):
    design = {"surfaces": [{"target": "floor", "product": "basic-rug"}], "items": []}
    for n, product in enumerate(["sofa", "table", "cabinet", "picture", "rug", "lamp"]):
        spot = client.post(f"/api/design/blueprint/{house}/place",
                           json={"product": f"basic-{product}", "room": "room_0"}).json()
        design["items"].append({**spot, "id": f"i{n}"})
        view = client.put(f"/api/design/blueprint/{house}", json=design).json()
        assert view["notes"] == {}, product
    sofa = design["items"][0]
    assert sofa["y"] in (pytest.approx(3.44, abs=0.03), pytest.approx(0.56, abs=0.03)) or \
        sofa["x"] == pytest.approx(0.56, abs=0.03)                 # its back is on a wall
    view = client.get(f"/api/design/blueprint/{house}").json()
    assert len(view["design"]["items"]) == 6 and len(view["rooms"]) == 2


def test_chairs_go_round_the_table_and_face_it(house):
    url = f"/api/design/blueprint/{house}"
    items = [{"id": "t", "product": "basic-table", "x": 2, "y": 2}]
    for n in range(4):
        client.put(url, json={"items": items})
        spot = client.post(f"{url}/place", json={"product": "basic-chair", "room": "room_0"}).json()
        items.append({**spot, "id": f"c{n}"})
    assert client.put(url, json={"items": items}).json()["notes"] == {}
    for chair in items[1:]:                              # 0 faces down the page, 180 up
        assert chair["rotation_deg"] == (0 if chair["y"] > 2 else 180)
        assert abs(chair["y"] - 2) > 0.45


def test_design_refuses_unknown_products_and_forgets_deleted_ones(house):
    url = f"/api/design/blueprint/{house}"
    item = {"id": "a", "product": "f" * 32, "x": 1, "y": 1}
    assert client.put(url, json={"items": [item]}).status_code == 422
    p = upload(photo(), "chair.png").json()
    assert client.put(url, json={"items": [{**item, "product": p["id"]}]}).status_code == 200
    client.delete(f"/api/design/products/{p['id']}")
    assert client.get(url).json()["design"]["items"] == []


def test_calibrating_moves_the_furniture_with_the_plan(house):
    BLUEPRINTS[house]["floorplan"].pixels_per_meter = 100
    client.put(f"/api/design/blueprint/{house}", json={"items": [{"id": "a", "product": "basic-table", "x": 2, "y": 1}]})
    assert client.post(f"/api/blueprints/{house}/calibrate", json={"pixels_per_meter": 50}).status_code == 200
    item = client.get(f"/api/design/blueprint/{house}").json()["design"]["items"][0]
    assert (item["x"], item["y"]) == (4, 2)


# --- built-in wardrobes and pictures ------------------------------------------------

def with_wardrobe():
    """A built-in wardrobe along most of the living room's top wall."""
    fp = plan()
    fp.cabinets = [Cabinet(polygon=rect(0.1, 3.3, 3.0, 3.9), width_m=2.9, depth_m=0.6)]
    return fp


def test_nothing_is_put_inside_a_built_in_wardrobe():
    fp = with_wardrobe()
    wardrobe = Polygon([(0.1, 3.3), (3.0, 3.3), (3.0, 3.9), (0.1, 3.9)])
    for shape in ("picture", "sofa", "cabinet", "lamp", "table"):
        product = products.BUILTIN[f"basic-{shape}"]
        spot = layout.suggest_place(fp, Design(), products.BUILTIN, product, "room_0")
        assert layout.footprint(spot, product).intersection(wardrobe).area < 1e-6, shape


def test_the_free_wall_leaves_out_wardrobes_and_openings():
    fp = with_wardrobe()
    free = layout.free_walls(fp, layout.room_shapes(fp)["room_0"])
    top = [f for f in free if f[1] == f[3] == 3.9]
    assert len(top) == 1 and sorted((top[0][0], top[0][2])) == [pytest.approx(3.0, abs=0.05), pytest.approx(3.9, abs=0.01)]
    assert not [f for f in free if f[0] == f[2] == 0.1 and max(f[1], f[3]) > 3.31]    # nor beside it
    assert any(f[0] == f[2] == pytest.approx(0.1, abs=0.02) and f[4:] == [0, 0.9] for f in free)       # below the window


def test_a_picture_nobody_can_see_is_said():
    fp, known = with_wardrobe(), products.BUILTIN
    def note(x, y, turn=0, *more):
        items = [Item(id="p", product="basic-picture", x=x, y=y, z_m=1.2, rotation_deg=turn), *more]
        return layout.check(fp, Design(items=items), known).get("p", [])
    assert note(2, 0.13, 180) == []                                           # on the free bottom wall
    assert note(2, 3.88) == ["is inside a built-in wardrobe"]
    assert note(2, 0.0, 180) == ["is inside a wall"]
    tall = Item(id="c", product="basic-cabinet", x=2, y=0.41, rotation_deg=180)
    assert note(2, 0.13, 180, tall) == ["is hidden behind the Wardrobe"]


def test_furniture_standing_in_a_built_in_wardrobe_is_said():
    notes = layout.check(with_wardrobe(), Design(items=[Item(id="s", product="basic-sofa", x=1.5, y=3.3)]), products.BUILTIN)
    assert "stands in a built-in wardrobe" in notes["s"]


def test_a_picture_pushed_to_the_wall_takes_the_nearest_free_one():
    fp, picture = with_wardrobe(), products.BUILTIN["basic-picture"]
    spot = layout.against_wall(fp, Design(), products.BUILTIN, picture, "room_0",
                               Item(id="p", product="basic-picture", x=1.5, y=3.6, z_m=1.2))
    assert layout.check(fp, Design(items=[spot]), products.BUILTIN) == {}
    assert spot.y < 3.0 or spot.x > 3.0


def test_the_viewer_is_given_the_free_walls(house):
    BLUEPRINTS[house]["floorplan"] = with_wardrobe()
    room = client.get(f"/api/design/blueprint/{house}").json()["rooms"][0]
    top = lambda faces: max(abs(f[2] - f[0]) for f in faces if f[1] == f[3] == 3.9)  # noqa: E731
    assert top(room["walls"]) == pytest.approx(3.8) and top(room["free"]) < 1      # wallpaper goes on behind it


def test_a_picture_keeps_clear_of_the_door_frame():
    fp, picture = plan(), products.BUILTIN["basic-picture"]
    spot = layout.hang(fp, picture, Item(id="p", product=picture.id, x=3.9, y=2.6, z_m=1.2))
    assert spot.x > 3.8 and spot.y - picture.width_m / 2 >= 2.4 + 0.07
