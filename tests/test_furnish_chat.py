"""Furniture from the catalogue and in plain words; suggestions; the example house."""
import struct

import pytest
import trimesh
from fastapi.testclient import TestClient

from app.api.blueprints import BLUEPRINTS
from app.design import catalogue, products
from app.design.products import ProductError
from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def library(tmp_path, monkeypatch):
    """An empty library, and downloads that give a small box."""
    monkeypatch.setattr(products, "ROOT", tmp_path / "products")
    fetched = []

    def download(url):
        fetched.append(url)
        return trimesh.creation.box((2, 0.8, 0.9)).export(file_type="glb")
    monkeypatch.setattr(catalogue, "download", download)
    return fetched


@pytest.fixture
def plan():
    return client.post("/api/blueprints/example").json()["id"]


def ask(plan, text, **more):
    r = client.post(f"/api/voice/{plan}/ask", json={"text": text, **more})
    assert r.status_code == 200, r.text
    return r.json()


def items(plan):
    return client.get(f"/api/design/blueprint/{plan}").json()["design"]["items"]


# --- the catalogue -------------------------------------------------------------------------

def test_catalogue_is_rated_and_credited():
    data = client.get("/api/design/catalogue", params={"limit": 400}).json()
    pieces = data["products"]
    assert len(pieces) > 200 and "CC BY 4.0" in data["source"]
    assert all(p["rating"] >= 4 and p["ratings"] >= 5 and p["photo"].startswith("https://") for p in pieces)
    assert {"sofa", "chair", "table", "bed", "lamp", "rug"} <= set(data["groups"])
    sofas = client.get("/api/design/catalogue", params={"group": "sofa", "limit": 400}).json()["products"]
    assert sofas and all(p["group"] == "sofa" for p in sofas)
    assert client.get("/api/design/catalogue", params={"text": "zzzz"}).json()["products"] == []


def test_a_piece_is_downloaded_once(library):
    first = client.get("/api/design/catalogue", params={"group": "sofa"}).json()["products"][0]
    one = client.post(f"/api/design/catalogue/{first['id']}/add").json()
    two = client.post(f"/api/design/catalogue/{first['id']}/add").json()
    assert one["id"] == two["id"] and len(library) == 1 and one["rating"] == first["rating"]
    assert client.post("/api/design/catalogue/none/add").status_code == 404


def test_shrink_keeps_a_valid_model():
    glb = trimesh.creation.box((1, 1, 1)).export(file_type="glb")
    small = catalogue.shrink(glb)
    assert struct.unpack("<I", small[8:12])[0] == len(small)
    products.read_glb(small)


# --- in words ----------------------------------------------------------------------------------

def test_put_move_turn_copy_remove_and_undo(plan):
    r = ask(plan, "put a sofa in the living room")
    assert r["intent"] == "furnish" and r["actions"][0]["type"] == "furnish"
    (sofa,) = items(plan)
    ask(plan, "move it left 50 cm", picked=sofa["id"])
    assert items(plan)[0]["x"] == pytest.approx(sofa["x"] - 0.5, abs=0.001)
    ask(plan, "turn it 90 degrees", picked=sofa["id"])
    assert items(plan)[0]["rotation_deg"] == pytest.approx((sofa["rotation_deg"] + 90) % 360)
    ask(plan, "copy it", picked=sofa["id"])
    assert len(items(plan)) == 2
    ask(plan, "remove all furniture")
    assert items(plan) == []
    for left in (2, 1, 1, 1, 0):
        assert ask(plan, "undo")["reply"] == "Undone."
        assert len(items(plan)) == left


def test_undo_goes_back_through_plan_and_furniture_in_order(plan):
    ask(plan, "put a chair in the kitchen")
    ask(plan, "the office is a gym")
    ask(plan, "put a lamp in the bedroom")
    labels = lambda: [r["label"].lower() for r in client.get(f"/api/blueprints/{plan}/floorplan").json()["rooms"]]  # noqa: E731
    assert "gym" in labels() and len(items(plan)) == 2
    ask(plan, "undo")
    assert len(items(plan)) == 1 and "gym" in labels()
    ask(plan, "undo")
    assert len(items(plan)) == 1 and "gym" not in labels()
    ask(plan, "undo")
    assert items(plan) == []


def test_without_internet_a_plain_piece_is_used(plan, monkeypatch):
    def down(url):
        raise ProductError("offline")
    monkeypatch.setattr(catalogue, "download", down)
    assert "sofa" in ask(plan, "put a sofa in the living room")["reply"].lower()
    assert len(items(plan)) == 1


def test_show_me_opens_the_catalogue(plan):
    actions = ask(plan, "show me sofas")["actions"]
    assert any(a["type"] == "catalogue" and a.get("group") == "sofa" for a in actions)


def test_add_button(plan):
    bed = client.get("/api/design/catalogue", params={"group": "bed"}).json()["products"][0]["id"]
    room = next(r["id"] for r in client.get(f"/api/blueprints/{plan}/floorplan").json()["rooms"] if r["label"] == "Bedroom")
    r = client.post(f"/api/design/blueprint/{plan}/add", json={"catalogue": bed, "room": room})
    assert r.status_code == 200 and "bedroom" in r.json()["reply"].lower()
    assert client.post(f"/api/design/blueprint/{plan}/add", json={"catalogue": bed, "room": "nowhere"}).status_code == 404


# --- suggestions ----------------------------------------------------------------------------------

def test_accepting_one_doubt_keeps_the_others(plan):
    rooms = [r["id"] for r in client.get(f"/api/blueprints/{plan}/floorplan").json()["rooms"]]
    from app.models import Assumption
    fp = BLUEPRINTS[plan]["floorplan"]
    fp.assumptions = [
        Assumption(target=rooms[0], claim="a", confidence=0.6, op={"op": "set_label", "room": rooms[0], "label": "Lounge"}),
        Assumption(target="opening 1", claim="b", confidence=0.6, op={"op": "set_opening_kind", "opening": 1, "kind": "window"}),
        Assumption(target="opening 2", claim="c", confidence=0.6, op={"op": "set_opening_kind", "opening": 2, "kind": "window"}),
    ]
    r = client.post(f"/api/blueprints/{plan}/edits", json={"accept": [1]})
    assert r.status_code == 200, r.text
    left = [a["claim"] for a in client.get(f"/api/blueprints/{plan}/floorplan").json()["assumptions"]]
    assert left == ["a", "c"]


def test_a_review_that_changes_nothing_adds_no_undo_step(plan):
    client.post(f"/api/blueprints/{plan}/review")
    assert not BLUEPRINTS[plan].get("history")


# --- small things -----------------------------------------------------------------------------------

def test_download_name_is_the_plans_own():
    from app.api.blueprints import glb_disposition

    assert glb_disposition("My house 1.dxf").endswith("My%20house%201.glb")
    assert glb_disposition('a"b\nc.png').endswith("a%22b%0Ac.glb")
    assert glb_disposition("Villa No. 4").endswith("Villa%20No.%204.glb")


def test_a_window_without_a_wall_number_goes_right_through_a_thick_wall():
    from app.mesh.builder import wall_depth_at
    from app.parsers.example import house

    fp = house()
    fp.walls[0].thickness_m = 0.45
    window = next(o for o in fp.openings if o.kind == "window" and o.wall_index == 0)
    window.wall_index = None
    assert wall_depth_at(fp, window, 0.15) >= 0.45
    window.start.y = window.end.y = 0.1       # drawn off-centre
    assert wall_depth_at(fp, window, 0.15) >= 0.45 + 0.2 - 1e-6


def test_a_slanted_door_that_pokes_past_a_crossing_wall_still_builds():
    """Trimming it at the crossing wall used to leave a sliver on the far side, and the 3D model failed."""
    from app.mesh.builder import MeshOptions, _opening_cuts, build_glb
    from app.models import NormalizedFloorplan

    def p(x, y):
        return {"x": x, "y": y}
    fp = NormalizedFloorplan(
        source_format="dxf", bounds=(0, -8, 8, 0), rooms=[],
        walls=[{"start": p(0, -6.026), "end": p(0.417, -6.026), "thickness_m": 0.15},
               {"start": p(0.417, -13.664), "end": p(0.417, -6.026), "thickness_m": 0.15},
               {"start": p(0.417, -6.188), "end": p(1.483, -6.188), "thickness_m": 0.124}],
        openings=[{"kind": "door", "start": p(0.417, -6.026), "end": p(1.131, -6.126), "width_m": 0.72, "wall_index": 0}])
    cuts = _opening_cuts(fp, MeshOptions())
    assert [c[2].geom_type for c in cuts] == ["Polygon"]
    assert build_glb(fp).glb[:4] == b"glTF"


def test_the_bedroom_in_a_house_with_two(plan):
    """No quarrel about which: the empty one, and the answer says so."""
    ask(plan, "room 5 is a bedroom")
    assert "(room 3)" in ask(plan, "put a bed in the bedroom")["reply"]       # the larger
    assert "(room 5)" in ask(plan, "put a bed in the bedroom")["reply"]       # the empty one
    assert "(room 3)" in ask(plan, "put a chair in room 3")["reply"]
    assert "garage" in ask(plan, "put a chair in the garage")["reply"] and len(items(plan)) == 3


def test_a_picture_moved_in_words_stays_on_a_free_wall(plan):
    ask(plan, "put a picture in the living room")
    for way in ("left", "up", "right", "down", "left", "left"):
        r = ask(plan, f"move the picture {way} 90 cm")
        assert "Careful" not in r["reply"], r["reply"]
    before = items(plan)[0]
    assert "flat on its wall" in ask(plan, "turn the picture")["reply"]
    assert items(plan)[0] == before
