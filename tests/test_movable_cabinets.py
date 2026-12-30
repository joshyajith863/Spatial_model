"""The built-in wardrobes of a plan are moved like furniture, and the plan follows."""

import pytest
from fastapi.testclient import TestClient
from shapely.geometry import Polygon

from app.api.blueprints import BLUEPRINTS
from app.design import products
from app.main import app
from app.mesh.builder import build_scene
from app.models import Cabinet, Point

client = TestClient(app)


def box_of(cabinet):
    return Polygon([(p.x, p.y) for p in cabinet.polygon])


@pytest.fixture
def plan(monkeypatch, tmp_path):
    monkeypatch.setattr(products, "ROOT", tmp_path / "products")
    bid = client.post("/api/blueprints/example").json()["id"]
    fp = BLUEPRINTS[bid]["floorplan"]
    room = max(fp.rooms, key=lambda r: r.area_m2)
    x0, y0 = min(p.x for p in room.polygon), min(p.y for p in room.polygon)
    x1, y1 = x0 + 2.0, y0 + 0.6                          # along the bottom wall, in the corner
    fp.cabinets = [Cabinet(polygon=[Point(x=x, y=y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))],
                           width_m=2.0, depth_m=0.6, room_id=room.id, units=4)]
    return bid


def fp_of(plan):
    return BLUEPRINTS[plan]["floorplan"]


def view(plan):
    return client.get(f"/api/design/blueprint/{plan}").json()


def ask(plan, text, **more):
    return client.post(f"/api/voice/{plan}/ask", json={"text": text, **more}).json()


def put(plan, design):
    r = client.put(f"/api/design/blueprint/{plan}", json=design)
    assert r.status_code == 200, r.text
    return r.json()


def test_a_wardrobe_of_the_plan_can_be_picked_like_furniture(plan):
    v = view(plan)
    (item,) = v["design"]["items"]
    (product,) = v["products"]
    middle = box_of(fp_of(plan).cabinets[0]).centroid
    assert (item["x"], item["y"]) == (pytest.approx(middle.x, abs=.002), pytest.approx(middle.y, abs=.002))
    assert (product["width_m"], product["depth_m"], product["height_m"]) == (2.0, 0.6, 2.1)
    assert product["shape"] == "cabinet" and item["rotation_deg"] % 360 == 180     # its back to the bottom wall
    assert v["notes"] == {}                                                        # as drawn: nothing to complain about
    assert view(plan)["design"] == v["design"]


def test_dragging_it_changes_the_plan_and_the_3d_model(plan):
    design = view(plan)["design"]
    before = box_of(fp_of(plan).cabinets[0])
    design["items"][0]["x"] += 1.0
    answer = put(plan, design)
    (cabinet,) = fp_of(plan).cabinets
    assert box_of(cabinet).centroid.x == pytest.approx(before.centroid.x + 1, abs=.002)
    assert box_of(cabinet).area == pytest.approx(before.area, rel=.01) and cabinet.units == 4
    shown = client.get(f"/api/blueprints/{plan}/floorplan").json()["cabinets"][0]["polygon"]
    assert max(p["x"] for p in shown) == pytest.approx(before.bounds[2] + 1, abs=.002)
    lo, hi = build_scene(fp_of(plan))[0].geometry["cabinets"].bounds
    assert hi[0] - lo[0] == pytest.approx(2.0, abs=.01)
    assert answer["rooms"]                             # the free walls are others now
    assert view(plan)["design"] == design and answer["design"] == design


def test_other_furniture_does_not_send_the_rooms_again(plan):
    design = view(plan)["design"]
    design["items"].append({"id": "s", "product": "basic-table", "x": 5, "y": 5})
    assert put(plan, design)["rooms"] == [] and len(fp_of(plan).cabinets) == 1


def test_in_words_and_undo(plan):
    first = box_of(fp_of(plan).cabinets[0])
    said = ask(plan, "move the cupboard right 50 cm")
    assert said["intent"] == "furnish" and said["actions"][0]["type"] == "furnish"
    assert box_of(fp_of(plan).cabinets[0]).bounds[0] == pytest.approx(first.bounds[0] + .5, abs=.002)
    ask(plan, "turn the wardrobe")
    x0, y0, x1, y1 = box_of(fp_of(plan).cabinets[0]).bounds
    assert (x1 - x0, y1 - y0) == (pytest.approx(.6, abs=.01), pytest.approx(2, abs=.01))
    ask(plan, "push the wardrobe against the wall")
    ask(plan, "the wardrobe is 1.5 m wide")
    assert fp_of(plan).cabinets[0].width_m == 1.5
    ask(plan, "remove the wardrobe")
    assert fp_of(plan).cabinets == []
    for _ in range(5):
        assert ask(plan, "undo")["reply"] == "Undone."
    assert box_of(fp_of(plan).cabinets[0]).symmetric_difference(first).area < .01


def test_to_another_room_against_a_wall_without_being_in_its_own_way(plan):
    other = next(r for r in fp_of(plan).rooms if r.label and r.id != fp_of(plan).cabinets[0].room_id and r.area_m2 > 8)
    reply = ask(plan, f"move the wardrobe to the {other.label}")["reply"]
    assert "Careful" not in reply
    assert fp_of(plan).cabinets[0].room_id == other.id
    before = box_of(fp_of(plan).cabinets[0])
    ask(plan, "push the wardrobe against the wall")
    assert box_of(fp_of(plan).cabinets[0]).symmetric_difference(before).area < .05


def test_a_badly_placed_one_is_said_once_it_was_moved(plan):
    design = view(plan)["design"]
    design["items"][0]["y"] -= 0.5
    assert "goes through a wall" in put(plan, design)["notes"][design["items"][0]["id"]]


def test_clearing_the_furniture_leaves_the_built_in_ones(plan):
    ask(plan, "put a table in the kitchen")
    assert len(view(plan)["design"]["items"]) == 2
    ask(plan, "remove all furniture")
    assert len(view(plan)["design"]["items"]) == 1 and len(fp_of(plan).cabinets) == 1


def test_a_copy_is_a_second_wardrobe_and_the_wrong_size_is_refused(plan):
    design = view(plan)["design"]
    design["items"].append({**design["items"][0], "id": "copy", "x": design["items"][0]["x"] + 2.1})
    put(plan, design)
    assert len(fp_of(plan).cabinets) == 2 and fp_of(plan).cabinets[1].id == "copy"
    for bad in ("fitted-0x60x210", "fitted-9999999x60x210", "fitted-x"):
        design["items"][0]["product"] = bad
        assert client.put(f"/api/design/blueprint/{plan}", json=design).status_code == 422


def test_it_moves_with_the_plan_when_a_wrong_edit_is_undone(plan):
    ask(plan, "move the wardrobe right 50 cm")
    at = box_of(fp_of(plan).cabinets[0]).bounds
    room = fp_of(plan).rooms[0].id
    client.post(f"/api/blueprints/{plan}/edits", json={"ops": [{"op": "set_label", "room": room, "label": "Gym"}]})
    ask(plan, "undo")
    assert box_of(fp_of(plan).cabinets[0]).bounds == pytest.approx(at)
    ask(plan, "undo")
    assert box_of(fp_of(plan).cabinets[0]).bounds[0] == pytest.approx(at[0] - .5, abs=.002)


def test_wardrobes_follow_when_the_scale_is_corrected():
    from app.cv.scale import rescale_floorplan
    from app.parsers.example import house

    fp = house()
    fp.pixels_per_meter = 50.0
    fp.cabinets = [Cabinet(polygon=[Point(x=1, y=1), Point(x=3, y=1), Point(x=3, y=1.6), Point(x=1, y=1.6)], width_m=2, depth_m=.6)]
    (cabinet,) = rescale_floorplan(fp, 100.0).cabinets
    assert box_of(cabinet).bounds == (.5, .5, 1.5, .8) and (cabinet.width_m, cabinet.depth_m) == (1, .3)
