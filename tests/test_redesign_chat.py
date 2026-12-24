"""Redesigning the house from the chat: ask, look, use, undo."""
import json

import pytest
from fastapi.testclient import TestClient

from app.api.blueprints import BLUEPRINTS
from app.llm import client as llm
from app.main import app

client = TestClient(app)


@pytest.fixture
def plan():
    return client.post("/api/blueprints/example").json()["id"]


def ask(plan, text, **more):
    r = client.post(f"/api/voice/{plan}/ask", json={"text": text, **more})
    assert r.status_code == 200, r.text
    return r.json()


def rooms(plan):
    return {r.label: r.area_m2 for r in BLUEPRINTS[plan]["floorplan"].rooms}


@pytest.mark.parametrize("text", ["make the kitchen bigger", "/redesign a bigger kitchen", "\\redesign bigger kitchen",
                                  "I'd like a bigger kitchen please", "Could you make the kitchen bigger?"])
def test_a_wish_gives_versions_and_changes_nothing_yet(plan, text):
    before = rooms(plan)
    a = ask(plan, text)
    assert a["intent"] == "redesign" and not a["changed"]
    found = a["result"]["versions"]
    assert 1 <= len(found) <= 3 and found[0]["floorplan"]["rooms"] and found[0]["title"] and found[0]["changes"]
    assert "Kitchen takes from the living room" in a["reply"] and "use version 1" in a["reply"].lower()
    assert rooms(plan) == before


def test_using_a_version_changes_the_plan_and_undo_brings_it_back(plan):
    before = rooms(plan)
    ask(plan, "a second bathroom")
    a = ask(plan, "use version 2")
    assert a["changed"] and {"type": "reload"} in a["actions"]
    assert "Bathroom 2" in rooms(plan)
    assert BLUEPRINTS[plan]["floorplan"].corrections[-1].text == "redesign: a second bathroom"
    assert client.get(f"/api/mesh/{plan}/glb").status_code in (200, 404)
    assert client.get(f"/api/blueprints/{plan}/glb").status_code == 200
    assert ask(plan, "how big is bathroom 2")["intent"] == "room_info" or "Bathroom 2" in rooms(plan)
    assert ask(plan, "undo")["changed"]
    assert rooms(plan) == before


def test_a_version_is_only_good_for_the_plan_it_was_made_from(plan):
    ask(plan, "a second bathroom")
    ask(plan, "room 5 is the library")
    a = ask(plan, "use version 1")
    assert not a["changed"] and "changed since" in a["reply"]


def test_using_a_version_that_is_not_there(plan):
    assert "Ask for" in ask(plan, "use version 1")["reply"]
    ask(plan, "turn the office into a bedroom")
    assert "only version 1" in ask(plan, "use version 7")["reply"].lower()


def test_redesign_without_a_wish_asks_for_one(plan):
    a = ask(plan, "/redesign")
    assert a["intent"] == "redesign" and "bigger kitchen" in a["reply"] and a["result"] is None


def test_words_it_cannot_read_are_said_when_no_model_runs(plan):
    a = ask(plan, "redesign the house so that dragons can land")
    assert a["intent"] == "redesign" and "did not understand" in a["reply"].lower()


def test_the_model_helps_with_free_wording(plan):
    def model(system, prompt):
        if "what someone wants changed" in system:
            return json.dumps({"wishes": [{"do": "add", "kind": "Bedroom"}]})
        return json.dumps({"intent": "redesign"})
    llm.set_client(model)
    try:
        a = ask(plan, "my mother is moving in with us")
        assert a["intent"] == "redesign" and a["understood_by"] == "llm" and "a new bedroom" in a["reply"]
    finally:
        llm.set_client(None)


def test_other_commands_still_go_where_they_went(plan):
    assert ask(plan, "how big is the kitchen")["intent"] != "redesign"
    assert ask(plan, "room 3 is the sauna")["intent"] == "correction"
    assert ask(plan, "swap the sofa")["intent"] != "redesign"
    assert ask(plan, "estimate")["intent"] == "cost"
    assert ask(plan, "show me sofas")["intent"] == "furnish"


def test_furniture_now_in_the_way_is_said(plan):
    from app.design.layout import Item
    from app.voice.furnish import current
    ask(plan, "put a sofa in the living room")
    design = current(BLUEPRINTS[plan])
    assert design.items
    found = ask(plan, "make the kitchen bigger")["result"]["versions"][0]["floorplan"]
    x = min(p["x"] for r in found["rooms"] if r["label"] == "Kitchen" for p in r["polygon"])
    item = design.items[0]
    BLUEPRINTS[plan]["design"] = design.model_copy(update={"items": [Item(**{**item.model_dump(), "x": x - 0.1, "y": 4.0, "rotation_deg": 90})]})
    assert "in the way" in ask(plan, "use version 1")["reply"]


def test_the_same_over_http(plan):
    r = client.post(f"/api/blueprints/{plan}/redesign", json={"text": "a second bathroom"}).json()
    assert r["versions"] and r["reply"]
    done = client.post(f"/api/blueprints/{plan}/redesign/1/use")
    assert done.status_code == 200 and len(done.json()["floorplan"]["rooms"]) >= 6
    assert client.post(f"/api/blueprints/{plan}/redesign/1/use").status_code == 409
    assert client.post("/api/blueprints/nope/redesign", json={"text": "x"}).status_code == 404
    assert client.post(f"/api/blueprints/{plan}/redesign", json={"text": "add a garage"}).status_code == 422


def test_extra_walls_show_in_the_cost(plan):
    v = ask(plan, "a second bathroom")["result"]["versions"][0]
    assert any("₹" in c and "more" in c for c in v["changes"])


def test_reading_only_mode_changes_nothing(plan):
    ask(plan, "a second bathroom")
    assert not ask(plan, "use version 1", allow_edits=False)["changed"]
