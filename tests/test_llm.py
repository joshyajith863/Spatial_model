"""LLM-assisted review and plain-language corrections.

No Ollama runs in CI, so the LLM is a fake client (app.llm.client.set_client)
that answers like a model would, including the ways a small model gets it
wrong. The rules fallback is tested with the LLM off.
"""

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("shapely")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from app.api.blueprints import BLUEPRINTS
from app.edits import EditError, apply_ops, canonical_label, resolve_room, label_type
from app.llm import client as llm
from app.main import app
from app.models import Fixture, NormalizedFloorplan, Opening, Point, Room, Stair, Wall

client = TestClient(app)


def rect(x0, y0, x1, y1):
    return [Point(x=x0, y=y0), Point(x=x1, y=y0), Point(x=x1, y=y1), Point(x=x0, y=y1)]


def _plan() -> NormalizedFloorplan:
    """Living room | hall | two small wet rooms, one with a 'stair' (a bench)."""
    walls = [
        Wall(start=Point(x=0, y=0), end=Point(x=10, y=0), thickness_m=0.2),
        Wall(start=Point(x=10, y=0), end=Point(x=10, y=6), thickness_m=0.2),
        Wall(start=Point(x=10, y=6), end=Point(x=0, y=6), thickness_m=0.2),
        Wall(start=Point(x=0, y=6), end=Point(x=0, y=0), thickness_m=0.2),
        Wall(start=Point(x=5, y=0), end=Point(x=5, y=6), thickness_m=0.2),
        Wall(start=Point(x=5, y=3), end=Point(x=10, y=3), thickness_m=0.2),
        Wall(start=Point(x=7.5, y=3), end=Point(x=7.5, y=6), thickness_m=0.2),
    ]
    rooms = [
        Room(id="room_0", polygon=rect(0.1, 0.1, 4.9, 5.9), area_m2=27.84),
        Room(id="room_1", polygon=rect(5.1, 0.1, 9.9, 2.9), area_m2=13.44),
        Room(id="room_2", polygon=rect(5.1, 3.1, 7.4, 5.9), area_m2=6.44),
        Room(id="room_3", polygon=rect(7.6, 3.1, 9.9, 5.9), area_m2=6.44),
    ]
    openings = [
        Opening(kind="door", start=Point(x=5, y=1), end=Point(x=5, y=2), width_m=1.0),      # 0: 0-1
        Opening(kind="window", start=Point(x=6, y=3), end=Point(x=7, y=3), width_m=1.0),    # 1: 1-2
        Opening(kind="door", start=Point(x=8, y=3), end=Point(x=9, y=3), width_m=0.9),      # 2: 1-3
        Opening(kind="window", start=Point(x=0, y=2), end=Point(x=0, y=4), width_m=2.0),    # 3: 0
    ]
    stairs = [Stair(polygon=rect(8.0, 4.0, 9.5, 5.5), treads=5, tread_depth_m=0.25,
                    width_m=1.5, room_id="room_3")]
    fixtures = [Fixture(kind="round", center=Point(x=8.5, y=3.6), size_m=0.4, room_id="room_3")]
    return NormalizedFloorplan(
        source_format="test", bounds=(0, 0, 10, 6), walls=walls, rooms=rooms,
        openings=openings, stairs=stairs, fixtures=fixtures, pixels_per_meter=50.0,
    )


@pytest.fixture
def bp_id():
    BLUEPRINTS["llm-test"] = {"filename": "t.png", "path": "", "status": "draft_ready",
                              "floorplan": _plan(), "graph": None}
    yield "llm-test"
    BLUEPRINTS.pop("llm-test", None)


@pytest.fixture
def fake_llm(monkeypatch):
    """Install a fake model; `answers` is a list of dicts (or raw strings) it returns."""
    calls = []

    def install(*answers):
        queue = list(answers)

        def fn(system, prompt):
            calls.append((system, prompt))
            answer = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(answer, Exception):
                raise answer
            return answer if isinstance(answer, str) else json.dumps(answer)

        llm.set_client(fn)
        return calls

    yield install
    llm.set_client(None)


@pytest.fixture
def no_llm(monkeypatch):
    llm.set_client(None)


def _correct(bp_id, text, status=200):
    response = client.post(f"/api/blueprints/{bp_id}/corrections", json={"text": text})
    assert response.status_code == status, response.text
    return response.json()


def _rooms(body):
    return {r["id"]: r for r in body["floorplan"]["rooms"]}


# --- client -------------------------------------------------------------------

def test_a_running_ollama_is_used_without_configuration(monkeypatch):
    monkeypatch.delenv("USE_LLM", raising=False)
    monkeypatch.setattr(llm, "pulled_models", lambda max_age_s=30.0: [])
    assert llm.enabled() is False
    assert "Start Ollama" in llm.status()["last_error"]
    monkeypatch.setattr(llm, "pulled_models", lambda max_age_s=30.0: ["qwen3:4b"])
    assert llm.enabled() is True and llm.model() == "qwen3:4b"
    monkeypatch.setenv("USE_LLM", "0")
    assert llm.enabled() is False


def test_llm_off_and_status(no_llm):
    assert llm.complete_json("s", "p") is None
    status = client.get("/api/llm/status").json()
    assert status["enabled"] is False and "model" in status


def test_client_reads_json_wrapped_in_prose_and_survives_failures(fake_llm):
    fake_llm('Sure! Here you go: ```json\n{"a": 1}\n``` hope it helps')
    assert llm.complete_json("s", "p") == {"a": 1}
    fake_llm(ConnectionError("refused"))
    assert llm.complete_json("s", "p") is None
    assert "refused" in llm.status()["last_error"] or llm._last_error


def test_base_url_accepts_ollama_host_and_full_generate_url(monkeypatch):
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "10.0.0.5:11434")
    assert llm.base_url() == "http://10.0.0.5:11434"
    monkeypatch.setenv("OLLAMA_URL", "http://gpu-box:11434/api/generate")
    assert llm.base_url() == "http://gpu-box:11434"


# --- names and references (people make typos) -------------------------------------

def test_canonical_labels_and_forgiving_room_references():
    assert canonical_label("the toilet") == "WC"
    assert canonical_label("bedrom") == "Bedroom"
    assert canonical_label("master bedroom") == "Bedroom"
    assert canonical_label("Bedroom 2") == "Bedroom 2"
    assert canonical_label("wine cellar") == "Wine cellar"

    fp = _plan()
    fp.rooms[1].label = "Hallway"
    assert resolve_room(fp, "room 2") == "room_2"
    assert resolve_room(fp, "3") == "room_3"
    assert resolve_room(fp, "the hall") == "room_1"
    assert resolve_room(fp, "halway") == "room_1"
    with pytest.raises(EditError):
        resolve_room(fp, "garage")


# --- corrections by rules (no LLM) --------------------------------------------

def test_plain_language_corrections_without_llm(bp_id, no_llm):
    body = _correct(bp_id, "room 2 is the sauna, room 3 is a toilet")
    assert body["interpreted_by"] == "rules"
    rooms = _rooms(body)
    assert rooms["room_2"]["label"] == "Sauna" and rooms["room_2"]["label_source"] == "human"
    assert rooms["room_3"]["label"] == "WC"

    body = _correct(bp_id, "the stair in the wc is a bench")
    assert body["floorplan"]["stairs"] == []

    body = _correct(bp_id, "the window between room 1 and the sauna is a door")
    assert body["floorplan"]["openings"][1]["kind"] == "door"
    assert body["floorplan"]["openings"][1]["verified"] is True

    body = _correct(bp_id, "room 0 is the exit")
    assert body["floorplan"]["exits"] == ["room_0"]

    corrections = body["floorplan"]["corrections"]
    assert [c["text"] for c in corrections][-1] == "room 0 is the exit"


def test_merge_rooms_unions_geometry_and_keeps_floor_area(bp_id, no_llm):
    body = _correct(bp_id, "rooms 2 and 3 are one bathroom")
    rooms = _rooms(body)
    assert set(rooms) == {"room_0", "room_1", "room_2"}
    assert rooms["room_2"]["label"] == "Bathroom"
    assert rooms["room_2"]["area_m2"] == pytest.approx(12.88)
    xs = [p["x"] for p in rooms["room_2"]["polygon"]]
    assert min(xs) == pytest.approx(5.1, abs=0.05) and max(xs) == pytest.approx(9.9, abs=0.05)
    # The stair and fixture that were in room_3 now belong to the merged room.
    assert body["floorplan"]["stairs"][0]["room_id"] == "room_2"
    # The old id still works afterwards.
    assert _rooms(_correct(bp_id, "room_3 is a laundry"))["room_2"]["label"] == "Laundry"


def test_merging_rooms_that_do_not_touch_is_refused(bp_id, no_llm):
    body = _correct(bp_id, "merge room 0 and room 3", status=422)
    assert "not next to" in body["detail"]


def test_unlikely_label_is_kept_with_a_note(bp_id, no_llm):
    body = _correct(bp_id, "room 3 is the garage")
    assert _rooms(body)["room_3"]["label"] == "Garage"
    assert any("small for a Garage" in n for n in body["notes"])


def test_nonsense_is_rejected_with_examples_and_undo_works(bp_id, no_llm):
    body = _correct(bp_id, "bananas", status=422)
    assert "room 3 is the sauna" in body["detail"]

    _correct(bp_id, "delete room 1")
    rooms = client.get(f"/api/blueprints/{bp_id}/floorplan").json()["rooms"]
    assert "room_1" not in {r["id"] for r in rooms}
    body = _correct(bp_id, "undo")
    assert "room_1" in _rooms(body)
    assert client.post(f"/api/blueprints/{bp_id}/undo").status_code == 409


def test_dry_run_changes_nothing(bp_id, no_llm):
    response = client.post(f"/api/blueprints/{bp_id}/corrections",
                           json={"text": "delete room 1", "dry_run": True})
    assert response.status_code == 200
    assert response.json()["understood"] == ["delete room_1"]
    assert len(BLUEPRINTS[bp_id]["floorplan"].rooms) == 4


# --- corrections through the LLM ------------------------------------------------

def test_llm_translates_corrections_and_bad_ops_are_dropped(bp_id, fake_llm):
    calls = fake_llm({"ops": [
        {"op": "set_label", "room": "room_2", "label": "Sauna"},
        {"op": "set_label", "room": "room_99", "label": "Attic"},       # invented id
        {"op": "teleport", "room": "room_1"},                           # not an op
        {"op": "delete_stair", "stair": 0},
    ], "note": "the stair next to the sauna is the stove's bench"})
    body = _correct(bp_id, "the little room with the bench is the sauna, that's no stair")
    assert body["interpreted_by"] == "llm"
    assert _rooms(body)["room_2"]["label"] == "Sauna"
    assert body["floorplan"]["stairs"] == []
    assert any("room_99" in n for n in body["notes"])
    assert any("teleport" in n for n in body["notes"])
    # The model saw the measured plan, including the fixtures and the stair.
    plan = json.loads(calls[0][1])["plan"]
    assert {r["id"] for r in plan["rooms"]} == {"room_0", "room_1", "room_2", "room_3"}
    assert next(r for r in plan["rooms"] if r["id"] == "room_3")["fixtures"] == {"toilet_or_basin": 1}


def test_llm_that_misunderstands_falls_back_to_rules(bp_id, fake_llm):
    fake_llm({"ops": [], "note": "no idea"})
    body = _correct(bp_id, "room 1 is the hall")
    assert body["interpreted_by"] == "rules"
    assert _rooms(body)["room_1"]["label"] == "Hallway"

    fake_llm(TimeoutError("ollama is asleep"))
    body = _correct(bp_id, "room 0 is the living room; the blob by the door is a desk")
    assert body["interpreted_by"] == "rules"
    assert _rooms(body)["room_0"]["label"] == "Living Room"
    assert any("not reachable" in n for n in body["notes"])


def test_clear_corrections_skip_the_slow_llm(bp_id, fake_llm):
    calls = fake_llm({"ops": [{"op": "delete_room", "room": "room_0"}]})
    body = _correct(bp_id, "room 2 is the sauna and room 3 is a wc")
    assert body["interpreted_by"] == "rules" and calls == []
    # A description is not a name: that goes to the LLM.
    _correct(bp_id, "room 1 is next to the sauna")
    assert len(calls) == 1


def test_thinking_is_off_and_a_pulled_model_is_picked(monkeypatch):
    sent = {}

    class Resp:
        def __init__(self, body): self.body = body
        def read(self): return self.body
        def close(self): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def urlopen(req, timeout=None):
        url = req if isinstance(req, str) else req.full_url
        if url.endswith("/api/tags"):
            return Resp(json.dumps({"models": [{"name": "nomic-embed-text:latest"},
                                               {"name": "qwen3:4b"}]}).encode())
        sent.update(json.loads(req.data), timeout=timeout)
        return Resp(json.dumps({"response": '<think>hmm</think>{"ok": true}'}).encode())

    monkeypatch.setenv("USE_LLM", "1")
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.setattr(llm, "_tags_cache", None)
    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    assert llm.complete_json("s", "p") == {"ok": True}
    assert sent["model"] == "qwen3:4b" and sent["think"] is False
    assert sent["timeout"] >= 300 and sent["keep_alive"] == "30m"
    status = llm.status()
    assert status["model_available"] and status["models"][-1] == "qwen3:4b"


# --- review: assumptions -------------------------------------------------------------

def test_llm_review_names_unnamed_rooms_but_never_overrides_people(bp_id, fake_llm):
    BLUEPRINTS[bp_id]["floorplan"].rooms[2].label = "Sauna"
    BLUEPRINTS[bp_id]["floorplan"].rooms[2].label_source = "human"
    fake_llm({
        "rooms": [
            {"id": "room_0", "type": "living room", "confidence": 0.85, "reason": "largest, window"},
            {"id": "room_1", "type": "Hallway", "confidence": 0.7, "reason": "connects rooms"},
            {"id": "room_2", "type": "Bedroom", "confidence": 0.9, "reason": "guess"},
            {"id": "room_3", "type": "WC", "confidence": 0.4, "reason": "toilet, unsure"},
            {"id": "room_77", "type": "Garage", "confidence": 0.9},
        ],
        "issues": [
            {"target": "stair 0", "fix": "delete", "confidence": 0.8, "reason": "stair in a WC"},
            {"target": "opening 1", "fix": "door", "confidence": 0.7, "reason": "joins two rooms"},
            {"target": "opening 42", "fix": "door", "confidence": 0.9},
        ],
    })
    response = client.post(f"/api/blueprints/{bp_id}/review", json={})
    assert response.status_code == 200
    body = response.json()
    rooms = _rooms(body)
    assert body["source"] == "llm"
    assert rooms["room_0"]["label"] == "Living Room" and rooms["room_0"]["label_source"] == "llm"
    assert rooms["room_0"]["label_reason"] == "largest, window"
    assert rooms["room_1"]["label"] == "Hallway"
    assert rooms["room_2"]["label"] == "Sauna"        # the person's word stands
    assert rooms["room_3"]["label"] is None           # too unsure: a suggestion only
    # Structural doubts are suggestions, never applied on their own.
    assert len(body["floorplan"]["stairs"]) == 1
    assumptions = body["floorplan"]["assumptions"]
    targets = [a["target"] for a in assumptions]
    assert "room_77" not in targets and "opening 42" not in targets
    stair = targets.index("stair 0")
    assert assumptions[stair]["applied"] is False

    # A person accepts the stair doubt with one click.
    response = client.post(f"/api/blueprints/{bp_id}/edits", json={"accept": [stair]})
    assert response.status_code == 200
    assert response.json()["floorplan"]["stairs"] == []


def test_rules_review_without_llm_only_suggests(bp_id, no_llm):
    fp = BLUEPRINTS[bp_id]["floorplan"]
    fp.rooms[3].label, fp.rooms[3].label_source = "WC", "fixtures"
    body = client.post(f"/api/blueprints/{bp_id}/review", json={}).json()
    assert body["source"] == "rules" and body["applied"] == 0
    claims = {(a["target"], a["claim"]) for a in body["floorplan"]["assumptions"]}
    assert ("stair 0", "not a stair") in claims
    assert ("opening 1", "a door") in claims


def test_automatic_sources_cannot_restructure_the_plan():
    fp = _plan()
    result = apply_ops(fp, [{"op": "delete_room", "room": "room_1"},
                            {"op": "set_label", "room": "room_1", "label": "Hall"}], source="llm")
    assert len(fp.rooms) == 4 and fp.rooms[1].label == "Hallway"
    assert any("person" in n for n in result.notes)


def test_ocr_does_not_overwrite_a_human_label(monkeypatch):
    pytest.importorskip("torch")
    from app.cv import labeling, ocr

    fp = _plan()
    fp.rooms[0].label, fp.rooms[0].label_source = "Studio", "human"

    class Result:
        image_size = (500, 300)
        detections = []

    monkeypatch.setattr(labeling, "read_floorplan_text", lambda path: Result())
    monkeypatch.setattr(ocr, "label_rooms",
                        lambda *a, **k: ({"room_0": "Kitchen", "room_1": "Hallway"}, []))
    labeling.label_floorplan("x.png", fp)
    assert fp.rooms[0].label == "Studio"
    assert fp.rooms[1].label == "Hallway" and fp.rooms[1].label_source == "ocr"


def test_calibration_keeps_labels_corrections_and_fixtures(bp_id, no_llm):
    _correct(bp_id, "room 2 is the sauna")
    response = client.post(f"/api/blueprints/{bp_id}/calibrate", json={"pixels_per_meter": 100})
    assert response.status_code == 200, response.text
    fp = response.json()["floorplan"]
    room = _rooms(response.json())["room_2"]
    assert room["label"] == "Sauna" and room["label_source"] == "human"
    assert fp["corrections"][0]["text"] == "room 2 is the sauna"
    assert fp["fixtures"][0]["center"]["x"] == pytest.approx(4.25)


def test_query_translator_uses_the_shared_client(fake_llm):
    from app.voice import translator

    calls = fake_llm({"intent": "find_path", "room_from": "sauna", "room_to": "exit"})
    assert translator.parse("area of the kitchen").room == "kitchen"   # rules, no LLM call
    assert calls == []
    assert translator.parse("where do I go from the sauna to get out").room_from == "sauna"


def test_a_persons_name_moves_an_assumed_duplicate_aside_and_drops_stale_suggestions(bp_id, fake_llm):
    fake_llm({"rooms": [
        {"id": "room_2", "type": "Bedroom", "confidence": 0.8, "reason": "window"},
        {"id": "room_3", "type": "Closet", "confidence": 0.3, "reason": "small"},
    ], "issues": []})
    client.post(f"/api/blueprints/{bp_id}/review", json={})
    fake_llm({"ops": []})  # the model shrugs; rules read the next sentences
    body = _correct(bp_id, "room 1 is a bedroom")
    rooms = _rooms(body)
    assert rooms["room_1"]["label"] == "Bedroom"
    assert rooms["room_2"]["label"] == "Bedroom 2"
    body = _correct(bp_id, "room 3 is the wc")
    assert "room_3" not in [a["target"] for a in body["floorplan"]["assumptions"]]


def test_a_stair_filling_a_small_room_is_suspected_to_be_sauna_benches(no_llm):
    from app.llm.review import rule_assumptions

    fp = _plan()
    fp.rooms.append(Room(id="room_4", polygon=rect(0.5, 0.5, 2.5, 2.5), area_m2=4.0))
    fp.stairs = [Stair(polygon=rect(0.6, 0.6, 2.4, 1.8), treads=6, tread_depth_m=0.2,
                       width_m=1.8, room_id="room_4")]
    found = {(a.target, a.claim) for a in rule_assumptions(fp)}
    assert ("stair 0", "not a stair (sauna benches?)") in found
    assert ("room_4", "Sauna") in found

    from app.llm.corrections import rule_ops
    ops, notes = rule_ops("stair 0 is the sauna benches", fp)
    assert [op.op for op in ops] == ["delete_stair"] and not notes


@pytest.mark.parametrize("label, kind", [
    ("Great Room, Dining Room and Kitchen", "Living Room"), ("Bed / Living With Kitchenette", "Living Room"),
    ("Kitchen & Dining", "Kitchen"), ("Master Bedroom", "Bedroom"), ("Living Room and Kitchen", "Living Room"),
    ("Bathroom 2", "Bathroom"), ("Den", "Den"), (None, None)])
def test_the_kind_of_a_room_with_several_names(label, kind):
    assert label_type(label) == kind
