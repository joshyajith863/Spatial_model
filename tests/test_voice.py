"""The voice assistant: commands -> spoken replies + view actions, speech in,
and the room anchors the 3D viewer teleports to."""

import json
import struct

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("shapely")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from app.api.blueprints import BLUEPRINTS
from app.llm import client as llm
from app.main import app
from app.voice import stt
from app.voice.assistant import read_intent, room_at

from tests.test_llm import _plan

client = TestClient(app)


@pytest.fixture
def bp():
    fp = _plan()
    fp.rooms[0].label = "Living room"
    fp.rooms[1].label = "Hall"
    fp.rooms[3].label = "Sauna"
    BLUEPRINTS["voice-test"] = {"filename": "t.png", "path": "", "status": "draft_ready",
                                "floorplan": fp, "graph": None}
    llm.set_client(None)
    yield "voice-test"
    BLUEPRINTS.pop("voice-test", None)
    llm.set_client(None)


def say(bp, text, here=None, status=200):
    body = {"text": text}
    if here:
        body["here"] = {"x": here[0], "y": here[1]}
    response = client.post(f"/api/voice/{bp}/ask", json=body)
    assert response.status_code == status, response.text
    return response.json()


def action(answer, kind):
    return next((a for a in answer["actions"] if a["type"] == kind), None)


@pytest.mark.parametrize("text,intent,slots", [
    ("Hey copilot, take me to the kitchen", "go_to", {"r": "kitchen"}),
    ("could you please teleport me into the sauna?", "go_to", {"r": "sauna"}),
    ("how do I get to the bedroom", "find_path", {"b": "bedroom"}),
    ("path from the kitchen to the hall", "find_path", {"a": "kitchen", "b": "hall"}),
    ("where is the nearest exit", "check_egress", {}),
    ("how big is this room", "compute_area", {"r": "this room"}),
    ("what's the total area", "total_area", {}),
    ("where am I", "where_am_i", {}),
    ("where is the sauna", "where_is", {"r": "sauna"}),
    ("tell me about the hall", "room_info", {"r": "hall"}),
    ("how many bedrooms are there", "count_rooms", {"kind": "bedrooms"}),
    ("what rooms are there", "list_rooms", {}),
    ("hide the roof", "roof", {"off": "hide"}),
    ("top view", "view", {"top": "top view"}),
    ("this room is the sauna", "correction", {}),
    ("undo", "undo", {}),
    ("help", "help", {}),
    ("sing me a song", "unknown", {}),
])
def test_rules_read_the_usual_phrasings(text, intent, slots):
    got, got_slots = read_intent(text)
    assert got == intent
    for key, value in slots.items():
        assert got_slots.get(key) == value


def test_go_to_gives_a_teleport_inside_the_room(bp):
    answer = say(bp, "take me to the sauna")
    assert answer["intent"] == "go_to"
    assert answer["reply"] == "Taking you to the sauna."
    teleport = action(answer, "teleport")
    assert teleport["room"] == "room_3"
    fp = BLUEPRINTS[bp]["floorplan"]
    assert room_at(fp, *teleport["point"]) == "room_3"


def test_here_comes_from_where_the_user_stands(bp):
    answer = say(bp, "where am I", here=(2, 3))
    assert answer["here"] == "room_0"
    assert "living room" in answer["reply"]

    answer = say(bp, "how big is this room", here=(6, 1))
    assert answer["result"] == {"room": "room_1", "area_m2": pytest.approx(13.44, abs=0.01)}

    answer = say(bp, "how do I get to the sauna", here=(2, 3))
    route = action(answer, "route")
    assert route["rooms"] == ["room_0", "room_1", "room_3"]
    assert route["points"][0] == [2, 3]                  # starts where the user stands
    assert route["distance_m"] > 5
    assert "through the hall" in answer["reply"]

    answer = say(bp, "how big is this room")
    assert "which room you're in" in answer["reply"]   # no position: says so, no guess


def test_exits_and_room_facts(bp):
    answer = say(bp, "where is the nearest exit", here=(8.5, 5))
    assert "No exits are marked" in answer["reply"]
    say(bp, "the living room is an exit")
    answer = say(bp, "where is the nearest exit", here=(8.5, 5))
    assert action(answer, "route")["rooms"][-1] == "room_0"
    assert "nearest exit is through the living room" in answer["reply"]

    answer = say(bp, "tell me about the hall")
    assert "2 doors and 1 window" in answer["reply"]
    answer = say(bp, "what rooms are there")
    assert answer["reply"] == ("There are 4 rooms: the living room, the hall, the sauna "
                               "and one more without a name.")


def test_corrections_by_voice_and_undo(bp):
    answer = say(bp, "this room is the kitchen", here=(6, 4))
    assert answer["changed"] and action(answer, "reload")
    assert answer["reply"].startswith("Done: room 2 is now Kitchen")
    assert BLUEPRINTS[bp]["floorplan"].rooms[2].label == "Kitchen"
    answer = say(bp, "take me to the kitchen")
    assert action(answer, "teleport")["room"] == "room_2"
    answer = say(bp, "undo")
    assert answer["changed"]
    assert BLUEPRINTS[bp]["floorplan"].rooms[2].label is None


def test_view_actions_and_unknown(bp):
    assert action(say(bp, "show the roof"), "roof") == {"type": "roof", "on": True}
    assert action(say(bp, "roof off"), "roof") == {"type": "roof", "on": False}
    assert action(say(bp, "bird's eye view"), "view") == {"type": "view", "mode": "top"}
    answer = say(bp, "sing me a song")
    assert answer["intent"] == "unknown" and "You can say" in answer["reply"]
    say(bp, "   ", status=422)


def test_the_llm_routes_what_the_rules_cannot_read(bp):
    calls = []

    def fake(system, prompt):
        calls.append(prompt)
        return json.dumps({"intent": "go_to", "room": "the steam room", "room_from": None,
                           "room_to": None, "on": None})

    llm.set_client(fake)
    answer = say(bp, "beam me over to the steamy one")
    assert answer["understood_by"] == "llm"
    assert answer["intent"] == "go_to"
    assert "Rooms:" in calls[0] and "Sauna" in calls[0]
    assert action(answer, "teleport")["room"] == "room_3"   # steam room = Sauna

    llm.set_client(lambda system, prompt: json.dumps({"intent": "go_to", "room": "garage"}))
    answer = say(bp, "beam me to the car place")
    assert "No room matches 'garage'" in answer["reply"]       # says so, no guess
    assert not answer["actions"]


def test_listen_transcribes_then_answers(bp, monkeypatch):
    seen = {}

    def fake_transcribe(audio, prompt=None, suffix=".webm"):
        seen.update(audio=audio, prompt=prompt, suffix=suffix)
        return {"text": "take me to the hall", "language": "en", "seconds": 0.1}

    monkeypatch.setattr(stt, "enabled", lambda: True)
    monkeypatch.setattr(stt, "transcribe", fake_transcribe)
    response = client.post(f"/api/voice/{bp}/listen",
                           files={"audio": ("command.ogg", b"x" * 2000, "audio/ogg")},
                           data={"x": "2", "y": "3"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["text"] == "take me to the hall" and body["here"] == "room_0"
    assert action(body, "teleport")["room"] == "room_1"
    assert seen["suffix"] == ".ogg" and "Sauna" in seen["prompt"]


def test_without_whisper_the_browser_listens(bp, monkeypatch):
    monkeypatch.setattr(stt, "enabled", lambda: False)
    status = client.get("/api/voice/status").json()
    assert status["stt"]["engine"] == "browser" and status["tts"]["engine"] == "browser"
    response = client.post(f"/api/voice/{bp}/listen",
                           files={"audio": ("command.webm", b"x" * 2000, "audio/webm")})
    assert response.status_code == 503
    assert "faster-whisper" in response.json()["detail"]


def test_glb_carries_room_anchors_and_the_plan_origin(bp):
    response = client.get(f"/api/blueprints/{bp}/glb")
    glb = response.content
    length = struct.unpack("<I", glb[12:16])[0]
    nodes = {n["name"]: n for n in json.loads(glb[20:20 + length])["nodes"]}
    origin = nodes["plan_origin"]["matrix"][12:15]
    sauna = nodes["anchor_room_3"]["matrix"][12:15]
    # plan (x, y) -> world (x, 0, -y) relative to the origin node
    x, y = sauna[0] - origin[0], -(sauna[2] - origin[2])
    assert room_at(BLUEPRINTS[bp]["floorplan"], x, y) == "room_3"
    assert {f"anchor_room_{i}" for i in range(4)} <= set(nodes)


# --- light & air --------------------------------------------------------------------

def test_light_questions_need_the_analysis_first(bp):
    answer = say(bp, "how bright is the living room")
    assert answer["intent"] == "daylight"
    assert "light and air" in answer["reply"].lower()


def test_light_and_air_answers(bp):
    r = client.post(f"/api/environment/blueprint/{bp}", json={"engine": "builtin"})
    assert r.status_code == 200, r.text
    answer = say(bp, "how bright is the living room")
    assert answer["intent"] == "daylight" and "daylight factor" in answer["reply"]
    assert action(answer, "highlight")["rooms"]
    answer = say(bp, "is the living room well ventilated")
    assert answer["intent"] == "ventilation" and answer["reply"]
    answer = say(bp, "which rooms are dark")
    assert answer["intent"] == "dark_rooms" and answer["reply"]


def test_scenery_and_roof_style_commands(bp):
    answer = say(bp, "show the trees")
    assert answer["intent"] == "scenery" and action(answer, "outdoors") == {"type": "outdoors", "on": True}
    assert action(say(bp, "hide the garden"), "outdoors")["on"] is False
    assert action(say(bp, "textured walls"), "look")["textured"] is True
    assert action(say(bp, "plain walls"), "look")["textured"] is False
    roof = action(say(bp, "make the roof flat"), "roof")
    assert roof == {"type": "roof", "on": True, "style": "flat"}
