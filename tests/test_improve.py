"""Suggested improvements: small edits that leave the walls alone."""
from fastapi.testclient import TestClient

from app.analysis.improve import Facts, report, suggest
from app.api.blueprints import BLUEPRINTS
from app.edits import apply_ops
from app.main import app
from app.models import NormalizedFloorplan, Opening, Point, Room, Wall
from app.voice.assistant import read_intent


def _p(x, y):
    return Point(x=x, y=y)


def _room(i, label, x0, y0, x1, y1):
    g = 0.1
    return Room(id=f"room_{i}", label=label, label_source="human", area_m2=(x1 - x0) * (y1 - y0),
                polygon=[_p(x0 + g, y0 + g), _p(x1 - g, y0 + g), _p(x1 - g, y1 - g), _p(x0 + g, y1 - g)])


def _open(kind, x0, y0, x1, y1):
    return Opening(kind=kind, start=_p(x0, y0), end=_p(x1, y1), width_m=abs(x1 - x0) + abs(y1 - y0))


def _house(labels, openings, rooms=None):
    """Three rooms along the top (y 5..8), a hall (4..5) and two rooms below (0..4)."""
    boxes = [(0, 5, 4, 8), (4, 5, 8, 8), (8, 5, 12, 8), (0, 4, 12, 5), (0, 0, 6, 4), (6, 0, 12, 4)]
    lines = [(0, 0, 12, 0), (12, 0, 12, 8), (12, 8, 0, 8), (0, 8, 0, 0), (0, 5, 12, 5), (0, 4, 12, 4),
             (4, 5, 4, 8), (8, 5, 8, 8), (6, 0, 6, 4)]
    return NormalizedFloorplan(
        source_format="dxf", bounds=(0, 0, 12, 8), openings=openings,
        walls=[Wall(start=_p(a, b), end=_p(c, d), thickness_m=0.2) for a, b, c, d in lines],
        rooms=[_room(i, t, *box) for i, (t, box) in enumerate(zip(labels, boxes))])


DOORS = [_open("door", 1, 5, 1.9, 5), _open("door", 5, 5, 5.9, 5), _open("door", 9, 5, 9.9, 5),
         _open("door", 1, 4, 1.9, 4), _open("door", 9, 4, 9.9, 4)]
LABELS = ["Bedroom", "Storage", "Bathroom", "Hallway", "Living Room", "Kitchen"]
WINDOWS = [_open("window", 1, 8, 2, 8), _open("window", 5, 8, 6, 8), _open("window", 9, 8, 10, 8),
           _open("window", 2, 0, 4, 0), _open("window", 8, 0, 10, 0)]


def test_windowless_living_space_gets_a_window_in_an_outside_wall():
    fp = _house(LABELS, DOORS + WINDOWS[1:])
    s = next(s for s in suggest(fp) if s.id == "window:room_0")
    n_walls, n_open = len(fp.walls), len(fp.openings)
    apply_ops(fp, s.ops)
    assert len(fp.walls) == n_walls and len(fp.openings) == n_open + 1
    new = fp.openings[-1]
    assert new.wall_index in (2, 3)                     # the top or the left outside wall
    assert Facts(fp).windows["room_0"] == [n_open]


def test_room_swap_solves_more_than_it_costs_and_moves_no_wall():
    # The kitchen is upstairs of the hall; the office sits beside the living room.
    labels = ["Kitchen", "Bedroom", "Bathroom", "Hallway", "Living Room", "Office"]
    fp = _house(labels, DOORS + WINDOWS)
    fp.rooms[0].area_m2 = 20.0
    fp.openings.append(_open("door", 4, 6, 4, 6.9))     # kitchen straight into the bedroom
    s = next(s for s in suggest(fp) if s.kind == "swap_rooms")
    assert set(s.rooms) == {"room_0", "room_5"}
    assert "living" in s.why and "Water and drains" in s.why
    walls = [w.model_dump() for w in fp.walls]
    apply_ops(fp, s.ops)
    assert (fp.rooms[0].label, fp.rooms[5].label) == ("Office", "Kitchen")
    assert [w.model_dump() for w in fp.walls] == walls
    assert not [x for x in suggest(fp) if x.kind == "swap_rooms"]   # settled, not swapped back


def test_no_swap_for_a_plan_that_already_works():
    assert not [s for s in suggest(_house(LABELS, DOORS + WINDOWS)) if s.kind == "swap_rooms"]


def test_door_behind_a_swing_cut_out_of_the_room_is_still_its_door():
    fp = _house(LABELS, DOORS + WINDOWS)
    fp.rooms[0].polygon = [_p(0.1, 5.1), _p(0.8, 5.1), _p(0.8, 6.1), _p(2.1, 6.1), _p(2.1, 5.1),
                           _p(3.9, 5.1), _p(3.9, 7.9), _p(0.1, 7.9)]
    assert Facts(fp).doors["room_0"] == {"room_3"}
    assert not [s for s in suggest(fp) if s.kind == "add_door"]


def test_room_without_a_door_and_bath_onto_the_living_room():
    fp = _house(LABELS, DOORS[1:] + WINDOWS)
    assert any(s.id == "door:room_0:room_3" for s in suggest(fp))
    bath = _house(["Bedroom", "Storage", "Bedroom", "Hallway", "Living Room", "Bathroom"],
                  DOORS[:4] + [_open("door", 6, 1, 6, 1.9)] + WINDOWS)
    s = next(s for s in suggest(bath) if s.kind == "move_door")
    apply_ops(bath, s.ops)
    assert Facts(bath).doors["room_5"] == {"room_3"}


def test_api_lists_applies_and_undoes():
    client = TestClient(app)
    BLUEPRINTS["improve-test"] = {"filename": "x.dxf", "status": "draft_ready",
                                  "floorplan": _house(LABELS, DOORS + WINDOWS[1:])}
    try:
        url = "/api/blueprints/improve-test"
        found = client.get(f"{url}/suggestions").json()["suggestions"]
        assert found[0]["id"] == "window:room_0"
        done = client.post(f"{url}/suggestions/apply", json={"id": "window:room_0"}).json()
        assert done["applied"] and len(done["floorplan"]["openings"]) == 10
        assert client.post(f"{url}/suggestions/apply", json={"id": "window:room_0"}).status_code == 409
        assert len(client.post(f"{url}/undo").json()["floorplan"]["openings"]) == 9
    finally:
        BLUEPRINTS.pop("improve-test")


def test_unnamed_rooms_are_reported_and_voice_understands():
    fp = _house([None] * 6, DOORS + WINDOWS)
    assert "name them" in report(fp)["notes"][0]
    for text in ("how can I improve this plan", "suggest some improvements", "suggest improvements for the house"):
        assert read_intent(text)[0] == "improve", text
    assert read_intent("how do I get to the kitchen")[0] != "improve"
