"""New versions of a plan from a wish: what every version must keep to."""
import time

import pytest
from shapely.geometry import LineString, Polygon

from app.analysis.improve import Facts
from app.analysis.redesign import propose
from app.analysis.wishes import WishError, read
from app.edits import label_type
from app.parsers.example import house

INNER = {"Bedroom", "Living Room", "Kitchen", "Office"}


def versions(text, fp=None):
    fp = fp or house()
    before = fp.model_dump_json()
    found = propose(fp, read(text, fp, sure=True).wishes)
    assert fp.model_dump_json() == before          # the plan itself is never touched
    assert 1 <= len(found) <= 3
    for v in found:
        _sound(v.floorplan, v.title)
    return found


def _sound(fp, title):
    polys = {r.id: Polygon([(p.x, p.y) for p in r.polygon]) for r in fp.rooms}
    for rid, p in polys.items():
        assert p.is_valid and p.geom_type == "Polygon", title
        assert not any(p.intersection(q).area > 1e-3 for o, q in polys.items() if o != rid), title
    f = Facts(fp)
    for rid, kind in f.type.items():
        assert f.doors[rid], f"{title}: no door to {rid} {kind}"
        if kind in INNER:
            assert f.windows[rid], f"{title}: no window in {rid} {kind}"
        if kind == "Bedroom":                      # nobody walks through a bathroom to bed
            assert {f.type.get(o) for o in f.doors[rid]} & {"Hallway", "Living Room", "outside"}, title
    assert any("outside" in d for d in f.doors.values()), title
    for o in fp.openings:
        w = fp.walls[o.wall_index]
        assert LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)]).buffer(0.02).contains(
            LineString([(o.start.x, o.start.y), (o.end.x, o.end.y)])), title
    assert sum(r.area_m2 for r in fp.rooms) < 110


def room(v, label):
    return next((r for r in v.floorplan.rooms if r.label == label), None)


def test_a_bigger_kitchen():
    found = versions("make the kitchen bigger")
    assert len(found) >= 2 and len({v.title for v in found}) == len(found)
    assert room(found[0], "Kitchen").area_m2 > 18.24 + 3
    for v in found:
        assert room(v, "Kitchen").area_m2 > 18.24 + 1
        assert any(c.startswith("Kitchen: 18.2 → ") for c in v.changes)
        assert "room_1" in v.rooms


def test_a_kitchen_of_a_given_size():
    assert room(versions("make the kitchen 22 m2")[0], "Kitchen").area_m2 == pytest.approx(22, abs=0.3)


def test_a_second_bathroom():
    for v in versions("I want a second bathroom"):
        new = room(v, "Bathroom 2")
        assert new.area_m2 >= 2.8
        assert len(v.floorplan.rooms) in (6, 7)     # carved out, or a room that was there


def test_an_ensuite_opens_to_the_bedroom():
    for v in versions("add an ensuite for the bedroom"):
        f = Facts(v.floorplan)
        assert "room_3" in f.doors[room(v, "Bathroom 2").id]


def test_two_wishes_at_once():
    for v in versions("a bigger kitchen and a second bathroom"):
        assert room(v, "Kitchen").area_m2 > 19.5 and room(v, "Bathroom 2")


def test_three_bedrooms_are_all_real_bedrooms():
    for v in versions("we need 3 bedrooms"):
        beds = [r for r in v.floorplan.rooms if label_type(r.label) == "Bedroom"]
        assert len(beds) == 3 and all(b.area_m2 >= 7 for b in beds)


def test_what_does_not_fit_with_the_rest_is_left_out_and_said():
    for v in versions("a second bathroom, make the hallway 3 m2"):
        assert room(v, "Bathroom 2")
        assert v.notes[0].startswith("Not done: the hallway smaller")


def test_the_same_idea_is_offered_once():
    sizes = [sorted(r.area_m2 for r in v.floorplan.rooms) for v in versions("we need 3 bedrooms")]
    assert all(a != b for i, a in enumerate(sizes) for b in sizes[i + 1:])


def test_a_room_to_keep_is_not_touched():
    for v in versions("a bigger kitchen but keep the living room"):
        assert room(v, "Living Room").polygon == house().rooms[0].polygon


def test_kitchen_and_living_room_become_one():
    v = versions("open up the kitchen and the living room")[0]
    new = room(v, "Living Room and Kitchen")
    assert new.area_m2 == pytest.approx(51.8, abs=0.2) and label_type(new.label) == "Living Room"
    assert read("make the kitchen bigger", v.floorplan).wishes[0].rooms == [new.id]


def test_removing_a_room_gives_it_to_a_neighbour():
    for v in versions("get rid of the office"):
        assert room(v, "Office") is None and len(v.floorplan.rooms) == 5


def test_a_room_gets_another_use():
    v, = versions("turn the office into a bedroom")
    assert room(v, "Bedroom 2").id == "room_5" and room(v, "Office") is None


def test_two_rooms_trade_places():
    v, = versions("swap the bedroom and the office")
    assert room(v, "Bedroom").id == "room_5"


@pytest.mark.parametrize("text, says", [("make the kitchen 95 m2", r"most I could make the kitchen is \d+"), ("add a garage", "outside")])
def test_what_cannot_be_done_is_said(text, says):
    with pytest.raises(WishError, match=says):
        propose(house(), read(text, house(), sure=True).wishes)


def test_walls_taken_down_come_with_a_warning():
    assert any("engineer" in n for n in versions("make the kitchen bigger")[0].notes)


def test_it_answers_soon():
    start = time.monotonic()
    versions("a bigger kitchen, a bigger bathroom and two more bedrooms")
    assert time.monotonic() - start < 20


# --- what real plans showed ---------------------------------------------------------------

def _without_wall(fp, index):
    """An open-plan house: this wall and its openings were never there."""
    fp.walls.pop(index)
    fp.openings = [o for o in fp.openings if o.wall_index != index]
    for o in fp.openings:
        o.wall_index -= o.wall_index > index
    return fp


def _open_side(fp, r):
    outline = Polygon([(p.x, p.y) for p in r.polygon]).exterior
    for w in fp.walls:
        outline = outline.difference(LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)]).buffer(0.3))
    return outline.length


def test_a_new_room_is_closed_on_every_side():
    for text in ("a second bathroom", "add a storage", "another bedroom"):
        for v in versions(text, _without_wall(house(), 6)):       # living room and kitchen are one space
            new = [r for r in v.floorplan.rooms if r.id == "room_6"]
            assert all(_open_side(v.floorplan, r) < 0.3 for r in new), v.title


def test_no_wall_to_move_is_said():
    with pytest.raises(WishError, match="No wall was read between"):
        fp = _without_wall(house(), 6)
        propose(fp, read("a bigger kitchen but keep the hallway", fp).wishes)


def test_a_closed_door_leaves_no_hole_where_the_wall_had_a_gap():
    fp = house()
    wall = fp.walls[6]                                              # as scanned: the wall stops at the door
    top = wall.model_copy(deep=True)
    wall.end.y, top.start.y = 2.0, 2.9
    fp.walls.append(top)
    fp.openings[3].wall_index = None
    from app.analysis.reshape import carve
    new, _ = carve(fp, "room_0", (4.5, 0, 7.5, 2.45), "Office 2")   # the new wall meets the door
    assert len([o for o in new.openings if o.start.x == 7 and o.end.x == 7]) == 0
    wall_line = LineString([(7, 0.1), (7, 4.9)])
    for w in new.walls:
        wall_line = wall_line.difference(LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)]).buffer(0.03))
    assert wall_line.length < 0.05


def test_a_new_bathroom_has_one_door_even_when_no_door_was_read_for_the_room_it_is_in():
    fp = house()
    fp.openings = [o for i, o in enumerate(fp.openings) if i not in (1, 3)]      # the living room's doors
    fp.rooms[0].label = fp.rooms[2].label = None
    for v in propose(fp, read("a second bathroom", fp).wishes):
        f = Facts(v.floorplan)
        new = next(r.id for r in v.floorplan.rooms if r.label == "Bathroom 2")
        assert sum(new in pair for pair in f.door_index) == 1, v.title


def test_small_rooms_get_no_tails():
    for text in ("make the hallway smaller", "a bigger bathroom", "a much bigger office"):
        for v in versions(text):
            for r in v.floorplan.rooms:
                if r.label in ("Bathroom", "Office", "Bedroom") and r.id in v.rooms:
                    p = Polygon([(q.x, q.y) for q in r.polygon])
                    assert p.area > 0.7 * p.minimum_rotated_rectangle.area, v.title


def test_numbered_rooms_read_well():
    v = versions("turn the office into a bedroom and make it bigger")[0]
    assert "the bedroom 2" not in v.title.lower()


def test_new_and_removed_walls_are_given_as_lines_to_draw():
    v = versions("make the kitchen bigger")[0]                      # the wall at x 7 moves left
    (x0, _, x1, _), = v.walls["built"]
    assert x0 == x1 < 7 and [w[0] for w in v.walls["down"]] == [7.0]
    assert v.as_dict()["walls"] == v.walls


@pytest.mark.parametrize("label", ["Living Room", "Hallway", "Bathroom"])
def test_a_garage_among_the_rooms_is_no_trouble(label):
    fp = house()
    next(r for r in fp.rooms if r.label == label).label = "Garage"
    for v in propose(fp, read("a second bathroom", fp, sure=True).wishes):
        f = Facts(v.floorplan)
        new = next(rid for rid, kind in f.type.items() if kind == "Bathroom" and rid not in {r.id for r in fp.rooms})
        assert f.doors[new]
