import pytest

pytest.importorskip("shapely")

from app.mesh.builder import sample_floorplan
from app.skg.engine import execute
from app.skg.from_floorplan import build_skg
from app.voice.rule_based_translator import parse


@pytest.fixture(scope="module")
def skg():
    return build_skg(sample_floorplan())


def test_rooms_become_nodes(skg):
    assert set(skg.room_geometry) == {"room_0", "room_1", "room_2", "room_3"}


def test_neighbouring_rooms_are_adjacent(skg):
    # room polygons that touch within the tolerance get a placeholder door
    path = execute(skg, parse("path from living to bath"))["path"]
    assert path[0] == "room_0" and path[-1] == "room_3"


def test_query_answer_comes_from_geometry(skg):
    # Kitchen = rect(3,0)-(8,4) => 20 m², not a number the translator could invent
    out = execute(skg, parse("area of the kitchen"))
    assert out["area_m2"] == pytest.approx(20.0)


def test_detected_doors_create_edges():
    """With openings present, adjacency comes from doors, not proximity."""
    from app.models import NormalizedFloorplan, Opening, Point, Room

    room = lambda rid, x0, x1: Room(  # noqa: E731
        id=rid,
        polygon=[Point(x=x0, y=0), Point(x=x1, y=0),
                 Point(x=x1, y=4), Point(x=x0, y=4)],
        area_m2=(x1 - x0) * 4.0,
    )
    floorplan = NormalizedFloorplan(
        source_format="test",
        bounds=(0, 0, 45, 44),
        walls=[],
        rooms=[room("a", 0.0, 5.0), room("b", 5.2, 10.0), room("far", 40.0, 45.0)],
        openings=[Opening(kind="door", start=Point(x=5.0, y=2.0),
                          end=Point(x=5.2, y=2.0), width_m=0.9)],
    )

    graph = build_skg(floorplan)

    assert graph.graph.has_edge("a", "b")
    assert graph.graph["a"]["b"]["width_m"] == pytest.approx(0.9)
    # untouched by proximity: it is nowhere near the door or another room
    assert not graph.graph.has_edge("a", "far")



def test_a_door_joins_only_the_rooms_on_its_two_sides():
    """Not every room within reach: the kitchen is beside the office door, behind a wall."""
    from app.edits import opening_rooms
    from app.parsers.example import house

    fp = house()
    label = {r.id: r.label for r in fp.rooms}
    links = {frozenset(label[r] for r in e) for e in build_skg(fp).graph.edges()}
    assert links == {frozenset(p) for p in [
        ("Living Room", "Hallway"), ("Kitchen", "Hallway"), ("Living Room", "Kitchen"),
        ("Hallway", "Bedroom"), ("Hallway", "Bathroom"), ("Hallway", "Office")]}
    front = next(i for i, o in enumerate(fp.openings) if o.kind == "door" and o.start.x == o.end.x == 11.0)
    assert [label[r] for r in opening_rooms(fp)[front]] == ["Hallway"]       # its other side is outside
