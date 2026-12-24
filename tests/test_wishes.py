"""Reading what someone wants changed about the house."""
import json

import pytest

from app.analysis.wishes import WishError, read
from app.llm import client as llm
from app.parsers.example import house


def short(text, fp=None):
    found = read(text, fp or house())
    return found and [(w.do, *w.rooms, *([w.kind] if w.kind else [])) for w in found.wishes]


@pytest.mark.parametrize("text, wanted", [
    ("make the kitchen bigger", [("bigger", "room_1")]),
    ("I want a bigger kitchen and a second bathroom", [("bigger", "room_1"), ("add", "Bathroom")]),
    ("Make the kitchen and the living room bigger", [("bigger", "room_1"), ("bigger", "room_0")]),
    ("a bigger kitchen and bedroom, please", [("bigger", "room_1"), ("bigger", "room_3")]),
    ("the hallway should be smaller", [("smaller", "room_2")]),
    ("add a bedroom", [("add", "Bedroom")]),
    ("I need two more bedrooms", [("add", "Bedroom"), ("add", "Bedroom")]),
    ("we want 3 bedrooms", [("add", "Bedroom"), ("add", "Bedroom")]),
    ("give me a study", [("add", "Office")]),
    ("add a toilet next to the living room", [("add", "room_0", "WC")]),
    ("an ensuite for the bedroom", [("add", "room_3", "Bathroom")]),
    ("open up the kitchen and the living room", [("join", "room_1", "room_0")]),
    ("remove the wall between the kitchen and the living room", [("join", "room_1", "room_0")]),
    ("open plan kitchen", [("join", "room_1", "room_0")]),
    ("get rid of the office", [("remove", "room_5")]),
    ("turn the office into a bedroom", [("become", "room_5", "Bedroom")]),
    ("turn the office into a bedroom and make it bigger", [("become", "room_5", "Bedroom"), ("bigger", "room_5")]),
    ("the kitchen is too small", [("bigger", "room_1")]),
    ("swap the kitchen and the office", [("swap", "room_1", "room_5")]),
    ("bigger kitchen but keep the living room", [("bigger", "room_1"), ("keep", "room_0")]),
])
def test_plain_wishes(text, wanted):
    assert short(text) == wanted


@pytest.mark.parametrize("text, m2, more", [
    ("make the kitchen 22 m2", 22.0, None),
    ("kitchen at least 22 square metres", 22.0, None),
    ("make the kitchen 3 m² bigger", None, 3.0),
    ("make the kitchen 20% bigger", None, 18.24 * 0.2),
    ("make the kitchen 215 sq ft", 215 * 0.092903, None),
])
def test_sizes(text, m2, more):
    w, = read(text, house()).wishes
    assert w.do == "bigger" and w.rooms == ["room_1"]
    assert w.to_m2 == pytest.approx(m2, abs=0.01) if m2 else w.to_m2 is None
    assert w.by_m2 == pytest.approx(more, abs=0.01) if more else w.by_m2 is None


def test_a_size_below_the_present_one_means_smaller():
    assert short("make the living room 25 m2") == [("smaller", "room_0")]


@pytest.mark.parametrize("text", [
    "make the sofa bigger", "put a bed in the bedroom", "how big is the kitchen", "take me to the kitchen",
    "add a door to the bedroom", "room 3 is the sauna", "the office is a bedroom", "remove it", "show me sofas",
    "is the bedroom well ventilated", "delete room 5", "what is the cost of a new kitchen", "hide the roof",
    "make the kitchen floor wood", "rooms 1 and 2 are one bathroom", "the hall is the exit", "bedroom", "the kitchen"])
def test_other_sentences_are_left_to_the_rest_of_the_app(text):
    assert read(text, house()) is None


def test_a_room_that_is_not_there_is_named():
    with pytest.raises(WishError, match="no sauna"):
        read("make the sauna bigger", house())


def test_the_model_reads_what_the_rules_cannot():
    asked = "cook more comfortably for our big family"
    assert read(asked, house(), sure=True) is None
    llm.set_client(lambda system, prompt: json.dumps(
        {"wishes": [{"do": "bigger", "room": "kitchen"}, {"do": "fly", "room": "roof"}, {"do": "add", "kind": "Pantry"}]}))
    try:
        found = read(asked, house(), sure=True)
        assert [(w.do, w.rooms, w.kind) for w in found.wishes] == [("bigger", ["room_1"], None), ("add", [], "Pantry")]
        assert found.by == "llm"
        assert read("take me to the kitchen", house()) is None      # not asked for: rules only
    finally:
        llm.set_client(None)
