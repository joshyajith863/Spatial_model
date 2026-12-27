"""Open questions in the chat: answered by the language model from the plan's facts."""
import json

import pytest
from fastapi.testclient import TestClient

from app.api.blueprints import BLUEPRINTS
from app.llm import answer
from app.llm import client as llm
from app.main import app
from app.parsers.example import house
from app.skg.from_floorplan import build_skg
from app.voice.assistant import Context

client = TestClient(app)


@pytest.fixture
def plan():
    bid = client.post("/api/blueprints/example").json()["id"]
    yield bid
    BLUEPRINTS.pop(bid, None)


@pytest.fixture
def model():
    """A stand-in model: says `model.says`, remembers what it was asked."""
    class Model:
        says = "It suits a couple."
        asked = []

        def __call__(self, system, prompt):
            self.asked.append((system, prompt))
            return self.says if self.says.startswith("{") else json.dumps({"answer": self.says})
    m = Model()
    m.asked = []
    llm.set_client(m)
    yield m
    llm.set_client(None)


@pytest.fixture
def off(monkeypatch):
    llm.set_client(None)
    monkeypatch.setenv("USE_LLM", "0")


def ask(bid, text, **more):
    return client.post(f"/api/voice/{bid}/ask", json={"text": text, **more}).json()


def context():
    fp = house()
    return Context(fp=fp, graph=build_skg(fp))


# --- what the model is told ----------------------------------------------------

def test_the_facts_name_every_room_with_its_size_windows_and_doors():
    ctx = context()
    said = answer.facts(ctx)
    for r in ctx.fp.rooms:
        assert r.label.lower() in said.lower()
        assert f"{r.area_m2:.1f} m2" in said
    assert "room_" not in said                       # nothing a person would not say
    assert "outside" in said and "window" in said
    assert len(said) < 3500                          # a small model on a laptop reads this


def test_rooms_with_the_same_name_can_be_told_apart():
    ctx = context()
    for r in ctx.fp.rooms[:2]:
        r.label = "Closet"
    said = answer.facts(ctx).lower()
    assert "closet (room 0)" in said and "closet (room 1)" in said


# --- what is worked out for it: a small model words well and judges badly -----------

def test_how_many_people_it_suits_is_worked_out():
    said = answer.judged(context())
    assert "1 bedroom" in said and "suits up to 2 people" in said
    ctx = context()
    next(r for r in ctx.fp.rooms if r.label == "Office").label = "Bedroom 2"
    assert "suits up to 4 people" in answer.judged(ctx)
    next(r for r in ctx.fp.rooms if r.label == "Bathroom").label = "Storage"
    assert "no bathroom" in answer.judged(ctx)


def test_a_place_for_a_desk_and_the_good_and_weak_points_are_worked_out():
    ctx = context()
    said = answer.judged(ctx)
    assert "desk or quiet work: office, bedroom" in said and "kitchen" not in said.split("desk or quiet work:")[1].split("\n")[0]
    assert "Good points:" in said and "Weak points:" in said
    next(r for r in ctx.fp.rooms if r.label == "Bedroom").area_m2 = 6.0
    assert "small bedroom" in answer.judged(ctx).split("Weak points:")[1]


def test_words_to_type_are_given_only_when_a_change_is_asked_about(plan, model):
    ask(plan, "what is a good colour for the bedroom")
    ask(plan, "how can this house be improved for old people?")
    assert "WORDS THAT WORK" not in model.asked[0][1] and "WORDS THAT WORK" in model.asked[1][1]


def test_bedrooms_are_compared_one_by_one():
    ctx = context()
    next(r for r in ctx.fp.rooms if r.label == "Office").label = "Bedroom 2"
    said = answer.judged(ctx)
    assert "main bedroom: 16.3 m2, 1 window, bathroom through the hallway" in said
    assert "bedroom 2: 14.4 m2, 1 window, bathroom through the hallway" in said
    main = next(r.id for r in ctx.fp.rooms if r.label == "Bedroom")
    assert answer.named("The main bedroom is best.", ctx.fp) == [main]


@pytest.mark.parametrize("said, kept", [
    ("The bedroom is dark because the FACTS state it has no windows.", "The bedroom is dark because it has no windows."),
    ("The FACTS state that bedroom 3 has one window.", "Bedroom 3 has one window."),
    ("According to the facts, it is fine.", "It is fine."),
    ("It is fine. The WORKED OUT section confirms it holds two cars.", "It is fine. It holds two cars.")])
def test_it_does_not_talk_about_its_notes(said, kept):
    assert answer.checked(said, "", house()) == kept


def test_the_doors_too_narrow_for_a_wheelchair_are_named():
    ctx = context()
    assert "wide enough" in answer.judged(ctx)
    for o in ctx.fp.openings:
        if o.kind == "door" and abs(o.width_m - 0.8) < 0.01:
            o.width_m = 0.7
    said = answer.judged(ctx)
    assert "bathroom (0.70 m)" in said and "wide enough" not in said


def test_the_way_from_each_bedroom_to_a_bathroom_is_worked_out():
    assert "bedroom: 16.3 m2, 1 window, bathroom through the hallway" in answer.judged(context())


def test_each_room_is_called_small_usual_or_roomy():
    ctx = context()
    assert "bedroom: 16.3 m2 (roomy)" in answer.facts(ctx)
    assert "office: 14.4 m2 (roomy)" in answer.facts(ctx)


@pytest.mark.parametrize("said, kept", [
    ("Yes. Type 'a bigger kitchen' to try it.", "Yes. Type 'a bigger kitchen' to try it."),
    ("Yes. You would need to type 'wider doors' first.", "Yes."),
    ('No. Say "remove steps".', "No."),
    ("Type \u2018a second bathroom\u2019 or '/suggest'.", "Type \u2018a second bathroom\u2019 or '/suggest'."),
    ("Type 'put a desk in the office'.", "Type 'put a desk in the office'."),
    ("It's fine, the owner's room isn't dark.", "It's fine, the owner's room isn't dark.")])
def test_only_commands_that_work_are_recommended(said, kept):
    assert answer.checked(said, "", house()) == kept


# --- questions -----------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "is this house good for a family of five", "why is the kitchen so small", "do I need a second bathroom",
    "what is a good colour for the bedroom", "should the kitchen be bigger?", "which bedroom is better for my parents",
    "is the bathroom too small", "could a wheelchair user live here", "where should I put my study desk",
    "tell me why the hall has no window", "what do you think of this plan"])
def test_a_question_is_answered_and_changes_nothing(plan, model, text):
    before = BLUEPRINTS[plan]["floorplan"].model_dump_json()
    r = ask(plan, text)
    assert r["reply"] == "It suits a couple."
    assert (r["intent"], r["understood_by"], r["changed"]) == ("question", "llm", False)
    assert BLUEPRINTS[plan]["floorplan"].model_dump_json() == before
    assert len(model.asked) == 1                     # each call takes a laptop many seconds
    assert text.rstrip("?") in model.asked[0][1]


@pytest.mark.parametrize("text, intent", [
    ("how big is the kitchen", "compute_area"), ("take me to the bedroom", "go_to"), ("a bigger kitchen", "redesign"),
    ("can we have a second bathroom?", "redesign"), ("which rooms are dark", "dark_rooms"), ("hide the roof", "roof"),
    ("what would it cost to build this", "cost"), ("which room is the biggest?", "compare"), ("hello", "chat"),
    ("thanks", "chat"), ("what is the area of the house", "total_area"), ("which rooms have poor ventilation", "dark_rooms")])
def test_what_the_rules_can_do_never_waits_for_the_model(plan, model, text, intent):
    assert ask(plan, text)["intent"] == intent
    assert model.asked == []


def test_a_question_the_rules_misread_goes_to_the_model(plan, model):
    r = ask(plan, "where is the best place for a piano")
    assert (r["intent"], r["reply"]) == ("question", "It suits a couple.")
    assert "garage" in ask(plan, "how big is the garage")["reply"].lower() and len(model.asked) == 1


def test_a_statement_the_router_calls_a_question(plan, model):
    replies = iter(['{"intent": "question"}', '{"answer": "Keep the doors wide."}'])
    llm.set_client(lambda system, prompt: next(replies))
    assert ask(plan, "my grandmother uses a walking frame")["reply"] == "Keep the doors wide."


def test_a_follow_up_knows_what_was_said(plan, model):
    ask(plan, "how big is the kitchen")
    ask(plan, "is that enough?")
    ask(plan, "why?")
    assert "how big is the kitchen" in model.asked[0][1]
    assert "It suits a couple." in model.asked[1][1]


def test_the_facts_come_first_so_the_model_reads_them_once(plan, model):
    ask(plan, "is that enough?")
    ask(plan, "is this a good plan?", room="room_1")
    a, b = (p for _, p in model.asked)
    same = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    assert same > 0.6 * len(a)


def test_rooms_the_answer_names_are_shown(plan, model):
    model.says = "The kitchen is the better place."
    rooms = {r.label: r.id for r in BLUEPRINTS[plan]["floorplan"].rooms}
    assert ask(plan, "where should breakfast be?")["actions"] == [{"type": "highlight", "rooms": [rooms["Kitchen"]]}]


# --- only true numbers -----------------------------------------------------------

@pytest.mark.parametrize("said, kept", [
    ("The kitchen is 12.4 m2. It has 2 windows.", "The kitchen is 12.4 m2. It has 2 windows."),
    ("The kitchen is about 12 square metres.", "The kitchen is about 12 square metres."),
    ("The kitchen is 19 m2. It gets good light.", "It gets good light."),
    ("It would cost 45 lakh. The hall is narrow.", "The hall is narrow."),
    ("The hall is 99 m wide.", ""),
    ("**Yes.** It is fine.\n- Good light", "Yes. It is fine. Good light")])
def test_a_measure_that_is_not_in_the_facts_is_not_repeated(said, kept):
    assert answer.checked(said, "- kitchen: 12.4 m2, 3.1 x 4.0 m, 2 windows", house()) == kept


def test_only_invented_numbers_means_no_answer(plan, model):
    model.says = "The hall is 99 m wide."
    r = ask(plan, "is the hall wide enough for a pram?")
    assert "99" not in r["reply"] and r["intent"] == "question"


# --- without a model ---------------------------------------------------------------

@pytest.mark.parametrize("text", ["why is the kitchen so small", "what is a good colour for the bedroom", "is this a good house?"])
def test_without_a_model_it_says_what_is_missing(plan, off, text):
    r = ask(plan, text)
    assert "language model" in r["reply"] and "Ollama" in r["reply"]
    assert not r["changed"]


def test_a_model_that_does_not_answer_is_said(plan):
    def broken(system, prompt):
        raise TimeoutError("timed out")
    llm.set_client(broken)
    try:
        assert "did not answer" in ask(plan, "is this a good house?")["reply"]
    finally:
        llm.set_client(None)


def test_biggest_and_smallest_without_a_model(plan, off):
    rooms = sorted(BLUEPRINTS[plan]["floorplan"].rooms, key=lambda r: r.area_m2)
    assert rooms[-1].label.lower() in ask(plan, "which room is the biggest?")["reply"].lower()
    assert rooms[0].label.lower() in ask(plan, "what is the smallest room")["reply"].lower()
    r = ask(plan, "which is the largest bedroom")
    assert "bedroom" in r["reply"].lower() and r["actions"][0]["type"] == "highlight"
