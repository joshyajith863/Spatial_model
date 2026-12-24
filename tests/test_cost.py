"""The building cost estimate for Kerala (app/cost)."""
import json

import pytest
from fastapi.testclient import TestClient

from app.cost import estimate as est
from app.cost import places, scrape, words
from app.cost.estimate import CostError, Settings, estimate
from app.main import app
from app.models import NormalizedFloorplan
from app.parsers.example import house

client = TestClient(app)
LEVELS = [(house(), 2.7)]


@pytest.fixture(autouse=True)
def shipped_rates(monkeypatch, tmp_path):
    monkeypatch.setattr(est, "UPDATED", tmp_path / "rates.json")


def say(text, job=None):
    return words.read(text, {} if job is None else job, LEVELS)


# --- the sum ----------------------------------------------------------------------------

def test_shipped_rates_are_complete():
    rates = est.load()
    assert set(rates["prices"]) == set(scrape.GOV_ROWS)
    assert set(rates["figures"]) == set(scrape.FIGURES) and all(rates["figures"].values())
    for wage in est.WAGES:
        assert set(scrape.DISTRICTS) < set(rates["prices"][wage])       # every district
    for figures in rates["figures"].values():
        assert all(f["low"] <= f["high"] and f["source"] in rates["sources"] for f in figures)


@pytest.mark.parametrize("finish", est.FINISHES)
@pytest.mark.parametrize("district", [None, *scrape.DISTRICTS])
def test_estimate_stays_with_the_published_range_and_adds_up(finish, district):
    r = estimate(LEVELS, Settings(finish=finish, district=district))
    low, _, high = est._range(est.load(), f"rate.{finish}")
    assert low * 0.95 <= r["per_sqft"] <= high * 1.05
    assert r["low"] < r["total"] < r["high"]
    parts = r["labour"]["cost"] + r["materials"]["cost"] + r["other"]["cost"] + r["transport"]["cost"]
    assert parts == pytest.approx(r["total"], abs=10)
    assert sum(t["cost"] for t in r["labour"]["trades"]) == pytest.approx(r["labour"]["cost"], abs=10)
    assert "labour and transportation may vary" in r["vary"]


def test_measures_the_plan():
    size = est.measure(LEVELS)
    assert size["built_m2"] == pytest.approx(119.8, abs=0.5)
    assert size["floor_m2"] == pytest.approx(104.2, abs=0.5)
    assert 30 < size["wall_m3"] < 45 and size["bath_wall_m2"] > 10
    assert est.measure(LEVELS * 2)["built_m2"] == pytest.approx(2 * size["built_m2"])


def test_own_figures():
    plain = estimate(LEVELS)
    transport = estimate(LEVELS, Settings(transport=25000))
    assert transport["total"] == plain["total"] + 25000 and transport["low"] == plain["low"] + 25000
    assert estimate(LEVELS, Settings(labour_total=500000))["labour"]["cost"] == pytest.approx(500000, abs=5)
    per = estimate(LEVELS, Settings(labour_rate=400))["labour"]
    assert per["per_sqft"] == 400 and per["from"] == "yours"
    dear = estimate(LEVELS, Settings(prices={"cement": 500}))
    assert dear["total"] > plain["total"]
    assert next(m for m in dear["materials"]["items"] if m["key"] == "cement")["from"] == "yours"
    fixed = estimate(LEVELS, Settings(rate=2300, transport=10000))
    assert fixed["total"] == pytest.approx(2300 * fixed["area_sqft"] + 10000, rel=0.001) and fixed["low"] == fixed["high"]
    assert "less than labour and materials" in estimate(LEVELS, Settings(rate=900))["warnings"][0]


def test_higher_wages_cost_more_and_a_price_missing_in_a_district_uses_the_average():
    assert estimate(LEVELS, Settings(district="TSR"))["labour"]["cost"] > estimate(LEVELS, Settings(district="PTA"))["labour"]["cost"]
    bricks = estimate(LEVELS, Settings(district="EKM", wall="brick"))["materials"]["items"]
    assert next(m for m in bricks if m["key"] == "brick")["from"] == "state"


def test_empty_plan():
    with pytest.raises(CostError):
        estimate([(NormalizedFloorplan(source_format="dxf", bounds=(0, 0, 1, 1), rooms=[], walls=[]), 2.7)])


# --- words ---------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["\\estimate", "/estimate", "estimate", "estimate the cost of the total building", "how much will this house cost",
                                  "what is the building cost", "give me a rough estimate", "What would it cost?"])
def test_asking(text):
    done = say(text)
    assert done.result["total"] > 0 and "may vary" in done.reply


@pytest.mark.parametrize("text, field, value", [
    ("transport is 20,000", "transport", 20000), ("transportation charges are 1.5 lakh", "transport", 150000),
    ("3 trips at 4500", "transport", 13500), ("no transport", "transport", 0), ("transport is 2000 per trip for 5 trips", "transport", 10000),
    ("labour is 480 per sq ft", "labour_rate", 480), ("labour is 6 lakh", "labour_total", 600000),
    ("the builder's rate is 2300 per sq ft", "rate", 2300), ("basic finish", "finish", "basic"),
    ("the walls are laterite", "wall", "laterite"), ("the site is in Trivandrum", "district", "TVM"), ("the site is in Sulthan Bathery", "district", "WYD"),
])
def test_telling(text, field, value):
    job = {}
    assert say(text, job).result
    assert getattr(job["cost"], field) == value


@pytest.mark.parametrize("text, item, price", [
    ("cement is 400 a bag", "cement", 400), ("steel is 68000 a tonne", "steel", 68), ("steel is 70", "steel", 70),
    ("sand is 65 per cft", "sand", 2295.4), ("m sand is 5000 per 100 cft", "sand", 1765.7), ("20 mm metal is 2000 per m3", "aggregate", 2000),
    ("bricks are 9000 per 1000", "brick", 9), ("tiles are 80 per sq ft", "vitrified", 861.1), ("mason wage is 1300 a day", "mason", 1300),
])
def test_prices_in_the_units_people_use(text, item, price):
    job = {}
    assert say(text, job)
    assert job["cost"].prices[item] == pytest.approx(price, rel=0.001)


def test_everything_in_one_sentence():
    job = {}
    say("/estimate in kochi with premium finish, transport 20000 and labour 450 per sq ft", job)
    s = job["cost"]
    assert (s.district, s.near, s.finish, s.transport, s.labour_rate) == ("EKM", "Kochi", "premium", 20000, 450)
    say("use the published prices", job)
    assert job["cost"].transport is None and job["cost"].labour_rate is None and job["cost"].district == "EKM"


@pytest.mark.parametrize("text", ["the sofa is 210 cm wide", "how much is the sofa", "the tiles are 30 x 30 cm", "take me to the kitchen",
                                  "room 2 is the kitchen", "use the brick wallpaper on the living room walls", "standard quality", "how big is the house",
                                  "what is the total area", "scale is 50 pixels per metre", "floor height is 3 m", "textured walls", "undo",
                                  "the house is dark", "move it left 50 cm", "is the bedroom well ventilated"])
def test_other_sentences_are_left_alone(text):
    assert say(text) is None


def test_only_kerala():
    for text in ("estimate in mumbai", "estimate for a house in dubai"):
        done = say(text)
        assert done.result is None and "only have rates for Kerala" in done.reply


# --- places -----------------------------------------------------------------------------------

@pytest.mark.parametrize("lat, lon, district", [(9.98, 76.28, "EKM"), (8.50, 76.95, "TVM"), (11.66, 76.26, "WYD"), (12.50, 74.99, "KSD"), (9.60, 77.16, "IDK"),
                                                (10.99, 76.96, None), (12.97, 77.59, None), (8.18, 77.43, None), (51.5, 0.0, None)])
def test_district_from_position(lat, lon, district):
    assert places.by_position(lat, lon)[0] == district


def test_every_place_has_a_known_district():
    assert all(d in scrape.DISTRICTS or d == "" for _, d, _, _ in places._towns())
    assert {d for _, d, _, _ in places._towns() if d} == set(scrape.DISTRICTS)


# --- reading the pages ---------------------------------------------------------------------------

def test_finds_numbers_in_a_page():
    page = "<table><tr><td>Basic</td><td><b>₹1,800</b> – ₹2,200</td></tr></table><p><strong>Labour</strong>: around 15 – 20%.</p><script>Basic | 1 - 2</script>"
    text = scrape.plain(page)
    assert scrape.find_range(text, "Basic |") == (1800, 2200)
    assert scrape.find_range(text, "Labour: around") == (15, 20)
    assert scrape.find_range(text, "Premium |") is None


def test_update_offline_keeps_the_old_rates():
    def down(url):
        raise OSError("no network")
    before = est.load()
    r = est.update(down)
    assert not r["reached"] and not r["changed"] and est.load() == before and not est.UPDATED.exists()


def test_update_takes_new_numbers_but_not_absurd_ones():
    pages = {u: "<p>nothing</p>" for _, _, u in scrape.GUIDES.values()}
    pages[scrape.GUIDES["areena"][2]] = "<td>Basic</td><td>₹1,900 – ₹2,400</td><td>Premium</td><td>₹28 – ₹40</td>"

    def get(url):
        if url in pages:
            return pages[url].encode()
        raise OSError
    new, missed = scrape.scrape(est.load(), get)
    pick = lambda what: next(f for f in new["figures"][what] if f["source"] == "areena")  # noqa: E731
    assert pick("rate.basic")["high"] == 2400
    assert pick("rate.premium")["low"] == 2800 and "rate.premium at areenaliving.com" in missed
    assert new["prices"] == est.load()["prices"]


# --- the API and the chat ----------------------------------------------------------------------------

def test_api_and_chat():
    plan = client.post("/api/blueprints/example").json()["id"]
    r = client.post(f"/api/voice/{plan}/ask", json={"text": "estimate"}).json()
    assert r["intent"] == "cost" and r["result"]["total"] == client.get(f"/api/cost/{plan}").json()["total"]
    here = client.post(f"/api/cost/{plan}/here", json={"lat": 9.98, "lon": 76.28}).json()
    assert here["result"]["place"] == "Ernakulam" and "9.98" not in json.dumps(here)
    away = client.post(f"/api/cost/{plan}/here", json={"lat": 28.6, "lon": 77.2}).json()
    assert away["result"] is None
    assert client.get(f"/api/cost/{plan}").json()["place"] == "Ernakulam"
    assert client.put(f"/api/cost/{plan}", json={"finish": "gold"}).status_code == 422
    assert client.get("/api/cost/nope").status_code == 404
    assert client.get("/api/cost/rates").json()["sources"]


def test_a_building_counts_every_floor():
    a, b = (client.post("/api/blueprints/example").json()["id"] for _ in range(2))
    one = client.get(f"/api/cost/{a}").json()
    client.post("/api/buildings", json={"name": "Two", "blueprint_ids": [a, b]}).raise_for_status()
    for floor in (a, b):
        two = client.get(f"/api/cost/{floor}").json()
        assert two["floors"] == 2 and two["area_sqft"] == pytest.approx(2 * one["area_sqft"], abs=2)
