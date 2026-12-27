"""Traits of drawings from real offices: units that lie, walls in several leaves,
'opening' and 'header' layers, door tags, US size codes, foundations and porches."""
import ezdxf
import pytest

from app.parsers.dxf_parser import parse_dxf


def new(units):
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = units
    return doc, doc.modelspace()


def rect(msp, layer, x0, y0, x1, y1):
    msp.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], dxfattribs={"layer": layer})


def text(msp, value, x, y, height=6, layer="A-TEXT"):
    msp.add_text(value, height=height, dxfattribs={"layer": layer}).set_placement((x, y))


def lines(msp, layer, *pairs):
    for a, b in pairs:
        msp.add_line(a, b, dxfattribs={"layer": layer})


def save(doc, tmp_path):
    path = tmp_path / "plan.dxf"
    doc.saveas(path)
    return str(path)


def openings(plan, kind):
    return sorted(round(o.width_m, 2) for o in plan.openings if o.kind == kind)


@pytest.fixture
def american(tmp_path):
    """240 x 120 in, two rooms; the header says millimetres. Doors and windows are plain lines on
    A-OPENING with a lintel box on A-HEADER; only the size codes tell which is which."""
    doc, m = new(4)
    x = "xref-Winslow-08$0$"                      # the drawing's own name must not say "window"
    wall, opening, header = x + "A-WALL", x + "A-OPENING", x + "A-HEADER"
    # outer face, broken at the front door (100-136, bottom) and the window (160-220, top)
    lines(m, wall, ((0, 0), (40, 0)), ((76, 0), (240, 0)), ((240, 0), (240, 120)), ((240, 120), (220, 120)),
          ((160, 120), (0, 120)), ((0, 120), (0, 0)))
    # inner faces, 6 in thick; partition 118-122 with a 30 in door at y 40-70
    lines(m, wall, ((6, 6), (40, 6)), ((76, 6), (118, 6)), ((122, 6), (234, 6)), ((234, 6), (234, 114)),
          ((234, 114), (220, 114)), ((160, 114), (122, 114)), ((118, 114), (6, 114)), ((6, 114), (6, 6)),
          ((118, 6), (118, 40)), ((118, 70), (118, 114)), ((122, 6), (122, 40)), ((122, 70), (122, 114)))
    for box in ((40, 0, 76, 6), (160, 114, 220, 120), (118, 40, 122, 70)):
        rect(m, header, *box)
    lines(m, opening, ((160, 117), (220, 117)))
    m.add_arc((40, 6), 36, 0, 90, dxfattribs={"layer": opening})
    text(m, "3068", 50, -8)
    text(m, "5050 XO", 175, 126)
    text(m, "2668", 124, 55)                      # a pocket door: no swing drawn
    # not walls: the foundation, a porch outline and its post
    rect(m, x + "S-STEM-WALL", -2, -2, 242, 122)
    lines(m, wall, ((240, 20), (300, 20)), ((300, 20), (300, 100)), ((300, 100), (240, 100)))
    rect(m, wall, 294, 58, 298, 62)
    text(m, "%%uMASTER", 40, 70, 7)
    text(m, "%%uBEDROOM", 38, 60, 7)
    text(m, "9'4 x 9'", 40, 50, 7)
    text(m, "%%uKITCHEN", 160, 60, 7)
    text(m, "MIN. 22x30 ATTIC ACCESS", 140, 30, 4)
    return save(doc, tmp_path)


def test_impossible_units_are_corrected(american):
    plan = parse_dxf(american)
    x0, y0, x1, y1 = plan.bounds
    assert x1 - x0 == pytest.approx(6.1, abs=0.1) and y1 - y0 == pytest.approx(3.05, abs=0.1)
    assert any("inches" in w for w in plan.warnings)


def test_size_codes_tell_doors_from_windows(american):
    plan = parse_dxf(american)
    assert openings(plan, "door") == [pytest.approx(0.76, abs=0.02), pytest.approx(0.91, abs=0.02)]
    assert openings(plan, "window") == [pytest.approx(1.52, abs=0.02)]


def test_porch_posts_and_foundations_are_not_walls(american):
    plan = parse_dxf(american)
    assert max(max(w.start.x, w.end.x) for w in plan.walls) < 6.15
    assert len(plan.rooms) == 2
    assert all(0.08 < w.thickness_m < 0.17 for w in plan.walls)


def test_room_names_come_without_sizes_notes_and_codes(american):
    assert {r.label for r in parse_dxf(american).rooms} == {"Bedroom", "Kitchen"}


def test_units_given_by_the_person_are_kept(american):
    x0, _, x1, _ = parse_dxf(american, units="ft").bounds
    assert x1 - x0 > 60


@pytest.fixture
def layered(tmp_path):
    """Walls in three leaves with 1 to 25 mm between them, a garage 10 mm beside the house, and
    openings known by their tags only. 5 x 5 m house, 3 x 5 m garage."""
    doc, m = new(4)
    w = "A-WALL"

    def leaves(boxes_of):
        for lo, hi in ((0, 100), (101, 175), (200, 300)):        # brick, insulation, block
            for box in boxes_of(lo, hi):
                rect(m, w, *box)
    # bottom: door 1000-1900; top: high window 2000-3200, drawn as wall (the cut is below it)
    leaves(lambda a, b: [(b, a, 1000, b), (1900, a, 5000 - b, b)])
    leaves(lambda a, b: [(b, 5000 - b, 2000, 5000 - a), (2000, 5000 - b, 3200, 5000 - a), (3200, 5000 - b, 5000 - b, 5000 - a)])
    leaves(lambda a, b: [(a, a, b, 5000 - a)])
    leaves(lambda a, b: [(5000 - b, a, 5000 - a, 2000), (5000 - b, 2800, 5000 - a, 5000 - a)])   # door to the garage
    # garage, one leaf of 215, up-and-over door 5400-7600 at the bottom
    for box in ((5010, 0, 5400, 215), (7600, 0, 8010, 215), (7795, 215, 8010, 4785), (5010, 4785, 8010, 5000)):
        rect(m, w, *box)
    m.add_arc((1900, 300), 900, 90, 180, dxfattribs={"layer": "M-THIN"})
    for name, x, y in (("D1", 1450, -500), ("W3", 2600, 5500), ("D2", 5400, 2400), ("GD", 6500, -500)):
        text(m, name, x, y, 90)
    text(m, "D2", 3000, 1000, 90)                                # a tag inside the room
    text(m, "BED / LIVING", 2000, 2500, 90)
    text(m, "19.4 m2", 2000, 2300, 90)
    text(m, "GARAGE", 6300, 2500, 90)
    return save(doc, tmp_path)


def test_leaves_are_one_wall(layered):
    plan = parse_dxf(layered)
    house = [w for w in plan.walls if max(w.start.x, w.end.x) < 4.9]
    assert house and all(w.thickness_m == pytest.approx(0.3, abs=0.02) for w in house)
    assert len(plan.walls) <= 14


def test_layered_plan_has_its_rooms(layered):
    plan = parse_dxf(layered)
    rooms = {r.label: r.area_m2 for r in plan.rooms}
    assert set(rooms) == {"Bed / Living", "Garage"}
    assert rooms["Bed / Living"] == pytest.approx(19.4, abs=0.3)
    assert rooms["Garage"] == pytest.approx(12.7, abs=0.4)


def test_tags_tell_what_an_opening_is(layered):
    plan = parse_dxf(layered)
    assert openings(plan, "door") == [pytest.approx(v, abs=0.03) for v in (0.8, 0.9, 2.2)]
    assert openings(plan, "window") == [pytest.approx(1.2, abs=0.03)]


def test_a_shallow_closet_is_not_a_thick_wall(tmp_path):
    """20 in deep, its doors along the long side."""
    doc, m = new(1)
    for box in ((0, 0, 200, 4), (0, 0, 4, 150), (196, 0, 200, 150), (0, 146, 200, 150),   # outer walls
                (4, 24, 60, 28), (140, 24, 196, 28)):                                     # closet front
        rect(m, "A-WALL", *box)
    rect(m, "A-HEADER", 60, 24, 140, 28)
    plan = parse_dxf(save(doc, tmp_path))
    assert sorted(round(r.area_m2, 1) for r in plan.rooms) == [2.5, 14.6]
    assert all(w.thickness_m == pytest.approx(0.1, abs=0.01) for w in plan.walls)
