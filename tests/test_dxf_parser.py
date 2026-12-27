import ezdxf

from app.parsers.dxf_parser import parse_dxf


def _write_plan(path):
    """8 x 6 m two-room plan: one interior wall with a 0.9 m door gap."""
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 6  # metres
    msp = doc.modelspace()
    for layer in ("A-WALL", "A-TEXT", "A-FURNITURE"):
        doc.layers.add(layer)

    walls = [
        ((0, 0), (8, 0)), ((8, 0), (8, 6)), ((8, 6), (0, 6)), ((0, 6), (0, 0)),
        ((4, 0), (4, 2.5)),   # lower half of the dividing wall
        ((4, 3.4), (4, 6)),   # upper half -> 0.9 m door gap between them
    ]
    for start, end in walls:
        msp.add_line(start, end, dxfattribs={"layer": "A-WALL"})

    msp.add_text("Living", height=0.3, dxfattribs={"layer": "A-TEXT"}).set_placement((2, 3))
    msp.add_text("Bedroom", height=0.3, dxfattribs={"layer": "A-TEXT"}).set_placement((6, 3))
    # Furniture must never be part of the wall network.
    msp.add_line((1, 1), (3, 2), dxfattribs={"layer": "A-FURNITURE"})

    doc.saveas(path)


def test_rooms_are_inferred_across_door_gaps(tmp_path):
    path = tmp_path / "plan.dxf"
    _write_plan(path)

    plan = parse_dxf(str(path))

    assert len(plan.rooms) == 2
    assert {room.label for room in plan.rooms} == {"Living", "Bedroom"}
    assert sorted(round(room.area_m2, 1) for room in plan.rooms) == [24.0, 24.0]
    assert all(room.inferred for room in plan.rooms)
    assert any("inferred" in warning for warning in plan.warnings)
    assert plan.bounds == (0.0, 0.0, 8.0, 6.0)


def test_units_override_and_footprint_warning(tmp_path):
    """A wrong $INSUNITS is the usual cause of a 1000x-too-big plan."""
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 6  # claims metres, coordinates are actually mm
    doc.layers.add("A-WALL")
    msp = doc.modelspace()
    for start, end in [((0, 0), (8000, 0)), ((8000, 0), (8000, 6000)),
                       ((8000, 6000), (0, 6000)), ((0, 6000), (0, 0))]:
        msp.add_line(start, end, dxfattribs={"layer": "A-WALL"})
    path = tmp_path / "mm_plan.dxf"
    doc.saveas(path)

    auto = parse_dxf(str(path))                  # 8 km across: cannot be metres
    assert auto.bounds == (0.0, 0.0, 8.0, 6.0)
    assert any("millimetres" in warning for warning in auto.warnings)

    wrong = parse_dxf(str(path), units="m")      # what a person says is not second-guessed
    assert wrong.bounds[2] > 1000
    assert any("footprint" in warning for warning in wrong.warnings)

    fixed = parse_dxf(str(path), units="mm")
    assert fixed.bounds == (0.0, 0.0, 8.0, 6.0)
    assert not any("footprint" in warning for warning in fixed.warnings)


def test_door_bridge_does_not_invent_rooms_without_walls(tmp_path):
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()
    for start, end in [((0, 0), (8, 0)), ((0, 0), (0, 6))]:  # an L, not a loop
        msp.add_line(start, end, dxfattribs={"layer": "A-WALL"})
    path = tmp_path / "open.dxf"
    doc.saveas(path)

    plan = parse_dxf(str(path))

    assert plan.rooms == []
    assert any("inferred" in warning for warning in plan.warnings)
