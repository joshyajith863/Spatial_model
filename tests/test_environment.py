"""Daylight + ventilation analysis, multi-floor buildings and IFC import."""

import io
import os

import pytest
from fastapi.testclient import TestClient

from app.analysis import radiance
from app.analysis.environment import EnvOptions, LevelData, analyse, cross, single_sided
from app.building import align_offset, floor_clusters, split_floorplan, translate_floorplan
from app.main import app
from app.mesh.builder import LevelInput, MeshOptions, build_building_scene
from app.models import NormalizedFloorplan, Opening, Point, Room, Stair, Wall


def P(x, y):
    return Point(x=x, y=y)


def rect_room(rid, label, x0, y0, x1, y1):
    return Room(id=rid, label=label, area_m2=(x1 - x0) * (y1 - y0),
                polygon=[P(x0, y0), P(x1, y0), P(x1, y1), P(x0, y1)])


def two_rooms(dx=0.0, windows=True, openable=None, stair=False):
    """Bedroom (0-4) and living (4-8), 4 m deep, door between them; windows on
    the south wall of the bedroom and the north wall of the living room."""
    walls = [Wall(start=P(0, 0), end=P(8, 0)), Wall(start=P(8, 0), end=P(8, 4)),
             Wall(start=P(8, 4), end=P(0, 4)), Wall(start=P(0, 4), end=P(0, 0)),
             Wall(start=P(4, 0), end=P(4, 4))]
    openings = [Opening(kind="door", start=P(4, 1.5), end=P(4, 2.4), width_m=0.9, wall_index=4),
                Opening(kind="door", start=P(0, 1.5), end=P(0, 2.4), width_m=0.9, wall_index=3)]
    if windows:
        openings += [
            Opening(kind="window", start=P(1, 0), end=P(3, 0), width_m=2, wall_index=0, openable=openable),
            Opening(kind="window", start=P(5, 4), end=P(7, 4), width_m=2, wall_index=2, openable=openable),
        ]
    fp = NormalizedFloorplan(
        source_format="dxf", bounds=(0, 0, 8, 4), walls=walls,
        rooms=[rect_room("r1", "Bedroom", 0, 0, 4, 4), rect_room("r2", "Living room", 4, 0, 8, 4)],
        openings=openings,
        stairs=[Stair(polygon=[P(6, 0.2), P(7, 0.2), P(7, 3.2), P(6, 3.2)], treads=14,
                      tread_depth_m=0.25, width_m=1.0, room_id="r2")] if stair else [],
    )
    return translate_floorplan(fp, dx, 0) if dx else fp


# --- formulas ---------------------------------------------------------------------

def test_ventilation_formulas_grow_with_opening_and_wind():
    o = EnvOptions()
    assert single_sided(2.0, 1.2, o) > single_sided(1.0, 1.2, o) > 0
    assert cross(1.0, 1.0, o) > single_sided(1.0, 1.2, o)
    assert cross(1.0, 1.0, EnvOptions(wind_mps=4)) == pytest.approx(2 * cross(1.0, 1.0, o))


def test_options_are_validated():
    with pytest.raises(ValueError):
        EnvOptions(climate="tropical").validate()
    with pytest.raises(ValueError):
        EnvOptions(engine="ladybug").validate()


# --- analysis ---------------------------------------------------------------------

def _rooms(report, level=0):
    return {r["room_id"]: r for r in report["levels"][level]["rooms"]}


def test_daylight_grid_and_room_results():
    report = analyse([LevelData(two_rooms())], EnvOptions(engine="builtin"))
    assert report["engine"] == "builtin"
    lv = report["levels"][0]
    assert len(lv["points"]) > 40
    rooms = _rooms(report)
    bed = rooms["r1"]["daylight"]
    assert 0.5 < bed["avg_df"] < 15
    assert bed["target_df"] == 1.0 and bed["avg_lux"] == pytest.approx(bed["avg_df"] * 100, rel=0.02)
    assert rooms["r1"]["window_to_floor"] == pytest.approx(2 * 1.2 / 16, rel=0.05)


def test_daylight_is_brighter_near_the_window():
    lv = analyse([LevelData(two_rooms())], EnvOptions(engine="builtin"))["levels"][0]
    bed = [p for p in lv["points"] if p[0] < 4]
    near = max(p[2] for p in bed if p[1] < 1)
    far = max(p[2] for p in bed if p[1] > 3)
    assert near > 2 * far


def test_no_windows_is_reported():
    report = analyse([LevelData(two_rooms(windows=False))], EnvOptions(engine="builtin"))
    room = _rooms(report)["r1"]
    assert room["daylight"]["status"] == "no window"
    assert room["ventilation"]["status"] == "no openable window"
    assert any(f["room_id"] == "r1" for f in report["findings"])


def test_fixed_glazing_lights_but_does_not_ventilate():
    report = analyse([LevelData(two_rooms(openable=0.0))], EnvOptions(engine="builtin"))
    room = _rooms(report)["r1"]
    assert room["daylight"]["avg_df"] > 0.5
    assert room["ventilation"]["status"] == "windows do not open"


def test_cross_ventilation_through_the_door():
    report = analyse([LevelData(two_rooms())], EnvOptions(engine="builtin"))
    flows = [f for f in report["flows"] if f["kind"] in ("cross", "through")]
    assert flows, report["flows"]
    assert {r["ventilation"]["mode"] for r in report["levels"][0]["rooms"]} & {"cross", "through"}


def test_two_storeys_with_stairs_get_stack_ventilation():
    levels = [LevelData(two_rooms(stair=True), 0.0, 3.0, "Ground floor"),
              LevelData(two_rooms(), 3.0, 3.0, "1st floor")]
    report = analyse(levels, EnvOptions(engine="builtin"))
    assert len(report["levels"]) == 2
    assert report["levels"][1]["elevation_m"] == 3.0
    assert report["stack"] is not None
    assert any(f["kind"] == "stack" for f in report["flows"])


# --- building model ---------------------------------------------------------------

def test_align_recovers_a_shifted_floor():
    dx, dy, how = align_offset(two_rooms(), two_rooms(dx=13))
    assert dx == pytest.approx(-13, abs=0.3) and dy == pytest.approx(0, abs=0.3)
    assert how


def test_split_a_sheet_with_two_floors():
    a, b = two_rooms(), two_rooms(dx=12)
    sheet = a.model_copy(update={
        "walls": a.walls + b.walls,
        "rooms": a.rooms + [r.model_copy(update={"id": r.id + "b"}) for r in b.rooms],
        "openings": a.openings + [o.model_copy(update={"wall_index": o.wall_index + len(a.walls)})
                                  for o in b.openings],
        "bounds": (0, 0, 20, 4),
    })
    assert len(floor_clusters(sheet)) == 2
    parts = split_floorplan(sheet)
    assert [len(p.rooms) for p in parts] == [2, 2]
    assert parts[1].bounds[0] >= 11
    assert all(o.wall_index is None or o.wall_index < len(parts[1].walls) for o in parts[1].openings)


def test_building_scene_has_level_nodes():
    scene, _ = build_building_scene([LevelInput(two_rooms(stair=True), 0, 3.0, "Ground"),
                                  LevelInput(two_rooms(), 3.0, 3.0, "First")],
                                    MeshOptions(include_roof=True))
    names = set(scene.graph.nodes)
    for n in ("L0_walls", "L1_walls", "L0_plan_origin", "L1_plan_origin", "L0_stairs", "roof"):
        assert n in names, n
    assert "L1_stairs" not in names and "L1_roof" not in names


# --- API --------------------------------------------------------------------------

def _dxf_bytes(fp: NormalizedFloorplan) -> bytes:
    import ezdxf
    doc = ezdxf.new()
    msp = doc.modelspace()
    for w in fp.walls:
        msp.add_line((w.start.x, w.start.y), (w.end.x, w.end.y), dxfattribs={"layer": "WALLS"})
    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode()


def test_environment_and_building_endpoints():
    client = TestClient(app)
    ids = []
    for dx in (0, 0.5):
        r = client.post("/api/blueprints/upload",
                        files={"file": ("plan.dxf", _dxf_bytes(two_rooms(dx=dx)), "application/dxf")})
        assert r.status_code == 200, r.text
        ids.append(r.json()["id"])
    r = client.post("/api/environment/blueprint/" + ids[0], json={"engine": "builtin"})
    assert r.status_code == 200, r.text
    assert r.json()["levels"][0]["rooms"]

    r = client.post("/api/buildings", json={"name": "test", "blueprint_ids": ids})
    assert r.status_code == 200, r.text
    b = r.json()
    assert [lv["elevation_m"] for lv in b["levels"]][0] == 0 and len(b["levels"]) == 2
    assert b["levels"][1]["elevation_m"] > 2

    r = client.patch(f"/api/buildings/{b['id']}/levels/0", json={"height_m": 3.3})
    assert r.status_code == 200 and r.json()["levels"][1]["elevation_m"] == pytest.approx(3.3)
    r = client.get(f"/api/buildings/{b['id']}/glb")
    assert r.status_code == 200 and r.content[:4] == b"glTF"
    r = client.post(f"/api/environment/building/{b['id']}", json={"engine": "builtin"})
    assert r.status_code == 200, r.text
    assert len(r.json()["levels"]) == 2
    r = client.post(f"/api/environment/building/{b['id']}", json={"climate": "arctic"})
    assert r.status_code == 422


# --- optional engines -------------------------------------------------------------

@pytest.mark.skipif(not radiance.available(), reason="Radiance (pip install pyradiance) not installed")
def test_radiance_traces_daylight():
    report = analyse([LevelData(two_rooms())], EnvOptions(engine="radiance", grid_m=1.0))
    assert report["engine"] == "radiance"
    bed = _rooms(report)["r1"]["daylight"]
    assert 0.3 < bed["avg_df"] < 20


IFC = os.environ.get("DUPLEX_IFC")


@pytest.mark.skipif(not IFC, reason="set DUPLEX_IFC to an IFC file to test the importer")
def test_parse_ifc_storeys():
    from app.parsers.ifc_parser import parse_ifc
    b = parse_ifc(IFC)
    assert len(b.storeys) >= 2
    assert all(s.floorplan.rooms and s.floorplan.walls for s in b.storeys)


@pytest.mark.parametrize("label", ["Storage", "Storage 2", "Storeroom", "Technical Room", "Terrace", "Carport"])
def test_storage_and_outdoor_rooms_need_no_daylight(label):
    from app.analysis.environment import df_target
    assert df_target(label)[0] is None
