"""Built-in wardrobes: read from the drawing, stood up in 3D, removable."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("shapely")

from app.cv.cabinets import detect_cabinets
from app.edits import apply_ops
from app.mesh.builder import MeshOptions, build_scene
from app.models import Cabinet, NormalizedFloorplan, Point, Room, Wall

PPM, H = 50.0, 400  # 50 px per metre, image 400 px tall


def _m(x, y):
    return Point(x=x / PPM, y=(H - y) / PPM)


def _room_plan():
    # A 5 x 6 m room; the wall along the top is at y=50 px.
    walls = [Wall(start=_m(50, 50), end=_m(300, 50), thickness_m=0.2),
             Wall(start=_m(300, 50), end=_m(300, 350), thickness_m=0.2),
             Wall(start=_m(300, 350), end=_m(50, 350), thickness_m=0.2),
             Wall(start=_m(50, 350), end=_m(50, 50), thickness_m=0.2)]
    room = Room(id="room_0", polygon=[_m(55, 55), _m(295, 55), _m(295, 345), _m(55, 345)], area_m2=26.0)
    return NormalizedFloorplan(source_format="raster", bounds=(0, 0, 8, 8), walls=walls,
                               rooms=[room], pixels_per_meter=PPM)


def _image():
    img = np.full((H, 400, 3), 231, np.uint8)      # room fill
    for (a, b) in [((50, 50), (300, 50)), ((300, 50), (300, 350)), ((300, 350), (50, 350)), ((50, 350), (50, 50))]:
        cv2.line(img, a, b, (50, 50, 50), 10)
    return img


def test_row_of_cabinet_cells_against_a_wall_is_a_wardrobe():
    img = _image()
    # Three 0.8 m units, 0.6 m deep, against the top wall (its face at y=55).
    cv2.rectangle(img, (80, 55), (200, 85), (255, 255, 255), -1)
    cv2.rectangle(img, (80, 55), (200, 85), (90, 90, 90), 1)
    for x in (120, 160):
        cv2.line(img, (x, 55), (x, 85), (90, 90, 90), 1)
    found = detect_cabinets(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), _room_plan(), PPM)
    assert len(found) == 1
    cab = found[0]
    assert cab.units == 3 and 2.2 <= cab.width_m <= 2.5 and 0.5 <= cab.depth_m <= 0.7
    assert cab.room_id == "room_0"


def test_a_bed_in_the_middle_of_the_room_is_not_a_wardrobe():
    img = _image()
    cv2.rectangle(img, (120, 150), (160, 250), (90, 90, 90), 1)   # 0.8 x 2 m box
    cv2.line(img, (120, 150), (160, 250), (90, 90, 90), 1)          # with a diagonal
    assert detect_cabinets(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), _room_plan(), PPM) == []


def _with_cabinet():
    fp = _room_plan()
    fp.cabinets = [Cabinet(polygon=[Point(x=1.6, y=6.3), Point(x=4.0, y=6.3), Point(x=4.0, y=6.9),
                                    Point(x=1.6, y=6.9)], width_m=2.4, depth_m=0.6, units=3)]
    return fp


def test_wardrobe_stands_up_in_3d():
    scene, warnings = build_scene(_with_cabinet(), MeshOptions())
    assert "cabinets" in scene.geometry
    lo, hi = scene.geometry["cabinets"].bounds
    assert hi[1] - lo[1] == pytest.approx(2.1, abs=0.01)
    assert any("wardrobe" in w for w in warnings)
    scene, _ = build_scene(_with_cabinet(), MeshOptions(include_cabinets=False))
    assert "cabinets" not in scene.geometry


def test_a_wrong_wardrobe_can_be_removed():
    fp = _with_cabinet()
    result = apply_ops(fp, [{"op": "delete_cabinet", "cabinet": 0}])
    assert fp.cabinets == [] and result.changed == 1
