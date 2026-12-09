import pytest

pytest.importorskip("fastapi")
pytest.importorskip("shapely")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from shapely.geometry import Polygon

from app.main import app
from app.skg import store
from app.skg.engine import SpatialKnowledgeGraph

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_static_mount_exists():
    # regression: app used to crash at import if app/static was missing
    assert client.get("/static/viewer.html").status_code == 200


def _stored_graph():
    g = SpatialKnowledgeGraph()
    g.add_room("kitchen", Polygon([(0, 0), (2, 0), (2, 2), (0, 2)]), label="Kitchen")
    g.add_room("hall", Polygon([(2, 0), (3, 0), (3, 2), (2, 2)]), label="Hall")
    g.add_door("kitchen", "hall", 0.9)
    store.save("t1", g)
    return g


def test_query_roundtrip():
    _stored_graph()

    r = client.post("/api/query/", json={"blueprint_id": "t1", "text": "area of kitchen"})
    assert r.status_code == 200 and r.json()["result"]["area_m2"] == pytest.approx(4.0)

    r = client.post("/api/query/", json={"blueprint_id": "t1", "text": "path from kitchen to hall"})
    assert r.json()["result"]["path"] == ["kitchen", "hall"]


def test_query_errors():
    assert client.post("/api/query/", json={"blueprint_id": "nope", "text": "area of kitchen"}).status_code == 404
    assert client.post("/api/query/", json={"blueprint_id": "t1", "text": "gibberish"}).status_code == 422


def test_confirm_builds_graph_for_queries():
    # end-to-end: a stored draft becomes queryable once confirmed
    from app.api.blueprints import BLUEPRINTS
    from app.mesh.builder import sample_floorplan

    bp_id = "bp-confirm-test"
    BLUEPRINTS[bp_id] = {"filename": "sample.dxf", "path": "", "status": "draft_ready",
                         "floorplan": sample_floorplan(), "graph": None}

    assert client.post(f"/api/blueprints/{bp_id}/confirm").status_code == 200
    r = client.post("/api/query/", json={"blueprint_id": bp_id, "text": "area of kitchen"})
    assert r.status_code == 200
    assert r.json()["result"]["area_m2"] == pytest.approx(20.0)


def test_confirm_without_floorplan_conflicts():
    from app.api.blueprints import BLUEPRINTS

    BLUEPRINTS["bp-empty"] = {"filename": "x.dxf", "path": "", "status": "draft_ready",
                              "floorplan": None, "graph": None}
    assert client.post("/api/blueprints/bp-empty/confirm").status_code == 409


def test_rejects_bad_extension():
    r = client.post("/api/blueprints/upload", files={"file": ("x.exe", b"abc")})
    assert r.status_code == 415


def test_upload_traversal_filename_leaves_no_file(tmp_path):
    # regression: client filename like "../../evil.png" must not escape data/uploads.
    # Raster uploads are now valid, so the endpoint answers 422 (garbage bytes)
    # instead of 415 — what matters is that no file lands outside data/uploads.
    from pathlib import Path

    r = client.post("/api/blueprints/upload", files={"file": ("../../evil.png", b"\x89PNG")})
    assert r.status_code in (415, 422)
    assert list(Path("data").glob("**/evil.png")) == []


def _plan_png(tmp_path):
    """A walled box with one internal wall: enough for the OpenCV path."""
    import cv2
    import numpy as np

    image = np.full((400, 600, 3), 255, np.uint8)
    cv2.rectangle(image, (40, 40), (560, 360), (0, 0, 0), 12)
    cv2.line(image, (300, 40), (300, 360), (0, 0, 0), 10)
    path = tmp_path / "plan.png"
    cv2.imwrite(str(path), image)
    return path


def test_upload_engine_opencv_has_no_openings(tmp_path):
    plan = _plan_png(tmp_path)
    r = client.post(
        "/api/blueprints/upload?engine=opencv&pixels_per_meter=100",
        files={"file": (plan.name, plan.read_bytes(), "image/png")},
    )
    assert r.status_code == 200
    floorplan = r.json()["floorplan"]
    assert floorplan["walls"]
    assert floorplan["openings"] == []      # OpenCV path knows no doors/windows
    assert floorplan["source_format"] == "raster"


def test_upload_rejects_unknown_engine(tmp_path):
    plan = _plan_png(tmp_path)
    r = client.post(
        "/api/blueprints/upload?engine=magic",
        files={"file": (plan.name, plan.read_bytes(), "image/png")},
    )
    assert r.status_code == 422


# --- Scale calibration (Phase 2) --------------------------------------------
def _upload_plan(tmp_path, pixels_per_meter: int = 100):
    plan = _plan_png(tmp_path)
    response = client.post(
        f"/api/blueprints/upload?engine=opencv&pixels_per_meter={pixels_per_meter}",
        files={"file": (plan.name, plan.read_bytes(), "image/png")},
    )
    assert response.status_code == 200
    return response.json()


def test_upload_records_the_scale(tmp_path):
    body = _upload_plan(tmp_path, 100)
    assert body["floorplan"]["pixels_per_meter"] == 100


def test_calibrate_two_points_rescales_geometry(tmp_path):
    body = _upload_plan(tmp_path, 100)
    blueprint_id = body["id"]
    before = body["floorplan"]

    # measured on the image: 200 px is really 1 m -> 200 px/m, so lengths halve
    response = client.post(
        f"/api/blueprints/{blueprint_id}/calibrate",
        json={"pixel_a": [0, 0], "pixel_b": [200, 0], "distance_m": 1.0},
    )
    assert response.status_code == 200
    after = response.json()["floorplan"]

    assert after["pixels_per_meter"] == pytest.approx(200)
    assert after["bounds"][2] == pytest.approx(before["bounds"][2] / 2, rel=1e-6)
    assert after["rooms"], "the synthetic box should produce rooms"
    assert after["rooms"][0]["area_m2"] == pytest.approx(
        before["rooms"][0]["area_m2"] / 4, rel=1e-3
    )
    assert any("Scale calibrated" in w for w in after["warnings"])
    assert not any(w.startswith("Scale uncalibrated") for w in after["warnings"])


def test_calibrate_rebuilds_a_confirmed_graph(tmp_path):
    body = _upload_plan(tmp_path, 100)
    blueprint_id = body["id"]
    room_id = body["floorplan"]["rooms"][0]["id"]

    assert client.post(f"/api/blueprints/{blueprint_id}/confirm").status_code == 200
    before = store.get(blueprint_id).room_geometry[room_id].area
    assert before > 0

    # 300 px == 1 m -> 300 px/m, so areas shrink by (100/300)²
    response = client.post(
        f"/api/blueprints/{blueprint_id}/calibrate",
        json={"pixel_a": [0, 0], "pixel_b": [300, 0], "distance_m": 1.0},
    )
    assert response.status_code == 200

    after = store.get(blueprint_id).room_geometry[room_id].area
    assert after == pytest.approx(before * (100 / 300) ** 2, rel=1e-6)


def test_calibrate_requires_a_measurement(tmp_path):
    body = _upload_plan(tmp_path)
    response = client.post(f"/api/blueprints/{body['id']}/calibrate", json={})
    assert response.status_code == 422


def test_calibrate_accepts_a_printed_dimension(tmp_path):
    body = _upload_plan(tmp_path, 100)
    response = client.post(
        f"/api/blueprints/{body['id']}/calibrate",
        json={"pixel_a": [0, 0], "pixel_b": [200, 0], "distance_text": "1 m"},
    )
    assert response.status_code == 200
    assert response.json()["floorplan"]["pixels_per_meter"] == pytest.approx(200)


def test_calibrate_rejects_unreadable_dimension_text(tmp_path):
    body = _upload_plan(tmp_path)
    response = client.post(
        f"/api/blueprints/{body['id']}/calibrate",
        json={"pixel_a": [0, 0], "pixel_b": [200, 0], "distance_text": "A4"},
    )
    assert response.status_code == 422
    assert "Could not read a length" in response.json()["detail"]


def test_dimensions_endpoint_returns_parsed_lengths(tmp_path, monkeypatch):
    import app.api.blueprints as blueprints_module
    from app.cv import ocr as ocr_module
    from app.cv.ocr import OCRResult, TextDetection

    class FakeOCR:
        def read(self, path):  # noqa: ARG002 - interface match
            return OCRResult(image_size=(600, 400), detections=[
                TextDetection(text="10'-6\"", confidence=0.95,
                              box=[(100, 100), (200, 100), (200, 120), (100, 120)]),
                TextDetection(text="A4", confidence=0.99,
                              box=[(0, 0), (20, 0), (20, 10), (0, 10)]),
            ])

    monkeypatch.setattr(ocr_module, "get_ocr", lambda lang="en": FakeOCR())
    monkeypatch.setattr(blueprints_module, "ocr_available", lambda: True)

    body = _upload_plan(tmp_path)
    response = client.get(f"/api/blueprints/{body['id']}/dimensions")
    assert response.status_code == 200
    data = response.json()
    assert [d["text"] for d in data["dimensions"]] == ["10'-6\""]
    assert data["dimensions"][0]["value_m"] == pytest.approx(3.2004)


def test_calibrate_rejects_unknown_blueprint():
    response = client.post(
        "/api/blueprints/nope/calibrate", json={"pixels_per_meter": 50}
    )
    assert response.status_code == 404


# --- Human verification edits (Phase 5) -------------------------------------
def test_patch_renames_a_room_and_rebuilds_the_graph(tmp_path):
    body = _upload_plan(tmp_path)
    blueprint_id = body["id"]
    assert client.post(f"/api/blueprints/{blueprint_id}/confirm").status_code == 200

    response = client.patch(
        f"/api/blueprints/{blueprint_id}",
        json={"rooms": [{"id": "room_0", "label": "Kitchen"}]},
    )
    assert response.status_code == 200
    floorplan = response.json()["floorplan"]
    assert next(r for r in floorplan["rooms"] if r["id"] == "room_0")["label"] == "Kitchen"
    assert any("Manual edits" in w for w in floorplan["warnings"])

    query = client.post(
        "/api/query/",
        json={"blueprint_id": blueprint_id, "text": "area of the kitchen"},
    )
    assert query.status_code == 200
    assert query.json()["result"]["room"] == "room_0"


def test_patch_deletes_a_room_from_floorplan_and_graph(tmp_path):
    body = _upload_plan(tmp_path)
    blueprint_id = body["id"]
    assert client.post(f"/api/blueprints/{blueprint_id}/confirm").status_code == 200

    response = client.patch(
        f"/api/blueprints/{blueprint_id}",
        json={"rooms": [{"id": "room_1", "delete": True}]},
    )
    assert response.status_code == 200
    assert all(r["id"] != "room_1" for r in response.json()["floorplan"]["rooms"])
    assert "room_1" not in store.get(blueprint_id).graph.nodes


def test_patch_marks_exits_and_egress_uses_them(tmp_path):
    body = _upload_plan(tmp_path)
    blueprint_id = body["id"]

    response = client.patch(
        f"/api/blueprints/{blueprint_id}",
        json={"exits": ["room_0"]},
    )
    assert response.status_code == 200
    assert response.json()["floorplan"]["exits"] == ["room_0"]

    assert client.post(f"/api/blueprints/{blueprint_id}/confirm").status_code == 200
    result = store.get(blueprint_id).check_egress("room_1")
    assert result["provisional_exits"] is False
    assert result["path"][-1] == "room_0"


def test_patch_removes_a_wrong_opening(tmp_path):
    from app.api.blueprints import BLUEPRINTS
    from app.models import Opening, Point

    body = _upload_plan(tmp_path)
    blueprint_id = body["id"]
    BLUEPRINTS[blueprint_id]["floorplan"].openings = [
        Opening(kind="door", start=Point(x=3.0, y=2.0),
                end=Point(x=3.0, y=2.9), width_m=0.9)
    ]

    response = client.patch(
        f"/api/blueprints/{blueprint_id}",
        json={"delete_openings": [0]},
    )
    assert response.status_code == 200
    assert response.json()["floorplan"]["openings"] == []


def test_patch_validates_ids_and_indexes(tmp_path):
    body = _upload_plan(tmp_path)
    blueprint_id = body["id"]

    unknown_room = client.patch(
        f"/api/blueprints/{blueprint_id}",
        json={"rooms": [{"id": "nope", "label": "X"}]},
    )
    assert unknown_room.status_code == 422

    bad_index = client.patch(
        f"/api/blueprints/{blueprint_id}", json={"delete_openings": [5]}
    )
    assert bad_index.status_code == 422

    unknown_exit = client.patch(
        f"/api/blueprints/{blueprint_id}", json={"exits": ["nope"]}
    )
    assert unknown_exit.status_code == 422


def test_patch_rejects_unknown_blueprint():
    assert client.patch("/api/blueprints/nope", json={}).status_code == 404


# --- GLB alias / HUD / egress report ----------------------------------------
def test_glb_alias_returns_glb_bytes(tmp_path):
    body = _upload_plan(tmp_path)
    response = client.get(f"/api/blueprints/{body['id']}/glb")
    assert response.status_code == 200
    assert response.headers["content-type"] == "model/gltf-binary"
    assert response.content[:4] == b"glTF"


def test_hud_returns_the_last_query_path(tmp_path):
    body = _upload_plan(tmp_path)
    blueprint_id = body["id"]
    assert client.post(f"/api/blueprints/{blueprint_id}/confirm").status_code == 200

    assert client.get(f"/api/blueprints/{blueprint_id}/hud").status_code == 404

    query = client.post(
        "/api/query/",
        json={"blueprint_id": blueprint_id, "text": "path from room_0 to room_1"},
    )
    assert query.status_code == 200
    expected = query.json()["result"]["path"]

    hud = client.get(f"/api/blueprints/{blueprint_id}/hud")
    assert hud.status_code == 200
    data = hud.json()
    assert data["path"] == expected
    assert data["query"] == "path from room_0 to room_1"
    assert {room["id"] for room in data["rooms"]} >= {"room_0", "room_1"}
    assert data["rooms"][0]["polygon"]


def test_egress_report_routes_every_room(tmp_path):
    body = _upload_plan(tmp_path)
    blueprint_id = body["id"]
    assert client.get(f"/api/blueprints/{blueprint_id}/egress").status_code == 409

    assert client.post(f"/api/blueprints/{blueprint_id}/confirm").status_code == 200
    response = client.get(f"/api/blueprints/{blueprint_id}/egress")
    assert response.status_code == 200
    report = response.json()

    assert {room["room_id"] for room in report["rooms"]} == {"room_0", "room_1"}
    assert all(room["reachable"] for room in report["rooms"])
    assert report["provisional_exits"] is True
    assert report["narrow_doors"] == []
    assert any("assumption" in line for line in report["basis"])


def test_viewer_loads_vendored_three_assets():
    from pathlib import Path

    html = Path("app/static/viewer.html").read_text(encoding="utf-8")
    assert "cdn.jsdelivr" not in html
    assert '"/static/vendor/three/three.module.js"' in html

    vendor = Path("app/static/vendor/three")
    for relative in ("three.module.js", "addons/loaders/GLTFLoader.js",
                     "addons/controls/OrbitControls.js", "addons/webxr/VRButton.js",
                     "addons/utils/BufferGeometryUtils.js"):
        assert (vendor / relative).is_file(), relative

    response = client.get("/static/vendor/three/three.module.js")
    assert response.status_code == 200
    assert len(response.content) > 1_000_000


# --- Site screening ----------------------------------------------------------
def test_site_report_needs_window_openings(tmp_path):
    body = _upload_plan(tmp_path)
    response = client.post(
        "/api/site/report", json={"blueprint_id": body["id"], "latitude": 55}
    )
    assert response.status_code == 422
    assert "No windows" in response.json()["detail"]


def test_site_report_screens_a_window(tmp_path):
    from app.api.blueprints import BLUEPRINTS
    from app.models import Opening

    body = _upload_plan(tmp_path)
    blueprint_id = body["id"]
    floorplan = BLUEPRINTS[blueprint_id]["floorplan"]
    wall = floorplan.walls[0]
    floorplan.openings = [
        Opening(kind="window", start=wall.start, end=wall.end, width_m=1.2, wall_index=0)
    ]

    response = client.post(
        "/api/site/report",
        json={"blueprint_id": blueprint_id, "latitude": 55, "north_offset_deg": 0},
    )
    assert response.status_code == 200
    report = response.json()
    assert len(report["windows"]) == 1
    assert report["summer_noon_altitude_deg"] == pytest.approx(58.4, abs=0.1)
    assert report["basis"]
    assert any(finding["category"] == "north_assumed" for finding in report["findings"])


def test_site_report_rejects_unknown_blueprint():
    response = client.post("/api/site/report", json={"blueprint_id": "nope", "latitude": 55})
    assert response.status_code == 404


# --- Openings + correction log ----------------------------------------------
def test_openings_endpoint_returns_detected_openings(tmp_path):
    from app.api.blueprints import BLUEPRINTS
    from app.models import Opening, Point

    body = _upload_plan(tmp_path)
    blueprint_id = body["id"]
    BLUEPRINTS[blueprint_id]["floorplan"].openings = [
        Opening(kind="door", start=Point(x=1, y=1), end=Point(x=1, y=1.9), width_m=0.9)
    ]

    response = client.get(f"/api/blueprints/{blueprint_id}/openings")
    assert response.status_code == 200
    assert [opening["kind"] for opening in response.json()] == ["door"]
    assert client.get("/api/blueprints/nope/openings").status_code == 404


def test_patch_logs_corrections_to_disk(tmp_path, monkeypatch):
    import app.corrections as corrections

    monkeypatch.setattr(corrections, "LOG_DIR", tmp_path / "corrections")
    body = _upload_plan(tmp_path)
    response = client.patch(
        f"/api/blueprints/{body['id']}",
        json={"rooms": [{"id": "room_0", "label": "Kitchen"}]},
    )
    assert response.status_code == 200

    log = (tmp_path / "corrections" / f"{body['id']}.jsonl").read_text(encoding="utf-8")
    assert '"label": "Kitchen"' in log


def test_source_image_is_served_for_overlay(tmp_path):
    body = _upload_plan(tmp_path)
    response = client.get(f"/api/blueprints/{body['id']}/image")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/")


# --- OCR room labels (Phase 3) ----------------------------------------------
def _fake_ocr(monkeypatch):
    """Patch the OCR engine so tests never load PaddleOCR or touch the network."""
    from app.cv import ocr as ocr_module
    from app.cv.ocr import OCRResult, TextDetection

    class FakeOCR:
        def read(self, path):  # noqa: ARG002 - interface match
            return OCRResult(
                image_size=(600, 400),
                detections=[TextDetection(
                    text="KITCHEN", confidence=0.99,
                    box=[(150, 190), (190, 190), (190, 210), (150, 210)],
                )],
            )

    monkeypatch.setattr(ocr_module, "get_ocr", lambda lang="en": FakeOCR())


def test_labels_endpoint_names_rooms_and_rebuilds_graph(tmp_path, monkeypatch):
    _fake_ocr(monkeypatch)
    monkeypatch.setattr("app.api.blueprints.ocr_available", lambda: True)

    body = _upload_plan(tmp_path)
    blueprint_id = body["id"]
    assert client.post(f"/api/blueprints/{blueprint_id}/confirm").status_code == 200

    response = client.post(f"/api/blueprints/{blueprint_id}/labels")
    assert response.status_code == 200
    data = response.json()

    assert data["detections"] == 1
    assert data["labelled"] >= 1
    assert data["unlabelled"] == len(data["floorplan"]["rooms"]) - data["labelled"]
    assert any(room["label"] == "Kitchen" for room in data["floorplan"]["rooms"])
    assert any("OCR labels:" in w for w in data["floorplan"]["warnings"])

    # the confirmed graph must carry the new name so queries can use it
    node_labels = [attrs.get("label") for _, attrs in store.get(blueprint_id).graph.nodes(data=True)]
    assert "Kitchen" in node_labels


def test_upload_can_label_inline(tmp_path, monkeypatch):
    _fake_ocr(monkeypatch)
    monkeypatch.setattr("app.api.blueprints.ocr_available", lambda: True)

    plan = _plan_png(tmp_path)
    response = client.post(
        "/api/blueprints/upload?engine=opencv&pixels_per_meter=100&labels=on",
        files={"file": (plan.name, plan.read_bytes(), "image/png")},
    )
    assert response.status_code == 200
    floorplan = response.json()["floorplan"]
    assert any(room["label"] == "Kitchen" for room in floorplan["rooms"])
    assert any("named" in w for w in floorplan["warnings"])


def test_upload_defaults_to_no_labels(tmp_path):
    body = _upload_plan(tmp_path)
    assert all(room["label"] is None for room in body["floorplan"]["rooms"])


def test_labels_unknown_blueprint():
    assert client.post("/api/blueprints/nope/labels").status_code == 404

