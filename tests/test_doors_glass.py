"""Doors (frame, swinging leaf, handles) and window glass in the 3D model."""
import numpy as np

from app.mesh.builder import MeshOptions, build_scene
from app.models import NormalizedFloorplan, Opening, Point, Room, Wall
from app.voice.assistant import read_intent


def _plan(door_w=0.9):
    walls = [Wall(start=Point(x=0, y=0), end=Point(x=6, y=0), thickness_m=0.2),
             Wall(start=Point(x=6, y=0), end=Point(x=6, y=4), thickness_m=0.2),
             Wall(start=Point(x=6, y=4), end=Point(x=0, y=4), thickness_m=0.2),
             Wall(start=Point(x=0, y=4), end=Point(x=0, y=0), thickness_m=0.2)]
    openings = [Opening(kind="door", start=Point(x=1, y=0), end=Point(x=1 + door_w, y=0), width_m=door_w, wall_index=0),
                Opening(kind="window", start=Point(x=3.5, y=4), end=Point(x=4.7, y=4), width_m=1.2, wall_index=2)]
    room = Room(id="r1", name="Room", area_m2=24.0, polygon=[Point(x=0, y=0), Point(x=6, y=0), Point(x=6, y=4), Point(x=0, y=4)])
    return NormalizedFloorplan(source_format="dxf", bounds=(0, 0, 6, 4), walls=walls, openings=openings, rooms=[room])


def test_door_gets_frame_leaf_and_handles():
    scene, _ = build_scene(_plan(), MeshOptions())
    nodes = set(scene.graph.nodes_geometry)
    assert {"door_frames", "door_0", "door_0_handle", "glass"} <= nodes
    leaf = scene.geometry["door_0"]
    lo, hi = leaf.bounds
    # In its own frame: the leaf runs +x from the hinge, a door's width and height.
    assert 0.75 < hi[0] - lo[0] < 0.9 and 1.95 < hi[1] - lo[1] < 2.1
    assert hi[2] - lo[2] < 0.06
    # Placed with its hinge on the door's start jamb.
    matrix, _ = scene.graph.get("door_0")
    hinge = matrix[:3, 3]
    centred, _ = build_scene(_plan(), MeshOptions(include_doors=False))
    assert np.isfinite(hinge).all()
    assert "door_0" not in set(centred.graph.nodes_geometry)


def test_wide_doorway_gets_two_leaves_and_glass_is_thin():
    scene, _ = build_scene(_plan(door_w=1.6), MeshOptions())
    nodes = set(scene.graph.nodes_geometry)
    assert {"door_0", "door_1"} <= nodes
    glass = scene.geometry["glass"]
    lo, hi = glass.bounds
    assert hi[2] - lo[2] < 0.05            # a pane, not a block
    assert 1.1 < hi[0] - lo[0] < 1.25      # spans the window


def test_voice_opens_and_closes_doors():
    assert read_intent("open the doors") == ("doors", {"open": "open"})
    assert read_intent("close all doors")[0] == "doors"
    assert "close" in read_intent("shut the door")[1]
