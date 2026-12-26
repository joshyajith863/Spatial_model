"""The scorer itself: a perfect plan scores 1, a wrong one does not."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_plans import kind_of, score, summary  # noqa: E402

from app.models import NormalizedFloorplan, Opening, Point, Room, Wall  # noqa: E402


def rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


TRUTH = {"w": 400, "h": 300, "wall": [rect(50, 45, 350, 55), rect(50, 245, 350, 255)], "window": [rect(150, 45, 200, 55)],
         "door": [rect(100, 200, 140, 245)], "room": [rect(50, 55, 350, 245)]}


def plan(shift=0.0):
    def p(x, y):
        return Point(x=(x + shift) / 50, y=(300 - y) / 50)
    return NormalizedFloorplan(walls=[Wall(start=p(50, y), end=p(350, y), thickness_m=0.2) for y in (50, 250)],
                     rooms=[Room(id="r", polygon=[p(*q) for q in TRUTH["room"][0]], area_m2=1)],
                     openings=[Opening(kind="window", start=p(150, 50), end=p(200, 50), width_m=1),
                               Opening(kind="door", start=p(100, 245), end=p(140, 245), width_m=0.8)],
                     bounds=(0, 0, 8, 6), pixels_per_meter=50, source_format="raster")


def test_a_perfect_plan_scores_one_and_a_shifted_one_does_not():
    good = summary([score(TRUTH, plan(), 300, 400) | {"seconds": 1}])
    assert [good[k]["f1"] for k in ("wall", "room", "door", "window")] == pytest.approx([1, 1, 1, 1], abs=0.01)
    bad = summary([score(TRUTH, plan(120), 300, 400) | {"seconds": 1}])
    assert bad["room"]["f1"] == bad["door"]["f1"] == bad["window"]["f1"] == 0 and bad["wall"]["f1"] < 0.8


def test_labels_are_matched_by_name():
    assert [kind_of(n) for n in ("Wall", "door", "Bedroom", "bathroom", "stairs")] == ["wall", "door", "room", "room", None]
