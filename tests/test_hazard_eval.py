import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hazard_eval import (build_subset, expand_labels, iou, match_label,
                         precision_recall_f1, score)

TERMS = ["car", "person", "rider", "bicycle", "motorcycle", "traffic light", "traffic sign"]


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9


def test_match_label():
    assert match_label("traffic light", TERMS) == ["traffic light"]
    assert match_label("traffic", TERMS) == ["traffic light", "traffic sign"]
    assert match_label("person rider", TERMS) == ["person", "rider"]
    assert match_label("##hole", TERMS) == []
    assert match_label("", TERMS) == []


def test_expand_labels_copies_ties():
    out = expand_labels([{"id": 0, "label": "bicycle motorcycle", "score": 0.5}], TERMS)
    assert [d["label"] for d in out] == ["bicycle", "motorcycle"]


def test_score_uses_each_truth_once():
    images = [{"id": 0, "gt": [{"cat": "car", "box": [0, 0, 10, 10]},
                               {"cat": "rider", "box": [50, 50, 60, 60]}]}]
    dets = [{"id": 0, "cat": "car", "box": [0, 0, 10, 10], "score": 0.9},
            {"id": 0, "cat": "car", "box": [0, 0, 10, 9], "score": 0.8}]
    stats = score(dets, images)
    assert stats["car"] == {"tp": 1, "fp": 1, "fn": 0}
    assert stats["rider"]["fn"] == 1
    assert precision_recall_f1(stats) == (0.5, 0.5, 0.5)


def test_build_subset_is_balanced_and_repeatable():
    def rec(i, cat, time):
        return {"name": f"{i}.jpg", "attributes": {"weather": "clear", "timeofday": time},
                "labels": [{"category": cat, "box2d": {"x1": 0, "y1": 0, "x2": 5, "y2": 5}}]}
    records = ([rec(i, "rider", "daytime") for i in range(20)]
               + [rec(i, "car", "night") for i in range(20, 40)]
               + [rec(i, "car", "daytime") for i in range(40, 60)])
    a, b = build_subset(records, 10), build_subset(records, 10)
    assert [x["name"] for x in a] == [x["name"] for x in b]
    assert sum(x["gt"][0]["cat"] == "rider" for x in a) == 5
    assert all(int(x["name"][:-4]) < 40 for x in a)
