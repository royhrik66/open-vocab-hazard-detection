import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hazard_eval import (expand_labels, iou, match_label, pick_images,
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
    images = [{"id": 0, "gt": [{"name": "car", "box": [0, 0, 10, 10]},
                               {"name": "rider", "box": [50, 50, 60, 60]}]}]
    dets = [{"id": 0, "name": "car", "box": [0, 0, 10, 10], "score": 0.9},
            {"id": 0, "name": "car", "box": [0, 0, 10, 9], "score": 0.8}]
    stats = score(dets, images)
    assert stats["car"] == {"tp": 1, "fp": 1, "fn": 0}
    assert stats["rider"]["fn"] == 1
    assert precision_recall_f1(stats) == (0.5, 0.5, 0.5)


def test_pick_images_is_balanced_and_in_order():
    def item(i, name, time):
        return {"path": i, "gt": [{"name": name, "box": [0, 0, 5, 5]}],
                "weather": "clear", "timeofday": time}
    samples = ([item(i, "rider", "daytime") for i in range(20)]
               + [item(i, "car", "daytime") for i in range(20, 40)]
               + [item(i, "car", "night") for i in range(40, 60)])
    rare, hard = pick_images(samples, 10)
    assert [x["path"] for x in rare] == [0, 1, 2, 3, 4]
    assert [x["path"] for x in hard] == [40, 41, 42, 43, 44]
