"""Subset selection, label matching and scoring for the hazard detection study.

Plain Python only, so it can be tested without a GPU or the dataset.
"""
import collections
import random
import re

BDD_CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train",
               "motorcycle", "bicycle", "traffic light", "traffic sign"]
RARE = ["rider", "motorcycle", "bicycle", "train"]
WEATHER_HARD = {"rainy", "snowy", "foggy"}


def ground_truth(record):
    """Return the labelled boxes of one BDD100K detection record."""
    boxes = []
    for label in record.get("labels") or []:
        b = label.get("box2d")
        if b and label.get("category") in BDD_CLASSES:
            boxes.append({"cat": label["category"],
                          "box": [b["x1"], b["y1"], b["x2"], b["y2"]]})
    return boxes


def build_subset(records, n_images=150, seed=42):
    """Pick half the images for rare classes and half for night or bad weather."""
    rare, hard = [], []
    for rec in records:
        gt = ground_truth(rec)
        if not gt:
            continue
        attrs = rec.get("attributes") or {}
        item = {"name": rec["name"], "gt": gt,
                "weather": attrs.get("weather"),
                "timeofday": attrs.get("timeofday")}
        if any(g["cat"] in RARE for g in gt):
            rare.append(item)
        elif item["weather"] in WEATHER_HARD or item["timeofday"] == "night":
            hard.append(item)
    rng = random.Random(seed)
    rng.shuffle(rare)
    rng.shuffle(hard)
    half = n_images // 2
    subset = rare[:half] + hard[:n_images - half]
    rng.shuffle(subset)
    for i, item in enumerate(subset):
        item["id"] = i
    return subset


def match_label(span, terms):
    """Map a raw Grounding DINO text span to the prompt terms it names.

    Grounding DINO returns the words that triggered a box, such as "traffic" or
    "person rider", not the full prompt term. The terms sharing the most words
    with the span win. A tie returns every tied term, and no overlap returns [].
    """
    words = {w for w in re.findall(r"[#\w]+", span.lower()) if not w.startswith("##")}
    overlap = {t: len(words & set(t.split())) for t in terms}
    best = max(overlap.values(), default=0)
    return [t for t in terms if best and overlap[t] == best]


def expand_labels(detections, terms):
    """Relabel raw detections, copying a box once per tied term."""
    return [dict(d, label=t) for d in detections for t in match_label(d["label"], terms)]


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def score(detections, images, iou_thr=0.5):
    """Greedy matching per class. Each ground-truth box can be used once."""
    by_image = collections.defaultdict(list)
    for d in detections:
        by_image[d["id"]].append(d)
    stats = {c: {"tp": 0, "fp": 0, "fn": 0} for c in BDD_CLASSES}
    for img in images:
        for c in BDD_CLASSES:
            truth = [g["box"] for g in img["gt"] if g["cat"] == c]
            preds = sorted((d for d in by_image[img["id"]] if d["cat"] == c),
                           key=lambda d: -d["score"])
            used = set()
            for p in preds:
                best, best_j = 0, -1
                for j, box in enumerate(truth):
                    if j not in used and iou(p["box"], box) > best:
                        best, best_j = iou(p["box"], box), j
                if best >= iou_thr:
                    used.add(best_j)
                    stats[c]["tp"] += 1
                else:
                    stats[c]["fp"] += 1
            stats[c]["fn"] += len(truth) - len(used)
    return stats


def precision_recall_f1(stats, classes=None):
    classes = classes or BDD_CLASSES
    tp, fp, fn = (sum(stats[c][k] for c in classes) for k in ("tp", "fp", "fn"))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0
