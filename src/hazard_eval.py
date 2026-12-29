"""Image selection, label matching and scoring for the hazard detection study.

Plain Python only, so it can be tested without a GPU or the dataset.
"""
import collections
import re

BDD_CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train",
               "motorcycle", "bicycle", "traffic light", "traffic sign"]
RARE = ["rider", "motorcycle", "bicycle", "train"]
WEATHER_HARD = {"rainy", "snowy", "foggy"}


def pick_images(samples, n_images=150):
    """Pick half the images for rare classes and half for night or bad weather.

    `samples` yields dicts with "path", "gt", "weather" and "timeofday". Images
    are taken in dataset order, so the same data always gives the same subset.
    """
    half = n_images // 2
    rare, hard = [], []
    for item in samples:
        if len(rare) >= half and len(hard) >= n_images - half:
            break
        if not item["gt"]:
            continue
        has_rare = any(g["name"] in RARE for g in item["gt"])
        is_hard = item["weather"] in WEATHER_HARD or item["timeofday"] == "night"
        if has_rare and len(rare) < half:
            rare.append(item)
        elif is_hard and len(hard) < n_images - half:
            hard.append(item)
    return rare, hard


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
            truth = [g["box"] for g in img["gt"] if g["name"] == c]
            preds = sorted((d for d in by_image[img["id"]] if d["name"] == c),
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
