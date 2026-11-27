"""Audit the TrashNet data and the split: byte-identical images, near-duplicate groups, and remaining leakage risk.

Writes results/data_audit.json. Distance is the mean absolute difference on 24x18 color images (0-255 scale),
the same measure as prepare_data.GROUP_DISTANCE.
"""
import argparse
import csv
import json
from collections import Counter

import numpy as np

from prepare_data import DATA_ROOT, GROUP_DISTANCE, RESULTS, thumbnails


def audit(root=DATA_ROOT, manifest=RESULTS / "split_manifest.csv"):
    with open(manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # Byte-identical images: differing labels mean label noise.
    by_hash = {}
    for r in rows:
        by_hash.setdefault(r["sha256"], []).append(r)
    dup_groups = [g for g in by_hash.values() if len(g) > 1]
    kept = [r for r in rows if r["split"] != "dropped"]
    feats = thumbnails([(r["image"], r["class"]) for r in kept], root)
    split = np.array([r["split"] for r in kept])
    cls = np.array([r["class"] for r in kept])
    # For each test image, the nearest train/validation image of the same class: if < GROUP_DISTANCE, the grouping missed it.
    test_idx, rest_idx = np.flatnonzero(split == "test"), np.flatnonzero(split != "test")
    nearest = []
    for i in test_idx:
        pool = rest_idx[cls[rest_idx] == cls[i]]
        nearest.append(np.abs(feats[pool] - feats[i]).mean(axis=1).min())
    nearest = np.array(nearest)
    cross = 0  # images whose nearest neighbor (any class) has a different label and is closer than the threshold
    for i in range(len(kept)):
        d = np.abs(feats - feats[i]).mean(axis=1)
        d[i] = np.inf
        j = int(d.argmin())
        cross += int(cls[j] != cls[i] and d[j] < GROUP_DISTANCE)
    sizes = np.array(list(Counter(r["group"] for r in kept).values()))
    return {"images_total": len(rows), "dropped": len(rows) - len(kept),
            "sha256_duplicate_groups": len(dup_groups),
            "sha256_duplicate_groups_with_conflicting_labels": sum(len({r["class"] for r in g}) > 1 for g in dup_groups),
            "split_counts": dict(Counter(r["split"] for r in kept)),
            "groups": {"total": int(len(sizes)), "multi_image": int((sizes > 1).sum()), "images_in_multi_image_groups": int(sizes[sizes > 1].sum()),
                       "largest": int(sizes.max()), "group_distance_threshold": GROUP_DISTANCE},
            "test_to_train_val_same_class_nearest": {
                "min": float(nearest.min()), "median": float(np.median(nearest)),
                "n_below_12": int((nearest < 12).sum()), "n_below_16": int((nearest < 16).sum()), "n_below_20": int((nearest < 20).sum())},
            "images_with_other_class_nearest_below_threshold": cross}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(DATA_ROOT))
    a = ap.parse_args()
    result = audit(a.data)
    (RESULTS / "data_audit.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
