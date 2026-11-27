"""Timing: Module 1 (OpenCV and the from-scratch NumPy implementation) and preprocessing + inference for one image. Writes results/benchmark.json.

Median over repeated runs on the first (by name) 512x384 image of the plastic class in the test set, single process, 4 PyTorch threads.
"""
import csv
import json
import time

import cv2
import numpy as np
import torch

import pipeline as pl
from prepare_data import DATA_ROOT, RESULTS


def median_ms(fn, repeats):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def bench(root=DATA_ROOT):
    torch.set_num_threads(4)
    with open(RESULTS / "split_manifest.csv", newline="", encoding="utf-8") as f:
        path = root / sorted(r["image"] for r in csv.DictReader(f) if r["split"] == "test" and r["class"] == "plastic")[0]
    img = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    params = pl.Params(smooth="median", kernel=5, rotate=12)
    out = {"image": path.name, "shape": list(img.shape), "module1_median5_rotate12_ms": {
        be: median_ms(lambda be=be: pl.process(img, params, be), 10) for be in pl.BACKENDS}, "predict_ms": {}}
    for arch in ("resnet", "cnn", "mlp"):
        clf = pl.Classifier(sorted((RESULTS / "models").glob(f"{arch}_s*.pt"))[0])
        clf.predict(img)  # warm-up
        out["predict_ms"][arch] = median_ms(lambda clf=clf: clf.predict(img), 200)  # preprocessing + inference
    return out


if __name__ == "__main__":
    result = bench()
    (RESULTS / "benchmark.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
