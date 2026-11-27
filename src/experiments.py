"""Analysis experiments: (1) gradient check of BCE and softmax-CE, (2) binary vs multiclass,
(3) robustness of the classifier to the classical filters."""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import pipeline as pl
from metrics import report
from model import count_params
from pipeline import CLASSES, Params, process, to_model_array, to_tensor
from prepare_data import DATA_ROOT, RESULTS, load_splits
from train import SEEDS, evaluate, fit, set_device


# ------------------------------------------------------------------ (1) gradient check
def gradient_check(seed=0):
    """Compare the analytic gradient dL/dz with autograd for BCE (1 logit) and softmax-CE (C logits), in double precision."""
    g = torch.Generator().manual_seed(seed)
    n, c = 16, len(CLASSES)
    zb = torch.randn(n, generator=g, dtype=torch.double, requires_grad=True)
    yb = torch.randint(0, 2, (n,), generator=g)
    F.binary_cross_entropy_with_logits(zb, yb.double(), reduction="sum").backward()
    bce = (zb.grad - (zb.detach().sigmoid() - yb)).abs().max().item()  # sigma(z) - y
    zc = torch.randn(n, c, generator=g, dtype=torch.double, requires_grad=True)
    yc = torch.randint(0, c, (n,), generator=g)
    F.cross_entropy(zc, yc, reduction="sum").backward()
    ce = (zc.grad - (zc.detach().softmax(1) - F.one_hot(yc, c))).abs().max().item()  # softmax(z) - onehot(y)
    z = torch.randn(1000, generator=g, dtype=torch.double)
    two = (torch.stack([torch.zeros_like(z), z], 1).softmax(1)[:, 1] - z.sigmoid()).abs().max().item()
    return {"bce_grad_max_abs_error": bce, "softmax_ce_grad_max_abs_error": ce,
            "sigmoid_vs_2class_softmax_max_abs_error": two}


# ------------------------------------------------------------------ (2) binary and multiclass
def head_macs(hidden_features, outputs):
    """Multiply-accumulate count of the output layer: features x outputs."""
    return hidden_features * outputs


PAIR = ("glass", "plastic")  # easily confused class pair used for the binary task (label 0 = glass, 1 = plastic)


def binary_vs_multiclass(splits, epochs=15, seeds=SEEDS, pair=PAIR):
    """Same CNN, three output heads: 1 logit + BCE (class pair), 2 logits + CE (class pair), C logits + CE (all classes).

    Evaluated on the test images of the class pair. With the C-class head, an image is correct only if the predicted label matches the true label,
    so the model must also avoid assigning the four classes outside the pair (column other_rate).
    """
    a, b = (CLASSES.index(c) for c in pair)
    keep = lambda y: np.isin(y, (a, b))
    remap = lambda t: (t == b).long()  # first class of the pair -> 0, second class -> 1
    rows = []
    x = {k: to_tensor(v[0]) for k, v in splits.items()}
    y = {k: torch.from_numpy(v[1]) for k, v in splits.items()}
    for kind, classes in (("BCE, 1 logit", 1), ("CE, 2 logit", 2), (f"CE, {len(CLASSES)} logit", len(CLASSES))):
        for seed in seeds:
            if classes == len(CLASSES):
                data = {"xtr": x["train"], "ytr": y["train"], "xva": x["validation"], "yva": y["validation"]}
            else:
                m = {k: torch.from_numpy(keep(y[k].numpy())) for k in y}
                data = {"xtr": x["train"][m["train"]], "ytr": remap(y["train"][m["train"]]),
                        "xva": x["validation"][m["validation"]], "yva": remap(y["validation"][m["validation"]])}
            model, hist, info = fit("cnn", seed, data, epochs=epochs, log=lambda *_: None, classes=classes)
            sel = torch.from_numpy(keep(y["test"].numpy()))
            xt, yt = x["test"][sel], y["test"][sel]
            _, _, prob = evaluate(model, xt, yt if classes == len(CLASSES) else remap(yt))
            if classes == 1:
                pred, truth = (prob > .5).long(), remap(yt)
            elif classes == 2:
                pred, truth = prob.argmax(1), remap(yt)
            else:
                pred, truth = prob.argmax(1), yt
            model = model.cpu().eval()  # time single-image inference on CPU, as in the UI
            one = xt[:1]
            with torch.no_grad():
                t0 = time.perf_counter()
                for _ in range(200):
                    model(one)
                ms = (time.perf_counter() - t0) / 200 * 1000
            outside = float((~torch.isin(pred, torch.tensor([a, b]))).float().mean()) if classes == len(CLASSES) else 0.0
            rows.append(dict(head=kind, seed=seed, outputs=classes, params=count_params(model),
                             head_params=model.output.weight.numel() + model.output.bias.numel(),
                             head_macs=head_macs(model.output.in_features, classes), n_train=len(data["ytr"]),
                             sec_per_epoch=info["seconds"] / epochs, infer_ms=ms,
                             accuracy=(pred == truth).float().mean().item(), other_rate=outside,
                             best_epoch=info["best_epoch"]))
            print(rows[-1])
    return rows


# ------------------------------------------------------------------ (3) robustness to filters
def conditions():
    """List of (family, level, image -> image function). Each family has several levels to plot the degradation curve."""
    P = lambda **k: (lambda im: process(im, Params(**k)))
    c = [("none", "-", lambda im: im)]
    c += [("brightness", f"{b:+d}", P(brightness=b)) for b in (-90, -60, -30, 30, 60, 90)]
    c += [("contrast", f"x{a}", P(contrast=a)) for a in (.4, .6, 1.5, 2.0)]
    c += [("gamma", f"{g}", P(gamma=g)) for g in (.4, .6, 1.5, 2.5)]
    c += [("equalize", "Y", P(equalize=True)), ("grayscale", "-", P(gray=True))]
    c += [("rotate", f"{a}°", P(rotate=a)) for a in (10, 20, 30, 45, 90)]
    c += [("scale", f"x{s}", P(scale=s)) for s in (.5, .75, 1.25, 1.5)]
    c += [("shift", f"{int(100 * t)}%", P(shift_x=t)) for t in (.1, .2, .3)]
    c += [("flip", "horizontal", P(flip=True))]
    for kind in ("mean", "gaussian", "median"):
        c += [(f"{kind} blur", f"k={k}", P(smooth=kind, kernel=k, sigma=0)) for k in (3, 7, 15, 31)]
    for s in (10, 25, 50):
        c.append(("noise", f"σ={s}", lambda im, s=s: pl.add_noise(im, s)))
    for s in (25, 50):  # add noise, then denoise with a median or Gaussian kernel of size 5
        c.append(("noise+median", f"σ={s},k=5", lambda im, s=s: pl.smooth(pl.add_noise(im, s), "median", 5)))
        c.append(("noise+gaussian", f"σ={s},k=5", lambda im, s=s: pl.smooth(pl.add_noise(im, s), "gaussian", 5, 0)))
    c += [("edge", "sobel", lambda im: pl.edge_map(im, "sobel")), ("edge", "laplacian", lambda im: pl.edge_map(im, "laplacian"))]
    return c


def robustness(root, models_dir, test_rows):
    """Apply each filter to the original test images (512x384), pad to square, resize to each checkpoint's input size, then run every trained checkpoint."""
    originals = [cv2.cvtColor(cv2.imread(str(Path(root) / r[0]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for r in test_rows]
    y = np.array([CLASSES.index(r[1]) for r in test_rows])
    clfs = {p.stem: pl.Classifier(p) for p in sorted(Path(models_dir).glob("*.pt"))}
    rows = []
    for family, level, fn in conditions():
        t0 = time.perf_counter()
        filtered = [fn(im) for im in originals]
        filter_ms = (time.perf_counter() - t0) / len(originals) * 1000
        arrays, resize_ms = {}, {}  # input size -> resized batch and its per-image time (models of the same size share them)
        for size in sorted({c.size for c in clfs.values()}):
            t0 = time.perf_counter()
            arrays[size] = np.stack([to_model_array(im, size) for im in filtered])
            resize_ms[size] = (time.perf_counter() - t0) / len(originals) * 1000
        for name, clf in clfs.items():
            prep_ms = filter_ms + resize_ms[clf.size]  # filter + padding/resize at this model's own input size, per image
            t0 = time.perf_counter()
            prob = clf.predict_batch(arrays[clf.size])
            infer_ms = (time.perf_counter() - t0) / len(originals) * 1000
            rep = report(y, prob.argmax(1), len(CLASSES))
            arch, seed = name.split("_s")
            rows.append(dict(family=family, level=level, model=arch, seed=int(seed), accuracy=rep["accuracy"],
                             macro_f1=rep["macro_f1"], mean_conf=float(prob.max(1).mean()), prep_ms=prep_ms,
                             infer_ms=infer_ms,
                             **{f"pred_{c}": int((prob.argmax(1) == k).sum()) for k, c in enumerate(CLASSES)}))
        print(family, level, "done")
    return rows


# ------------------------------------------------------------------ (4) automatic ROI
def shrink_on_canvas(img, scale, rng):
    """Shrink the image to `scale`, then paste it at a random position onto a same-size canvas filled with the image's border color: simulates a small object in a webcam frame."""
    h, w = img.shape[:2]
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    canvas = np.empty_like(img)
    canvas[:] = np.median(border, axis=0).astype(np.uint8)
    sh, sw = small.shape[:2]
    y0, x0 = int(rng.integers(0, h - sh + 1)), int(rng.integers(0, w - sw + 1))
    canvas[y0:y0 + sh, x0:x0 + sw] = small
    return canvas


def roi_experiment(root, models_dir, test_rows, scales=(1.0, 0.5, 0.35)):
    """Accuracy of the ResNet and the CNN when the object spans `scale` of the frame side: no ROI, fixed center ROI (50% and 70%), and automatic ROI."""
    originals = [cv2.cvtColor(cv2.imread(str(Path(root) / r[0]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for r in test_rows]
    y = np.array([CLASSES.index(r[1]) for r in test_rows])
    clfs = {p.stem: pl.Classifier(p) for pattern in ("resnet_s*.pt", "cnn_s*.pt") for p in sorted(Path(models_dir).glob(pattern))}
    modes = (("no ROI", 1.0), ("fixed 50%", 0.5), ("fixed 70%", 0.7), ("auto", pl.AUTO))
    rows = []
    for scale in scales:
        rng = np.random.default_rng(24127432)  # same paste position for every ROI mode
        frames = [im if scale == 1.0 else shrink_on_canvas(im, scale, rng) for im in originals]
        for mode, roi in modes:
            found = np.mean([pl.roi_rect(f, roi)[4] for f in frames]) if roi == pl.AUTO else 0.0
            t0 = time.perf_counter()
            crops = [pl.crop_roi(f, roi) for f in frames]
            crop_ms = (time.perf_counter() - t0) / len(frames) * 1000
            arrays, resize_ms = {}, {}
            for size in sorted({c.size for c in clfs.values()}):
                t0 = time.perf_counter()
                arrays[size] = np.stack([to_model_array(c, size) for c in crops])
                resize_ms[size] = (time.perf_counter() - t0) / len(frames) * 1000
            for name, clf in clfs.items():
                ms = crop_ms + resize_ms[clf.size]  # ROI + resize at this model's own input size, per image
                prob = clf.predict_batch(arrays[clf.size])
                rep = report(y, prob.argmax(1), len(CLASSES))
                rows.append(dict(scale=scale, mode=mode, model=name.split("_s")[0], seed=int(name.split("_s")[1]), accuracy=rep["accuracy"], macro_f1=rep["macro_f1"],
                                 mean_conf=float(prob.max(1).mean()), auto_found_rate=float(found), prep_ms=ms))
        print("scale", scale, "done")
    return rows


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(DATA_ROOT))
    ap.add_argument("--output", default=str(RESULTS))
    ap.add_argument("--only", choices=("gradient", "binary", "robustness", "roi"))
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"), help="training device for the binary/multiclass part")
    a = ap.parse_args()
    out = Path(a.output)
    torch.set_num_threads(8)
    set_device(a.device)
    if a.only in (None, "gradient"):
        (out / "gradient_check.json").write_text(json.dumps(gradient_check(), indent=1))
    splits = load_splits(a.data, manifest=False)
    if a.only in (None, "binary"):
        write(out / "binary_vs_multiclass.csv", binary_vs_multiclass(splits))
    if a.only in (None, "robustness"):
        write(out / "robustness.csv", robustness(a.data, out / "models", splits["test"][2]))
    if a.only in (None, "roi"):
        write(out / "roi_check.csv", roi_experiment(a.data, out / "models", splits["test"][2]))
