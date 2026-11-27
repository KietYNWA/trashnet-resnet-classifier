"""Reject unfamiliar (non-waste) images: compare three scores (msp, maxlogit, energy), calibrate the threshold on validation and measure on test.

Valid images = TrashNet images. "Unfamiliar" images are used as stand-ins (no user webcam images are available):
  - TrashNet images with destroyed content (Sobel/Laplacian edge maps, contrast x0.4, brightness -90, noise sigma 50, kernel-31 smoothing);
  - LFW face images (human skin), split in half: half A for choosing the score, half B for reporting.
All choices (best score, threshold) use only validation and half A; the test set and half B are for reporting only.
Writes results/ood_check.csv, results/ood_reject.csv and results/reject_calibration.json (the app uses the last file).
"""
import argparse
import csv
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np

import pipeline as pl
from experiments import conditions
from prepare_data import DATA_ROOT, RESULTS, load_images

OOD_CONDITIONS = [("edge", "sobel"), ("edge", "laplacian"), ("contrast", "x0.4"), ("brightness", "-90"), ("noise", "σ=50"), ("mean blur", "k=31")]
PCTS = (5, 10, 20)  # reject the p% of valid images with the lowest scores
SCORES = ("msp", "maxlogit", "energy", "mahalanobis")


def read_split(split, root):
    with open(RESULTS / "split_manifest.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    images = [cv2.cvtColor(cv2.imread(str(Path(root) / r["image"])), cv2.COLOR_BGR2RGB) for r in rows]
    return images, np.array([pl.CLASSES.index(r["class"]) for r in rows])


def read_faces(tgz, n=400, seed=24127432):
    """n random LFW faces (fixed seed), read directly from the .tgz file. Returns (half A, half B)."""
    with tarfile.open(tgz) as tar:
        members = [m for m in tar.getmembers() if m.name.endswith(".jpg")]
        chosen = np.random.default_rng(seed).choice(len(members), n, replace=False)
        faces = []
        for i in chosen:
            data = np.frombuffer(tar.extractfile(members[i]).read(), np.uint8)
            faces.append(cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
    return faces[: n // 2], faces[n // 2:]


def scores_of(clf, images):
    """Scores of a list of original images: {score name: array}, plus logits for computing accuracy."""
    arrays = np.stack([pl.to_model_array(im, clf.size) for im in images])  # each checkpoint has its own input size
    return clf.scores_batch(arrays), clf.logits_batch(arrays)


def auroc(pos, neg):
    """Probability that the score of a valid image (pos) is greater than that of an unfamiliar image (neg) (Mann-Whitney)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    ranks = np.concatenate([pos, neg]).argsort().argsort() + 1.0
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def run(root=DATA_ROOT, lfw=None, models_dir=RESULTS / "models"):
    with open(RESULTS / "split_manifest.csv", newline="", encoding="utf-8") as f:
        train_rows = [(r["image"], r["class"]) for r in csv.DictReader(f) if r["split"] == "train"]
    train_images = {}  # input size -> (images, labels): the train images are loaded once per size
    val_imgs, _ = read_split("validation", root)
    test_imgs, test_y = read_split("test", root)
    ops = {(f, l): fn for f, l, fn in conditions()}
    sets = {"validation": {}, "test": {}}
    for split, imgs in (("validation", val_imgs), ("test", test_imgs)):
        for key in OOD_CONDITIONS:
            sets[split][" ".join(key)] = [ops[key](im) for im in imgs]
    if lfw:
        faces_a, faces_b = read_faces(lfw)
        sets["validation"]["faces LFW"], sets["test"]["faces LFW"] = faces_a, faces_b
    auc_rows, rej_rows, calibration = [], [], {}
    for path in sorted(p for pattern in ("resnet_s*.pt", "cnn_s*.pt") for p in Path(models_dir).glob(pattern)):
        clf = pl.Classifier(path)
        if clf.size not in train_images:
            train_images[clf.size] = load_images(train_rows, root, clf.size)
        xtr, ytr = train_images[clf.size]
        # Mahalanobis statistics come only from clean train images; saved next to the checkpoint for the app to use.
        mu, prec = pl.fit_mahalanobis(clf.features_batch(xtr), ytr)
        np.savez(path.with_suffix(".ood.npz"), mu=mu.astype(np.float32), prec=prec.astype(np.float32))
        clf = pl.Classifier(path)  # reload to get clf.ood
        s_val, _ = scores_of(clf, val_imgs)
        s_test, lg_test = scores_of(clf, test_imgs)
        ood = {s: {name: scores_of(clf, imgs)[0] for name, imgs in d.items()} for s, d in sets.items()}
        correct = lg_test.argmax(1) == test_y
        calibration[path.stem] = {"quantiles": {sc: {str(p): float(np.percentile(s_val[sc], p)) for p in range(1, 31)} for sc in SCORES}}
        for sc in SCORES:
            for split, pos in (("validation", s_val[sc]), ("test", s_test[sc])):
                for name, sc_dict in ood[split].items():
                    auc_rows.append(dict(model=path.stem, score=sc, ood_set=name, split=split, auroc=auroc(pos, sc_dict[sc])))
            for p in PCTS:
                thr = np.percentile(s_val[sc], p)  # threshold from validation only
                accept = s_test[sc] >= thr
                for name, sc_dict in ood["test"].items():
                    rej_rows.append(dict(model=path.stem, score=sc, pct=p, ood_set=name, false_accept=float((sc_dict[sc] >= thr).mean()),
                                         in_dist_accept=float(accept.mean()), accuracy_accepted=float(correct[accept].mean()), accuracy_all=float(correct.mean())))
        print(path.stem, "done")
    sel = [r for r in auc_rows if r["split"] == "validation"]
    main = [r for r in sel if r["model"].startswith("resnet")] or sel  # the score is chosen for the main model (ResNet-18), on validation only
    calibration["default_score"] = max(SCORES, key=lambda sc: np.mean([r["auroc"] for r in main if r["score"] == sc]))
    return auc_rows, rej_rows, calibration


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(DATA_ROOT))
    ap.add_argument("--lfw", help="path to lfw-funneled.tgz (optional; if missing, only content-destroyed images are used)")
    a = ap.parse_args()
    auc, rej, cal = run(a.data, a.lfw)
    write(RESULTS / "ood_check.csv", auc)
    write(RESULTS / "ood_reject.csv", rej)
    (RESULTS / "reject_calibration.json").write_text(json.dumps(cal))
    print("default score:", cal["default_score"])
