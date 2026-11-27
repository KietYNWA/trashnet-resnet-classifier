"""Generate the figures from the results in src/results (no retraining)."""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import pipeline as pl
from experiments import conditions
from metrics import confusion
from model import build, count_params
from train import RECIPE
from pipeline import CLASSES, SIZE
from prepare_data import DATA_ROOT, RESULTS, load_splits
from train import augment

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT.parent / "docs" / "figures"
BLUE, NAVY, ORANGE, GREY = "#005CA9", "#1A2B4C", "#D95F02", "#8A94A6"
TEAL = "#1B9E77"
COLORS = {"resnet": TEAL, "cnn": BLUE, "mlp": ORANGE}
NAMES = {"resnet": "ResNet-18", "cnn": "CNN (scratch)", "mlp": "MLP"}
ARCHS = ("resnet", "cnn", "mlp")  # main model first
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def box(ax, xy, wh, text, color=BLUE, fc="#F0F5FA", size=9):
    ax.add_patch(FancyBboxPatch(xy, *wh, boxstyle="round,pad=0.02,rounding_size=0.08", ec=color, fc=fc, lw=1.4))
    ax.text(xy[0] + wh[0] / 2, xy[1] + wh[1] / 2, text, ha="center", va="center", fontsize=size, color=NAVY)


def arrow(ax, a, b, color=NAVY):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.3, color=color))


# ------------------------------------------------------------------ system block diagram
def system_diagram():  # block diagram: Input -> Module 1 -> Preprocessing -> Model -> UI
    fig, ax = plt.subplots(figsize=(12.8, 4.1))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 4.1)
    ax.axis("off")
    stages = [("Input", "Image .jpg/.png\nVideo .mp4\nWebcam / stream", GREY),
              ("Module 1 · classical", "Color: α, β, γ, histogram,\ngrayscale\nGeometry: rotate, scale,\nshift, flip\nSmoothing: mean, Gauss,\nmedian", BLUE),
              ("Preprocessing", f"Square padding (border\ncolor), resize 160×160\n(ResNet; {SIZE}×{SIZE} for\nCNN/MLP), INTER_AREA\nDivide by 255, normalize", BLUE),
              ("Model", f"ResNet-18 (ImageNet init.)\nor CNN / MLP baselines\n{len(CLASSES)} logits → softmax\nTop-1 + {len(CLASSES)}-class probs", ORANGE),
              ("UI (Module 2)", "Original vs. processed\nLabel, confidence %, ms\nProbability chart\nSnapshot / export\nPNG, MP4", NAVY)]
    w, gap = 2.2, 0.3
    for i, (title, body, color) in enumerate(stages):
        x = 0.1 + i * (w + gap)
        box(ax, (x, 1.0), (w, 2.4), "", color)
        ax.text(x + w / 2, 3.08, title, ha="center", fontsize=9.5, fontweight="bold", color=color)
        ax.text(x + w / 2, 2.1, body, ha="center", va="center", fontsize=7.6, color=NAVY, linespacing=1.5)
        if i:
            arrow(ax, (x - gap + .02, 2.2), (x - .02, 2.2))
    box(ax, (2.6, 0.05), (2.2, .55), "Streamlit sliders\ncontrol Module 1", BLUE, "white", 8)
    arrow(ax, (3.7, .62), (3.7, .98), BLUE)
    box(ax, (5.1, 0.05), (2.2, .55), "Select checkpoint, classify\noriginal/processed image", ORANGE, "white", 8)
    arrow(ax, (6.2, .62), (6.2, .98), ORANGE)
    save(fig, "system.png")


# ------------------------------------------------------------------ the two model architectures
def model_diagram():  # the three architectures drawn with their real parameter counts
    fig, (r, a, b) = plt.subplots(3, 1, figsize=(11, 6.3), gridspec_kw={"height_ratios": [1.3, 1.5, 1]})
    r.set_ylim(0, 2.2)
    n_res = f"{count_params(build('resnet')):,}"
    r.set_title(f"ResNet-18, ImageNet initialisation, fine-tuned ({n_res} parameters, {len(CLASSES)} classes)", loc="left", fontsize=10, color=NAVY, fontweight="bold")
    res_stages = [("RGB image\n3×160×160", ORANGE), ("Conv7×7/2 64\nBN · ReLU\nMaxPool 3×3/2\n64×40×40", BLUE), ("2 blocks\n64\n64×40×40", BLUE), ("2 blocks\n128, /2\n128×20×20", BLUE),
                  ("2 blocks\n256, /2\n256×10×10", BLUE), ("2 blocks\n512, /2\n512×5×5", BLUE), ("Global\naverage\n512", BLUE), (f"Linear\n512→{len(CLASSES)}\nsoftmax", ORANGE)]
    x = .1
    for i, (t, c) in enumerate(res_stages):
        box(r, (x, .45), (1.1, 1.3), t, c, size=6.8)
        if i:
            arrow(r, (x - .19, 1.1), (x - .02, 1.1))
        x += 1.1 + .19
    for ax in (r, a, b):
        ax.set_xlim(0, 11)
        ax.axis("off")
    a.set_ylim(0, 3)
    w = RECIPE["cnn"]["width"]  # channel multiplier of the trained CNN
    n_cnn, n_mlp = (f"{count_params(build(k, width=w)):,}" for k in ("cnn", "mlp"))
    k, d = len(CLASSES), SIZE
    a.set_title(f"CNN trained from scratch ({n_cnn} parameters, {k} classes)", loc="left", fontsize=10, color=NAVY, fontweight="bold")
    blk = lambda c, n: (f"Conv3×3 {c * w}\nBN · ReLU · MaxPool\n{c * w}×{d // n}×{d // n}")
    stages = [(f"RGB image\n3×{d}×{d}", 1.55), (blk(16, 2), 1.45), (blk(32, 4), 1.3), (blk(64, 8), 1.15), (blk(64, 16), 1.0),
              (f"Global\naverage\n{64 * w}", .8), (f"Linear\n{64 * w}→{k}\nsoftmax", .8)]
    x = .1
    for i, (t, h) in enumerate(stages):
        wd = 1.3
        box(a, (x, 1.5 - h / 2 * 1.0), (wd, h), t, BLUE if i not in (0, 6) else ORANGE, size=7.2)
        if i:
            arrow(a, (x - .22, 1.5), (x - .02, 1.5))
        x += wd + .22
    b.set_ylim(0, 1.6)
    b.set_title(f"MLP baseline ({n_mlp} parameters, {k} classes)", loc="left", fontsize=10, color=NAVY, fontweight="bold")
    flat = f"{3 * d * d:,}"
    parts = [(f"RGB image 3×{d}×{d}\nnormalized, flattened\n{flat}", ORANGE), (f"Linear {flat}→64\nTanh (derivative 1−tanh²)\ndropout 0.2", BLUE), (f"Linear 64→{k}\n{k} logits\nsoftmax", ORANGE)]
    x = .6
    for i, (t, c) in enumerate(parts):
        box(b, (x, .3), (2.8, 1.0), t, c, size=8)
        if i:
            arrow(b, (x - .8, .8), (x - .02, .8))
        x += 3.6
    save(fig, "models.png")


# ------------------------------------------------------------------ sample images and augmentation
def samples(splits):
    x, y = splits["train"][0], splits["train"][1]
    rng = np.random.default_rng(1)
    tens = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255
    gen = torch.Generator().manual_seed(3)
    fig, axes = plt.subplots(len(CLASSES), 6, figsize=(10, 10.6))
    for r, c in enumerate(range(len(CLASSES))):
        idx = rng.choice(np.flatnonzero(y == c), 3, replace=False)
        for k, i in enumerate(idx):
            axes[r, k].imshow(x[i])
            aug = augment(tens[i:i + 1], gen)[0].permute(1, 2, 0).numpy()
            axes[r, 3 + k].imshow(aug)
        axes[r, 0].set_ylabel(CLASSES[c], fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    axes[0, 1].set_title(f"Original {SIZE}×{SIZE} (baseline input)", fontsize=10)
    axes[0, 4].set_title("After augmentation (one random draw)", fontsize=10)
    fig.tight_layout()
    save(fig, "samples.png")


# ------------------------------------------------------------------ learning curves
def loss_curves():
    rows = read_csv(RESULTS / "history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    for arch in ARCHS:
        for split, ls in (("train", "--"), ("val", "-")):
            ep = sorted({int(r["epoch"]) for r in rows if r["model"] == arch})
            mat = np.array([[float(r[f"{split}_loss"]) for r in rows if r["model"] == arch and int(r["epoch"]) == e] for e in ep])
            m = mat.mean(1)
            axes[0].plot(ep, m, ls, color=COLORS[arch], label=f"{NAMES[arch]} {'train' if split == 'train' else 'validation'}")
            if split == "val":  # min-max range over 3 seeds (log scale, so no ± standard deviation)
                axes[0].fill_between(ep, mat.min(1), mat.max(1), color=COLORS[arch], alpha=.15)
            acc = np.array([[float(r[f"{split}_acc"]) for r in rows if r["model"] == arch and int(r["epoch"]) == e] for e in ep]).mean(1)
            axes[1].plot(ep, acc * 100, ls, color=COLORS[arch])
    axes[0].axhline(np.log(len(CLASSES)), color=GREY, ls=":", lw=1)
    axes[0].text(48, np.log(len(CLASSES)) * 1.04, f"ln {len(CLASSES)} (uniform guess)", color=GREY, fontsize=8, ha="right")
    axes[0].set_yscale("log")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy (log)", title="Cross-entropy: mean, band = min-max over 3 seeds")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy", ylim=(30, 101))
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "loss.png")


# ------------------------------------------------------------------ confusion matrix
def confusion_figure(seed=None):
    preds = read_csv(RESULTS / "predictions.csv")
    seed = seed or sorted({int(r["seed"]) for r in preds})[0]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    for ax, arch in zip(axes, ARCHS):
        rows = [r for r in preds if r["model"] == arch and int(r["seed"]) == seed]
        cm = confusion([CLASSES.index(r["true"]) for r in rows], [CLASSES.index(r["pred"]) for r in rows], len(CLASSES))
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, f"{cm[i, j]}\n{norm[i, j] * 100:.1f}%", ha="center", va="center",
                        color="white" if norm[i, j] > .55 else NAVY, fontsize=8)
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set(xlabel="Predicted", ylabel="True label", title=f"{NAMES[arch]} (seed {seed}), accuracy {np.trace(cm) / cm.sum() * 100:.2f}%")
        ax.spines[:].set_visible(False)
    fig.tight_layout()
    save(fig, "confusion.png")


def error_examples(root):
    """Up to 8 test images misclassified by the ResNet (pooled over three seeds), with true label, predicted label, probability and seed."""
    preds = [r for r in read_csv(RESULTS / "predictions.csv") if r["model"] == "resnet"]
    wrong = [r for r in preds if r["true"] != r["pred"]]
    if not wrong:
        return False
    wrong.sort(key=lambda r: -max(float(r[f"p_{c}"]) for c in CLASSES))
    wrong = wrong[:8]
    fig, axes = plt.subplots(1, len(wrong), figsize=(2.1 * len(wrong), 2.6), squeeze=False)
    for ax, r in zip(axes[0], wrong):
        ax.imshow(cv2.cvtColor(cv2.imread(str(Path(root) / r["image"])), cv2.COLOR_BGR2RGB))
        ax.set_title(f"true {r['true']}, predicted {r['pred']} {float(r['p_' + r['pred']]) * 100:.0f}%\nseed {r['seed']}", fontsize=8, color=ORANGE)
        ax.axis("off")
    fig.tight_layout()
    save(fig, "errors.png")
    return True


# ------------------------------------------------------------------ robustness to filters
def robustness_curves():
    rows = read_csv(RESULTS / "robustness.csv")
    order, seen = [], set()
    for r in rows:
        key = (r["family"], r["level"])
        if key not in seen:
            seen.add(key)
            order.append(key)
    fams = []
    for f, _ in order:
        if f not in fams:
            fams.append(f)

    def stat(fam, level, arch, key):
        v = np.array([float(r[key]) for r in rows if (r["family"], r["level"], r["model"]) == (fam, level, arch)])
        return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0

    base = {a: stat("none", "-", a, "accuracy")[0] for a in ARCHS}
    multi = [f for f in fams if f not in ("none",) and sum(k[0] == f for k in order) > 2]
    assert len(multi) == 10, multi
    fig = plt.figure(figsize=(12, 7.6))
    gs = fig.add_gridspec(3, 4)
    axs = [fig.add_subplot(gs[i // 4, i % 4]) for i in range(10)]
    for ax, fam in zip(axs, multi):
        levels = [l for f, l in order if f == fam]
        for arch in ARCHS:
            m = np.array([stat(fam, l, arch, "accuracy") for l in levels])
            ax.errorbar(range(len(levels)), m[:, 0] * 100, m[:, 1] * 100, color=COLORS[arch], marker="o", ms=4, capsize=2, label=NAMES[arch])
            ax.axhline(base[arch] * 100, color=COLORS[arch], ls=":", lw=.8)
        ax.axhline(100 / len(CLASSES), color=GREY, ls="--", lw=.8)
        ax.set_xticks(range(len(levels)), levels, fontsize=8, rotation=0)
        ax.set(title=fam, ylim=(0, 102))
    singles = [(f, l) for f, l in order if f != "none" and f not in multi]
    ax = fig.add_subplot(gs[2, 2:])  # wide panel for the single-level operations
    xs = np.arange(len(singles))
    for k, arch in enumerate(ARCHS):
        m = np.array([stat(f, l, arch, "accuracy") for f, l in singles])
        ax.bar(xs + (k - 1) * .27, m[:, 0] * 100, .27, yerr=m[:, 1] * 100, color=COLORS[arch], capsize=2, label=NAMES[arch])
    ax.set_xticks(xs, [f"{f}\n{l}" if l != "-" else f for f, l in singles], fontsize=7, rotation=55, ha="right")
    ax.axhline(100 / len(CLASSES), color=GREY, ls="--", lw=.8)
    ax.set(title="Single-level operations", ylim=(0, 102))
    for ax in (axs[0], axs[4], axs[8]):
        ax.set_ylabel("Test accuracy (%)")
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=3)  # legend in the free corner of the wide panel (not over the curves)
    fig.text(.995, .02, "Dotted: unfiltered accuracy. Dashed grey: chance level (16.7%).", ha="right", fontsize=8, color=GREY)
    fig.tight_layout()
    save(fig, "robustness.png")


def filter_examples(root, test_rows, pick=("plastic", 0)):
    """One test image passed through representative filters; shows the label and probability of the ResNet from the first seed."""
    clf = pl.Classifier(sorted((RESULTS / "models").glob("resnet_s*.pt"))[0])
    # Pick the first test image of class pick[0] that the first-seed ResNet classifies correctly with confidence > 0.8, so the effect of each filter is visible.
    for path in [r[0] for r in test_rows if r[1] == pick[0]]:
        img = cv2.cvtColor(cv2.imread(str(Path(root) / path)), cv2.COLOR_BGR2RGB)
        label, conf = pl.top1(clf.predict(img)[0])
        if label == pick[0] and conf > .8:
            break
    wanted = [("none", "-"), ("brightness", "-90"), ("brightness", "+90"), ("gamma", "0.4"), ("equalize", "Y"), ("grayscale", "-"),
              ("rotate", "45°"), ("rotate", "90°"), ("scale", "x0.5"), ("shift", "30%"), ("gaussian blur", "k=15"), ("median blur", "k=15"),
              ("noise", "σ=50"), ("noise+median", "σ=25,k=5"), ("edge", "sobel"), ("edge", "laplacian")]
    ops = {(f, l): fn for f, l, fn in conditions()}
    fig, axes = plt.subplots(2, 8, figsize=(13, 3.9))
    for ax, key in zip(axes.ravel(), wanted):
        out = ops[key](img)
        probs, _ = clf.predict(out)
        label, conf = pl.top1(probs)
        ax.imshow(out)
        ok = label == pick[0]
        ax.set_title((key[0] if key[1] == "-" else f"{key[0]} {key[1]}") + f"\n{label} {conf * 100:.0f}%", fontsize=7.5, color=BLUE if ok else ORANGE)
        ax.axis("off")
    fig.tight_layout()
    save(fig, "filters.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_ROOT))
    a = ap.parse_args()
    system_diagram()
    model_diagram()
    sp = load_splits(a.data, manifest=False)
    samples(sp)
    if (RESULTS / "history.csv").exists():
        loss_curves()
        confusion_figure()
        error_examples(a.data)
    if (RESULTS / "robustness.csv").exists():
        robustness_curves()
        filter_examples(a.data, sp["test"][2])
