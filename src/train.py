"""Train multiclass ResNet-18 (ImageNet initialisation), CNN and MLP (softmax + cross-entropy) over three seeds, select the checkpoint by validation, and score on test.

`--archs` trains a subset: its results are merged into the existing summary.json / history.csv / predictions.csv (other models are kept).
"""
import argparse
import csv
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch.nn import functional as F

from background import composite, foreground_masks
from metrics import report
from model import ARCHS, build, count_params, set_stats
from pipeline import CLASSES, SIZE, to_tensor
from prepare_data import DATA_ROOT, RESULTS, load_splits

SEEDS = (24127432, 24127433, 24127434)
DEVICE = torch.device("cpu")  # set by set_device(); defaults to CPU so importing from other modules does not change behavior


def set_device(name="auto"):
    """Choose the training device: auto = CUDA if available, otherwise CPU."""
    global DEVICE
    DEVICE = torch.device("cuda" if name == "auto" and torch.cuda.is_available() else ("cpu" if name == "auto" else name))
    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True  # more reproducible results across runs (may be slightly slower)
    return DEVICE
BATCH, MAX_GRAD_NORM = 64, 5.0
HISTORY_COLS = ["model", "seed", "epoch", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"]
# Recipe fixed BEFORE scoring on test (only train/validation were inspected): pick the checkpoint with the lowest validation cross-entropy, no class weights.
# CNN: width 2 and augmentation 0.5 chosen from results/pilot.csv (tune.py, validation only). The MLP uses the same augmentation strength, with no separate tuning.
# ResNet-18: ImageNet initialisation, 12 epochs, lr 5e-4, 160 px, chosen from results/pilot_pretrained.json (validation only: lowest validation cross-entropy of
# resnet18 at 96/128/160 px, mobilenet_v3_small and efficientnet_b0). Input statistics are the ImageNet ones and are not re-estimated.
RECIPE = {"resnet": dict(epochs=12, lr=5e-4, wd=1e-2, width=1, aug=0.5, size=160, pretrained=True),
          "cnn": dict(epochs=50, lr=3e-3, wd=1e-2, width=2, aug=0.5), "mlp": dict(epochs=100, lr=1e-3, wd=1e-2, width=1, aug=0.5)}


def augment(x, gen, strength=1.0):
    """Horizontal flip, rotation ±20°, scaling 0.85-1.15, shift ±10%, brightness change 0.7-1.3 and color-channel shift ±10% (all multiplied by strength).

    Each image gets independent parameters on every pass. Borders replicate edge pixels (the dataset background is a bright backdrop).
    """
    n = len(x)
    dev = x.device  # random generator lives on the CPU (reproducible); results are moved to x's device
    rnd = lambda lo, hi, *shape: (lo + (hi - lo) * torch.rand(n, *shape, generator=gen)).to(dev)
    flip = torch.where(torch.rand(n, generator=gen) < .5, -1.0, 1.0).to(dev)
    ang = torch.deg2rad(rnd(-20 * strength, 20 * strength))
    scale = rnd(1 - .15 * strength, 1 + .15 * strength)
    c, s = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([c * flip, -s, rnd(-.2 * strength, .2 * strength)], 1),   # shift ±10% = ±0.2 in [-1, 1] coordinates
                         torch.stack([s * flip, c, rnd(-.2 * strength, .2 * strength)], 1)], 1)
    grid = F.affine_grid(theta, tuple(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    out = out * rnd(1 - .3 * strength, 1 + .3 * strength, 1, 1, 1) * rnd(1 - .1 * strength, 1 + .1 * strength, 3, 1, 1)
    return out.clamp(0, 1)


def loss_fn(logits, y):
    """1-logit head: binary cross-entropy. Head with C >= 2 logits: softmax + cross-entropy."""
    if logits.ndim == 1:
        return F.binary_cross_entropy_with_logits(logits, y.float())
    return F.cross_entropy(logits, y)


@torch.no_grad()
def evaluate(model, x, y, batch=256):
    """Mean loss, accuracy and probabilities (sigmoid or softmax) on unaugmented images."""
    model.eval()
    dev = next(model.parameters()).device
    x, y = x.to(dev), y.to(dev)
    logits = torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])
    if logits.ndim == 1:
        return loss_fn(logits, y).item(), ((logits > 0).long() == y).float().mean().item(), logits.sigmoid().cpu()
    return loss_fn(logits, y).item(), (logits.argmax(1) == y).float().mean().item(), logits.softmax(1).cpu()


def fit(arch, seed, data, epochs=None, log=print, classes=len(CLASSES), overrides=None):
    """Train one (architecture, seed). Returns (best model by val loss, history, info)."""
    cfg = dict(RECIPE[arch], **({"epochs": epochs} if epochs else {}), **(overrides or {}))
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    xtr, ytr, xva, yva = (data[k].to(DEVICE) for k in ("xtr", "ytr", "xva", "yva"))
    mtr = data["mtr"].to(DEVICE) if cfg.get("bg") else None  # object masks of the train images (background randomisation)
    model = build(arch, classes, cfg["width"], cfg.get("size", SIZE), cfg.get("pretrained", False)).to(DEVICE)
    if arch != "resnet":
        set_stats(model, xtr)  # per-channel mean/std from unaugmented train (the ResNet keeps the ImageNet statistics it was pretrained with)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"], eta_min=cfg["lr"] * .02)
    best, history, t_train = None, [], 0.0
    for epoch in range(cfg["epochs"] + 1):
        if epoch:
            model.train()
            t0 = time.perf_counter()
            for idx in torch.randperm(len(xtr), generator=gen).split(BATCH):
                xb = xtr[idx] if mtr is None else composite(xtr[idx], mtr[idx], gen, cfg["bg"])  # new random background for a fraction cfg["bg"] of the batch
                loss = loss_fn(model(augment(xb, gen, cfg["aug"])), ytr[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                opt.step()
            sched.step()
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()  # time correctly despite asynchronous GPU execution
            t_train += time.perf_counter() - t0
        tl, ta, _ = evaluate(model, xtr, ytr)
        vl, va, _ = evaluate(model, xva, yva)
        history.append(dict(model=arch, seed=seed, epoch=epoch, train_loss=tl, train_acc=ta, val_loss=vl,
                            val_acc=va, seconds=t_train))
        if epoch and (best is None or vl < best[0]):
            best = (vl, epoch, {k: v.clone() for k, v in model.state_dict().items()})
        if epoch % 5 == 0:
            log(f"{arch} seed {seed} epoch {epoch:2d} train {tl:.4f}/{ta:.3f} val {vl:.4f}/{va:.3f}")
    model.load_state_dict(best[2])
    return model, history, dict(best_epoch=best[1], val_loss=best[0], seconds=t_train, epochs=cfg["epochs"], width=cfg["width"], aug=cfg["aug"], size=cfg.get("size", SIZE))


def compress(state, min_numel=10_000):
    """Store large float tensors (MLP hidden layers) in fp16 to keep the checkpoints small; small tensors (BatchNorm, bias) stay fp32."""
    return {k: v.half() if v.is_floating_point() and v.numel() >= min_numel else v for k, v in state.items()}


def summarize(per_seed):
    """Mean and sample standard deviation (n-1) of accuracy and macro-F1 across seeds."""
    out = {}
    for key in ("accuracy", "macro_f1"):
        v = [s[key] for s in per_seed]
        out[key] = {"mean": mean(v), "std": stdev(v) if len(v) > 1 else 0.0}
    return out


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def run(root=DATA_ROOT, output=RESULTS, archs=ARCHS, seeds=SEEDS, epochs=None, device="auto"):
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    set_device(device)
    output = Path(output)
    (output / "models").mkdir(parents=True, exist_ok=True)
    manifest = output.resolve() == Path(RESULTS).resolve()  # trial runs do not overwrite split_manifest.csv
    # Previous results of the models that are NOT retrained now are kept (history.csv, predictions.csv, summary.json are merged).
    old_summary = json.loads((output / "summary.json").read_text()) if (output / "summary.json").exists() else {}  # results of earlier runs: models that are not retrained now are kept
    history, preds, summary = [], [], {"classes": CLASSES, "seeds": list(seeds), "models": {}}  # rows of this run plus the kept rows of the other models
    for arch in old_summary.get("models", {}):
        if arch not in archs:
            summary["models"][arch] = old_summary["models"][arch]
    for name, rows in (("history.csv", history), ("predictions.csv", preds)):
        if (output / name).exists() and old_summary:
            old = read_rows(output / name)[1:]
            rows += [r for r in old if r[0] not in archs]
    by_size, last = {}, None  # images and tensors are loaded once per input size (ResNet 160 px, baselines 96 px)
    for arch in archs:
        size = RECIPE[arch].get("size", SIZE)  # input size of this architecture
        if size not in by_size:  # the images are loaded once per input size
            splits = load_splits(root, manifest=manifest and not by_size, size=size)
            by_size[size] = (splits, {"xtr": to_tensor(splits["train"][0]), "ytr": torch.from_numpy(splits["train"][1]),
                                      "xva": to_tensor(splits["validation"][0]), "yva": torch.from_numpy(splits["validation"][1])},
                             to_tensor(splits["test"][0]), torch.from_numpy(splits["test"][1]))
        splits, data, xte, yte = by_size[size]
        last, test_rows = splits, splits["test"][2]
        runs, new_hist = [], []
        for seed in seeds:
            model, hist, info = fit(arch, seed, data, epochs)  # train one (architecture, seed); returns the best epoch by validation CE
            new_hist += hist
            ship = compress(model.state_dict())  # fp16 copy of the large tensors: this is what is saved and scored
            model.load_state_dict(ship)  # score test with exactly the weights that will be saved (rounded to fp16)
            _, _, prob = evaluate(model, xte, yte)  # the test set is scored once, with the weights that are saved
            pred = prob.argmax(1).numpy()
            rep = report(yte.numpy(), pred, len(CLASSES))  # accuracy, per-class precision/recall/F1, macro-F1, confusion matrix
            runs.append(dict(seed=seed, params=count_params(model), **info, **rep))
            torch.save({"arch": arch, "classes": CLASSES, "seed": seed, "epoch": info["best_epoch"], "width": info["width"], "size": info["size"],  # checkpoint stores the architecture, the input size, the width and the weights
                        "state": {k: v.cpu() for k, v in ship.items()}}, output / "models" / f"{arch}_s{seed}.pt")
            (output / "models" / f"{arch}_s{seed}.ood.npz").unlink(missing_ok=True)  # statistics of the old network are stale now
            preds += [[arch, seed, r[0], r[1], CLASSES[p], *map(float, pr)]
                      for r, p, pr in zip(test_rows, pred, prob.numpy())]
            print(f"== {arch} seed {seed}: test acc {rep['accuracy']:.4f} macro-F1 {rep['macro_f1']:.4f}")
        history += [[str(h[k]) for k in HISTORY_COLS] for h in new_hist]  # history rows are written in the fixed column order
        env = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "threads": torch.get_num_threads(),
               "device": str(DEVICE), "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None}
        summary["models"][arch] = {"runs": runs, **summarize(runs), "environment": env, "input_size": size}  # per-seed results, mean and standard deviation, device, input size
    cal = output / "reject_calibration.json"
    if cal.exists():  # thresholds of the retrained checkpoints are stale: drop only those entries (rerun ood_check.py to refresh them)
        data = json.loads(cal.read_text())
        cal.write_text(json.dumps({k: v for k, v in data.items() if not any(k.startswith(f"{a}_s") for a in archs)}))
    summary["environment"] = summary["models"][archs[-1]]["environment"]
    summary["split_counts"] = {k: np.bincount(v[1], minlength=len(CLASSES)).tolist() for k, v in last.items()}  # number of images per class in each split
    test_counts = np.bincount(last["test"][1], minlength=len(CLASSES))
    # Reference levels: random guessing 1/C and always guessing the largest class on the test set (the dataset is class-imbalanced).
    summary["baselines"] = {"chance": 1 / len(CLASSES), "majority_class_test_accuracy": float(test_counts.max() / test_counts.sum()),
                            "majority_class": CLASSES[int(test_counts.argmax())]}
    with open(output / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HISTORY_COLS)
        w.writerows(history)
    with open(output / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "seed", "image", "true", "pred", *[f"p_{c}" for c in CLASSES]])
        w.writerows(preds)
    (output / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(DATA_ROOT), help="directory containing dataset-resized/ (TrashNet)")
    ap.add_argument("--output", default=str(RESULTS))
    ap.add_argument("--epochs", type=int, help="override the number of epochs (quick check)")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"), help="auto = GPU if available")
    ap.add_argument("--archs", nargs="+", choices=ARCHS, default=list(ARCHS), help="train only these models; the others keep their saved results")
    ap.add_argument("--quick", action="store_true", help="1 seed, 2 epochs, always write to a temp directory (ignores --output)")
    a = ap.parse_args()
    if a.quick:  # trial run: write to a temp directory so real results in results/ are not overwritten
        run(a.data, tempfile.mkdtemp(prefix="lab03_quick_"), archs=tuple(a.archs), seeds=SEEDS[:1], epochs=2, device=a.device)
    else:
        run(a.data, a.output, archs=tuple(a.archs), epochs=a.epochs, device=a.device)
