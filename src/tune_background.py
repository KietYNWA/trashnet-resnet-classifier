"""Does background randomisation help on photos with a different background? Validation ONLY (the test set is never read). Run on a GPU.

TrashNet has one plain backdrop, so a model trained on it fails on web photos. train.fit(bg=p) pastes the object on a random procedural background
in a fraction p of every batch (background.py). Each configuration is trained with the pilot seed and scored on (a) the clean validation images,
(b) the validation objects pasted on backgrounds of the training families, and (c) on HELD-OUT families (stripes, checker, texture) the model never
saw. (b) and (c) are synthetic proxies, not real photos. Writes results/pilot_background.csv and checkpoints to /content/bg_ckpts (not shipped).
"""
import csv
import sys
from pathlib import Path

import torch

import background as bg
from pipeline import to_tensor
from prepare_data import RESULTS, load_splits
from train import evaluate, fit, set_device

PILOT_SEED, SIZE = 24127431, 160
CONFIGS = [("no_bg", dict(bg=0.0)), ("bg0.5", dict(bg=0.5)), ("bg0.8", dict(bg=0.8))]  # bg = fraction of each batch that gets a new background


def pasted(x, m, families, seed):
    """Validation images with the background replaced everywhere (fixed seed, so every configuration sees the same backgrounds)."""
    return bg.composite(x, m, torch.Generator().manual_seed(seed), prob=1.0, families=families)


if __name__ == "__main__":
    dev = set_device("auto")
    sp = load_splits(manifest=False, size=SIZE)
    xtr, xva = to_tensor(sp["train"][0]), to_tensor(sp["validation"][0])
    ytr, yva = torch.from_numpy(sp["train"][1]), torch.from_numpy(sp["validation"][1])
    mtr, mva = (torch.from_numpy(bg.foreground_masks(sp[k][0])) for k in ("train", "validation"))
    data = {"xtr": xtr, "ytr": ytr, "xva": xva, "yva": yva, "mtr": mtr}
    xva_train_fam, xva_heldout = pasted(xva, mva, bg.TRAIN_FAMILIES, 11), pasted(xva, mva, bg.HELDOUT_FAMILIES, 12)
    out_dir = Path("/content/bg_ckpts") if Path("/content").exists() else RESULTS / "bg_ckpts"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, over in CONFIGS:
        model, hist, info = fit("resnet", PILOT_SEED, data, log=lambda *_: None, overrides=over)
        cl, ca, _ = evaluate(model, xva, yva)
        tl, ta, _ = evaluate(model, xva_train_fam, yva)
        hl, ha, _ = evaluate(model, xva_heldout, yva)
        rows.append(dict(config=name, best_epoch=info["best_epoch"], clean_ce=round(cl, 4), clean_acc=round(ca, 4), trainfam_ce=round(tl, 4),
                         trainfam_acc=round(ta, 4), heldout_ce=round(hl, 4), heldout_acc=round(ha, 4)))
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_dir / f"{name}.pt")
        print(rows[-1], flush=True)
    with open(RESULTS / "pilot_background.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
