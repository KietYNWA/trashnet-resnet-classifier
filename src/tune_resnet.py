"""Check whether stronger regularisation reduces the overfitting of the fine-tuned ResNet-18, using validation ONLY.

The first recipe (augmentation 0.5, weight decay 0.01) reaches 100% accuracy and cross-entropy ~0.004 on the train set while the validation
cross-entropy stays at 0.31-0.35, i.e. the network memorises the train set. This script compares a few regularisation settings with a separate
pilot seed (not one of the three final seeds); the test images are never evaluated (load_splits reads them but only train and validation are used). It writes results/pilot_resnet.csv. Run on a GPU.
"""
import csv

import torch

from pipeline import to_tensor
from prepare_data import RESULTS, load_splits
from train import fit, set_device

PILOT_SEED = 24127431  # separate pilot seed: not one of the three reported seeds
SIZE = 160  # input size chosen by tune_pretrained.py
# (name, overrides to RECIPE["resnet"]); the first row is the current recipe.
CONFIGS = [("aug0.5_wd0.01", dict(aug=0.5, wd=1e-2)), ("aug1.0_wd0.01", dict(aug=1.0, wd=1e-2)),  # (name, overrides of train.RECIPE['resnet']); the first row is the recipe in use
           ("aug1.0_wd0.1", dict(aug=1.0, wd=1e-1)), ("aug1.0_wd0.1_lr2.5e-4", dict(aug=1.0, wd=1e-1, lr=2.5e-4))]

if __name__ == "__main__":
    set_device("auto")  # GPU if available
    splits = load_splits(manifest=False, size=SIZE)  # images at 160 px; only the train and validation parts are used below
    data = {"xtr": to_tensor(splits["train"][0]), "ytr": torch.from_numpy(splits["train"][1]),  # float tensors in [0, 1]; the test split is not put in this dictionary
            "xva": to_tensor(splits["validation"][0]), "yva": torch.from_numpy(splits["validation"][1])}
    rows = []
    for name, overrides in CONFIGS:
        _, hist, info = fit("resnet", PILOT_SEED, data, log=lambda *_: None, overrides=overrides)  # fit() keeps the epoch with the lowest validation CE
        best = [h for h in hist if h["epoch"] == info["best_epoch"]][0]  # history row of the selected epoch
        rows.append(dict(config=name, best_epoch=info["best_epoch"], val_loss=round(best["val_loss"], 4), val_acc=round(best["val_acc"], 4),  # validation figures plus the train figures at the same epoch (to see the gap)
                         train_loss=round(best["train_loss"], 4), train_acc=round(best["train_acc"], 4), seconds=round(info["seconds"])))
        print(rows[-1], flush=True)
    with open(RESULTS / "pilot_resnet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
