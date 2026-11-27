"""Choose the CNN width and augmentation strength using validation ONLY (separate pilot seed, no test data).

The first training run (CNN 16-32-64-64, full augmentation) reached only about 61% accuracy even on the clean train set, i.e. it lacked
capacity to learn. This script tries a few configurations and writes results/pilot.csv. The winning configuration is copied into train.RECIPE.
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from prepare_data import RESULTS

PILOT_SEED, PILOT_EPOCHS = 24127431, 20  # separate pilot seed, not one of the three reported seeds
CONFIGS = [("w1_aug1.0", 1, 1.0), ("w1_aug0.5", 1, 0.5), ("w2_aug1.0", 2, 1.0), ("w2_aug0.5", 2, 0.5)]  # (name, channel-width multiplier, augmentation strength)


def run(config):
    import torch
    from prepare_data import load_splits
    from pipeline import to_tensor
    from train import fit
    name, width, aug = config
    torch.set_num_threads(4)  # four configurations run in parallel processes, so 4 threads each
    splits = load_splits(manifest=False)  # do not overwrite the split manifest from a pilot
    data = {"xtr": to_tensor(splits["train"][0]), "ytr": torch.from_numpy(splits["train"][1]),  # train and validation only: no test data
            "xva": to_tensor(splits["validation"][0]), "yva": torch.from_numpy(splits["validation"][1])}
    _, hist, info = fit("cnn", PILOT_SEED, data, epochs=PILOT_EPOCHS, log=lambda *_: None, overrides=dict(width=width, aug=aug))
    best = [h for h in hist if h["epoch"] == info["best_epoch"]][0]  # history row of the selected epoch
    return dict(config=name, width=width, aug=aug, best_epoch=info["best_epoch"], val_loss=best["val_loss"], val_acc=best["val_acc"],
                train_acc_clean=best["train_acc"], seconds=info["seconds"])


if __name__ == "__main__":
    with ProcessPoolExecutor(len(CONFIGS)) as pool:  # run the configurations in parallel
        rows = list(pool.map(run, CONFIGS))
    with open(RESULTS / "pilot.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
