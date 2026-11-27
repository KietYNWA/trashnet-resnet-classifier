"""Effect of the int8 weight storage (quantize.py) on the first ResNet-18 seed: accuracy and the Mahalanobis rejection rate with the SAME thresholds.

Writes results/quantize_check.json. The thresholds come from the fp16 model (reject_calibration.json), so the rejected fraction of the validation images
at q=5 should stay close to 5% if the int8 features behave like the fp16 ones. Needs the TrashNet images in src/data.
"""
import json
import tempfile
from pathlib import Path

import pipeline as pl
from prepare_data import RESULTS, load_splits
from quantize import quantize_checkpoint

SEED_CKPT = "resnet_s24127432"


def main():
    splits = load_splits(manifest=False, size=160)  # validation and test images at the ResNet input size
    thr = float(json.loads((RESULTS / "reject_calibration.json").read_text())[SEED_CKPT]["quantiles"]["mahalanobis"]["5"])  # Mahalanobis threshold for q=5 computed on the validation images with the fp16 model
    out = {"checkpoint": SEED_CKPT, "mahalanobis_threshold_q5": thr}
    with tempfile.TemporaryDirectory() as tmp:
        int8 = Path(tmp) / f"{SEED_CKPT}.pt"
        quantize_checkpoint(RESULTS / "models" / f"{SEED_CKPT}.pt", int8)  # write the int8 version to a temporary folder
        out["size_bytes"] = {"fp16": (RESULTS / "models" / f"{SEED_CKPT}.pt").stat().st_size, "int8": int8.stat().st_size}  # file sizes in bytes
        for name, path in (("fp16", RESULTS / "models" / f"{SEED_CKPT}.pt"), ("int8", int8)):
            clf = pl.Classifier(path)  # fp16 and int8 models are evaluated with identical code
            clf.ood = pl.Classifier(RESULTS / "models" / f"{SEED_CKPT}.pt").ood  # same class statistics for both (they sit next to the fp16 file)
            row = {}
            for split in ("validation", "test"):
                x, y, _ = splits[split]
                scores, logits = clf.scores_batch(x), clf.logits_batch(x)  # scores of every image and the logits for the accuracy
                row[split] = {"accuracy": float((logits.argmax(1) == y).mean()), "rejected_q5": float((scores["mahalanobis"] < thr).mean())}  # accuracy and the share of images rejected with the fp16 threshold
            out[name] = row
    (RESULTS / "quantize_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
