"""Pilot (train + validation ONLY, the test set is never read): fine-tune ImageNet-pretrained backbones at several input sizes.

Used to choose the ResNet-18 recipe in train.RECIPE. Needs a GPU (it was run on a Colab T4) and torchvision; writes results/pilot_pretrained.json.
"""
import csv, sys, time, json
from pathlib import Path
import cv2, numpy as np, torch, torch.nn as nn
from torch.nn import functional as F
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as pl
from train import augment

ROOT = Path(__file__).resolve().parent
CLASSES = pl.CLASSES
dev = torch.device("cuda")  # this pilot needs a GPU (run on a Colab T4)
print("device:", torch.cuda.get_device_name(0), "torch", torch.__version__, "torchvision", torchvision.__version__, flush=True)

rows = [r for r in csv.DictReader(open(ROOT / "results/split_manifest.csv")) if r["split"] in ("train", "validation")]  # only train and validation rows: the test set is never read here
imgs = {}  # cache of (split, resolution) -> (images, labels), so each size is read from disk once
def load(split, res):
    key = (split, res)
    if key not in imgs:
        sel = [r for r in rows if r["split"] == split]
        arr = np.stack([cv2.resize(pl.pad_square(cv2.cvtColor(cv2.imread(str(ROOT / "data" / r["image"])), cv2.COLOR_BGR2RGB)), (res, res), interpolation=cv2.INTER_AREA) for r in sel])  # BGR->RGB, pad to a square (same as inference), resize to res x res with INTER_AREA
        y = torch.tensor([CLASSES.index(r["class"]) for r in sel])  # class index of every image
        imgs[key] = (torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(255), y)  # uint8 NHWC -> float NCHW in [0, 1]
    return imgs[key]

MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)  # ImageNet channel statistics expected by the pretrained weights
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

def build(name):
    if name == "resnet18":  # each branch: load the ImageNet weights, then replace the last layer by a new 6-class linear layer
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    elif name == "mobilenet_v3_small":
        m = torchvision.models.mobilenet_v3_small(weights=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1); m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(CLASSES))
    elif name == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1); m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(CLASSES))
    return m.to(dev)

@torch.no_grad()
def evaluate(m, x, y):
    m.eval(); out = []  # evaluation mode: no dropout, BatchNorm uses its running statistics
    for i in range(0, len(x), 256):
        out.append(m((x[i:i + 256].to(dev) - MEAN) / STD))  # batches of 256 to bound GPU memory
    lg = torch.cat(out); y = y.to(dev)
    return F.cross_entropy(lg, y).item(), (lg.argmax(1) == y).float().mean().item()  # (validation cross-entropy, accuracy)

def run(name, res, epochs=12, lr=5e-4, aug=0.5, seed=24127431):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)  # pilot seed 24127432-1: not one of the three reported seeds
    xtr, ytr = load("train", res); xva, yva = load("validation", res)  # train and validation images at this resolution
    xtr_d, ytr_d = xtr.to(dev), ytr.to(dev)
    m = build(name)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)  # same optimiser settings as the main recipe (train.py)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr * .02)  # cosine decay to 2% of the initial learning rate
    best = (9, 0, 0); t0 = time.time()  # (lowest validation CE so far, its accuracy, its epoch)
    for ep in range(1, epochs + 1):
        m.train()
        for idx in torch.randperm(len(xtr_d), generator=gen).split(64):
            xb = (augment(xtr_d[idx], gen, aug) - MEAN) / STD  # random augmentation of the batch, then ImageNet normalisation
            loss = F.cross_entropy(m(xb), ytr_d[idx]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()  # one training step: forward, backward, gradient-norm clipping at 5, AdamW update
        sched.step()  # learning-rate schedule advances once per epoch
        vl, va = evaluate(m, xva, yva)  # validation CE and accuracy of this epoch
        if vl < best[0]: best = (vl, va, ep)  # keep the epoch with the lowest validation CE (the selection rule of the main recipe)
    return dict(model=name, res=res, epochs=epochs, best_val_ce=round(best[0], 4), val_acc_at_best=round(best[1], 4), best_epoch=best[2], seconds=round(time.time() - t0))

results = []  # one row per (backbone, input size) combination
for name, res in [("resnet18", 96), ("resnet18", 128), ("resnet18", 160), ("mobilenet_v3_small", 128), ("efficientnet_b0", 128)]:
    r = run(name, res); results.append(r); print(json.dumps(r), flush=True)
json.dump(results, open(ROOT / "results/pilot_pretrained.json", "w"), indent=1)
