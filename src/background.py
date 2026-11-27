"""Background randomisation for training: cut the object out of the plain TrashNet backdrop and paste it on random backgrounds.

TrashNet shows one object on a white/grey board, so a network trained on it has never seen another background and fails on web photos.
foreground_masks() finds the object with classical image processing (colour distance to the border colour, Otsu, morphology);
composite() replaces the background of a random subset of a training batch. All backgrounds are procedural (no external images), in two groups:
TRAIN_FAMILIES are used for training, HELDOUT_FAMILIES only to measure generalisation to backgrounds the network never trained on.
"""
import cv2
import numpy as np
import torch
from torch.nn import functional as F

TRAIN_FAMILIES = ("solid", "gradient", "smooth", "clutter")
HELDOUT_FAMILIES = ("stripes", "checker", "texture")


def foreground_mask(img):
    """uint8 RGB (H, W, 3) with a plain background -> float mask (H, W) in [0, 1]: 1 on the object, soft edges."""
    h, w = img.shape[:2]
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).astype(np.float32)
    dist = np.linalg.norm(img.astype(np.float32) - np.median(border, axis=0), axis=2)  # colour distance to the backdrop colour
    d8 = np.clip(dist * 255 / max(dist.max(), 1e-6), 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(cv2.GaussianBlur(d8, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (d8 > min(thr, 60)).astype(np.uint8)  # a low cap keeps pale objects (paper, glass); the cap is a design choice, not tuned on test
    k = max(3, h // 40) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    flood = mask.copy()  # fill holes: background pixels not reachable from the border belong to the object
    cv2.floodFill(flood, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 2)
    mask[flood == 0] = 1
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 0)  # soft edge


def foreground_masks(images):
    """uint8 (N, H, W, 3) -> float32 (N, 1, H, W)."""
    return np.stack([foreground_mask(im) for im in images])[:, None].astype(np.float32)


def _grid(size, device):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, size, device=device), torch.linspace(-1, 1, size, device=device), indexing="ij")
    return xs, ys


def _rand(gen, *shape, device):
    return torch.rand(*shape, generator=gen).to(device)  # generator lives on the CPU (reproducible), result moved to the device


def _smooth(n, size, gen, device):
    """Multi-scale smooth colour noise in [0, 1]."""
    out = 0
    for k, weight in ((2, 1.0), (4, .6), (8, .35), (16, .2)):
        out = out + weight * F.interpolate(_rand(gen, n, 3, k, k, device=device), size=size, mode="bilinear", align_corners=False)
    out = out - out.amin((1, 2, 3), keepdim=True)
    return out / out.amax((1, 2, 3), keepdim=True).clamp_min(1e-6)


def make_backgrounds(family, n, size, gen, device):
    """(n, 3, size, size) float in [0, 1] for one family."""
    xs, ys = _grid(size, device)
    c1, c2 = _rand(gen, n, 3, 1, 1, device=device), _rand(gen, n, 3, 1, 1, device=device)
    theta = (_rand(gen, n, 1, 1, 1, device=device) * 2 * np.pi)
    proj = xs * torch.cos(theta) + ys * torch.sin(theta)  # coordinate along a random direction
    if family == "solid":
        return c1.expand(n, 3, size, size).clone()
    if family == "gradient":
        t = ((proj + 1.5) / 3).clamp(0, 1)
        return c1 * (1 - t) + c2 * t
    if family == "smooth":
        return _smooth(n, size, gen, device)
    if family == "clutter":  # smooth base plus random soft-edged discs and boxes
        out = _smooth(n, size, gen, device)
        for _ in range(7):
            cx, cy = _rand(gen, n, 1, 1, 1, device=device) * 2 - 1, _rand(gen, n, 1, 1, 1, device=device) * 2 - 1
            r = .1 + .35 * _rand(gen, n, 1, 1, 1, device=device)
            box = (_rand(gen, n, 1, 1, 1, device=device) < .5).float()
            d = box * torch.maximum((xs - cx).abs(), (ys - cy).abs()) + (1 - box) * torch.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
            a = torch.sigmoid((r - d) / .02)
            out = out * (1 - a) + _rand(gen, n, 3, 1, 1, device=device) * a
        return out
    if family == "stripes":
        f = 3 + 12 * _rand(gen, n, 1, 1, 1, device=device)
        t = (torch.sin(2 * np.pi * f * proj) > 0).float()
        return c1 * (1 - t) + c2 * t
    if family == "checker":
        f = 2 + 8 * _rand(gen, n, 1, 1, 1, device=device)
        t = ((torch.sin(np.pi * f * xs) * torch.sin(np.pi * f * ys)) > 0).float()
        return c1 * (1 - t) + c2 * t
    if family == "texture":  # fine random texture on a coloured base
        fine = F.interpolate(_rand(gen, n, 3, size // 6, size // 6, device=device), size=size, mode="nearest")
        return (0.5 * c1 + 0.5 * fine).clamp(0, 1)
    raise ValueError(family)


def composite(x, mask, gen, prob=.5, families=TRAIN_FAMILIES):
    """Replace the background of a random fraction `prob` of the batch x (n, 3, H, W) by random backgrounds; mask (n, 1, H, W) is the object."""
    n, size, device = len(x), x.shape[-1], x.device
    pick = _rand(gen, n, device=device) < prob  # which images get a new background
    fam = torch.randint(len(families), (n,), generator=gen).to(device)
    out = x.clone()
    for k, name in enumerate(families):
        idx = torch.nonzero(pick & (fam == k)).flatten()
        if len(idx):
            bg = make_backgrounds(name, len(idx), size, gen, device)
            out[idx] = mask[idx] * x[idx] + (1 - mask[idx]) * bg
    return out
