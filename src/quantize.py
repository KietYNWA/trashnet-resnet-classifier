"""Weight-only int8 storage for the shipped checkpoint (the fp16 ResNet-18 file is 22 MB, the int8 file about 11 MB).

Every float tensor with at least `min_numel` elements and 2+ dimensions (convolution and linear weights) is stored as int8 with one fp32 scale
per output channel (scale = max|w| / 127). Small tensors (BatchNorm, biases, the input statistics) stay as they are. `Classifier` dequantises on
load, so inference code is unchanged. Usage: python quantize.py results/models/resnet_s24127432.pt out.pt
"""
import sys

import torch

SCALE = ".scale"  # suffix of the key holding the per-channel scales of a quantised tensor


def quantize_state(state, min_numel=10_000):
    out = {}  # result state dict
    for k, v in state.items():
        if v.is_floating_point() and v.ndim >= 2 and v.numel() >= min_numel:  # only conv/linear weights are large enough to be worth quantising
            w = v.float()  # work in fp32 (the stored checkpoint may hold fp16)
            scale = (w.flatten(1).abs().amax(1) / 127).clamp_min(1e-12)  # one scale per output channel: largest absolute weight / 127
            out[k] = torch.round(w / scale.view(-1, *[1] * (w.ndim - 1))).clamp(-127, 127).to(torch.int8)  # round to the nearest int8 level in [-127, 127]
            out[k + SCALE] = scale  # scales stay in fp32
        else:
            out[k] = v  # BatchNorm statistics, biases and input statistics are copied unchanged
    return out


def dequantize_state(state):
    out = {}
    for k, v in state.items():
        if k.endswith(SCALE):  # scale tensors are consumed together with their weight
            continue
        out[k] = v.float() * state[k + SCALE].view(-1, *[1] * (v.ndim - 1)) if k + SCALE in state else v  # w ~= int8 weight x its channel scale; tensors without a scale are returned as they are
    return out


def quantize_checkpoint(src, dst):
    ckpt = torch.load(src, map_location="cpu", weights_only=True)  # weights_only=True: only tensors are read, no pickled code
    ckpt = dict(ckpt, state=quantize_state({k: v.float() if v.is_floating_point() else v for k, v in ckpt["state"].items()}), quant="int8")  # copy the checkpoint with quantised weights and a "quant" marker that Classifier checks
    torch.save(ckpt, dst)  # the int8 file is about half the size of the fp16 one


if __name__ == "__main__":
    quantize_checkpoint(sys.argv[1], sys.argv[2])
