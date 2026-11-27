"""Three multiclass models: an MLP baseline (Tanh/ReLU with hand-written derivatives), a small CNN trained from
scratch, and a ResNet-18 (hand-written here, initialised from ImageNet weights during training and fine-tuned).

Both return logits [N, C]. C = 1 for a binary head (BCE), C >= 3 for multiclass (softmax + cross-entropy).
The per-channel mean/std live in buffers so the checkpoint is self-contained and inference needs no external statistics.
"""
import math

import torch
from torch import nn

from pipeline import CLASSES, SIZE  # single source of truth for the input image side


class ReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp_min(0)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * (x > 0)  # Choose derivative 0 at the kink x = 0.


class Tanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = x.tanh()
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad):
        (y,) = ctx.saved_tensors
        return grad * (1 - y.square())  # tanh'(x) = 1 - tanh(x)^2, only the saved output is needed.


class Normalize(nn.Module):
    """(x - mean) / std per channel; mean/std are buffers, so they are saved with the checkpoint."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("std", torch.ones(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def set_stats(model, images):
    """Set the channel statistics from un-augmented train images (float [N, 3, H, W] in [0, 1])."""
    model.norm.mean.copy_(images.mean(dim=(0, 2, 3), keepdim=True))
    model.norm.std.copy_(images.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6))


class MLPClassifier(nn.Module):
    """Flatten 3xSIZExSIZE -> hidden layer (Tanh, Xavier) -> C logits. A direct extension of a binary MLP."""

    def __init__(self, classes=len(CLASSES), hidden=64, activation="Tanh", dropout=0.2, size=SIZE):
        super().__init__()
        self.norm = Normalize()
        self.hidden = nn.Linear(3 * size * size, hidden)
        self.output = nn.Linear(hidden, classes)  # binary: hidden -> 1; multiclass: hidden -> C.
        self.act = {"ReLU": ReLU.apply, "Tanh": Tanh.apply}[activation]
        self.drop = nn.Dropout(dropout)
        with torch.no_grad():
            for layer in (self.hidden, self.output):
                bound = math.sqrt(6 / (layer.in_features + layer.out_features))  # Xavier uniform
                layer.weight.uniform_(-bound, bound)
                layer.bias.zero_()

    def forward(self, x):
        h = self.act(self.hidden(self.norm(x).flatten(1)))
        out = self.output(self.drop(h))
        return out.squeeze(1) if out.shape[1] == 1 else out


def block(c_in, c_out):
    # conv 3x3 -> BatchNorm -> ReLU -> max-pool 2x2: each block halves the resolution.
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    """Four conv blocks (16-32-64-64 channels times width) + global average pooling + a linear layer with C outputs."""

    def __init__(self, classes=len(CLASSES), dropout=0.3, width=1):
        super().__init__()
        c = [k * width for k in (16, 32, 64, 64)]
        self.norm = Normalize()
        self.features = nn.Sequential(block(3, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3]))
        self.pool = nn.AdaptiveAvgPool2d(1)  # global average pooling: 512 features per image
        self.drop = nn.Dropout(dropout)
        self.output = nn.Linear(c[3], classes)

    def forward(self, x):
        z = self.pool(self.features(self.norm(x))).flatten(1)  # normalise -> backbone -> pooled 512-d feature vector
        out = self.output(self.drop(z))
        return out.squeeze(1) if out.shape[1] == 1 else out


class BasicBlock(nn.Module):
    """ResNet basic block: two 3x3 convolutions with BatchNorm and a skip connection (1x1 projection when the shape changes).

    Attribute names (conv1, bn1, conv2, bn2, downsample) follow torchvision so ImageNet weights can be copied in by name.
    """

    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)  # first 3x3 convolution; stride 2 halves the resolution at the start of a stage
        self.bn1 = nn.BatchNorm2d(c_out)  # BatchNorm after each convolution (the convolutions have no bias)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)  # second 3x3 convolution keeps the resolution
        self.bn2 = nn.BatchNorm2d(c_out)
        self.downsample = None  # identity skip connection unless the shape changes
        if stride != 1 or c_in != c_out:  # shape changes: project the skip path with a 1x1 convolution
            self.downsample = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        y = self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x)))))  # conv - BN - ReLU - conv - BN
        return torch.relu(y + (x if self.downsample is None else self.downsample(x)))  # add the skip path, then ReLU: the residual connection


IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # statistics the torchvision weights were trained with


def from_torchvision(name):
    """torchvision key -> key of ResNet18 here: conv1 -> features.0, bn1 -> features.1, layerN -> features.(N+3)."""
    head, _, rest = name.partition(".")
    if head in ("conv1", "bn1"):
        return f"features.{0 if head == 'conv1' else 1}.{rest}"
    return f"features.{int(head[5:]) + 3}.{rest}"  # layer1..layer4 sit at positions 4..7 of the feature stack


class ResNet18(nn.Module):
    """ResNet-18: 7x7 stem, 4 stages of 2 basic blocks (64-128-256-512), global average pooling, one linear layer with C outputs.

    Same interface as SmallCNN (norm / features / pool / output), so the rejection code can read the 512-d pooled features.
    The input statistics are the ImageNet ones the pretrained weights expect and are NOT re-estimated on TrashNet.
    """

    def __init__(self, classes=len(CLASSES), dropout=0.2):
        super().__init__()
        self.norm = Normalize()
        with torch.no_grad():
            self.norm.mean.copy_(torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))  # input normalisation uses the ImageNet statistics (not re-estimated)
            self.norm.std.copy_(torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        stages, c_in = [], 64  # four stages of two basic blocks
        for i, c in enumerate((64, 128, 256, 512)):
            stages.append(nn.Sequential(BasicBlock(c_in, c, 1 if i == 0 else 2), BasicBlock(c, c, 1)))  # the first stage keeps the resolution, the next three halve it
            c_in = c
        self.features = nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),  # stem: 7x7 stride-2 convolution, BN, ReLU, 3x3 stride-2 max-pooling
                                      nn.MaxPool2d(3, 2, 1), *stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.output = nn.Linear(512, classes)  # new classification head with C outputs (random initialisation)

    def forward(self, x):
        z = self.pool(self.features(self.norm(x))).flatten(1)
        out = self.output(self.drop(z))
        return out.squeeze(1) if out.shape[1] == 1 else out

    def load_imagenet(self):
        """Copy the torchvision ImageNet weights (downloaded on first use; needs `pip install torchvision`) into the backbone. The new head stays random."""
        from torchvision.models import ResNet18_Weights, resnet18
        src = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).state_dict()  # downloads the ImageNet weights on first use
        mapped = {from_torchvision(k): v for k, v in src.items() if not k.startswith("fc.")}  # rename the keys; the 1000-class head (fc.*) is dropped
        missing, unexpected = self.load_state_dict(mapped, strict=False)  # strict=False because the new head and the normalisation buffers are not in the source
        assert not unexpected and all(k.startswith(("output.", "norm.")) for k in missing), (missing, unexpected)  # every ImageNet tensor must land somewhere, and only the head / normalisation may stay unset
        return self


ARCHS = ("resnet", "cnn", "mlp")
FEATURE_ARCHS = ("cnn", "resnet")  # architectures with a global-average-pooled feature vector (used by the Mahalanobis rejection)


def build(arch, classes=len(CLASSES), width=1, size=SIZE, pretrained=False):
    """width only affects the CNN (channel multiplier); size only the MLP input; pretrained only the ResNet (ImageNet initialisation)."""
    if arch == "resnet":
        net = ResNet18(classes=classes)
        return net.load_imagenet() if pretrained else net
    return SmallCNN(classes=classes, width=width) if arch == "cnn" else MLPClassifier(classes=classes, size=size)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
