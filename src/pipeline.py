"""Core pipeline: classical image processing -> preprocessing -> multiclass classifier.

Convention: an image is a uint8 RGB ndarray (H, W, 3). The module does not depend on Streamlit, so it can be tested on its own.
"""
import shutil
import subprocess
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import algorithms as lab01  # classical algorithms implemented from scratch with NumPy.

CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")  # Labels 0-5 in alphabetical order.
SIZE = 96  # Default side length of the model input; every checkpoint stores its own `size` (the ResNet-18 uses 160).
BACKENDS = ("opencv", "lab01")


@dataclass(frozen=True)
class Params:
    """Module 1 parameters. The default values leave the image unchanged."""
    brightness: float = 0.0   # beta in g = alpha*f + beta
    contrast: float = 1.0     # alpha
    gamma: float = 1.0
    equalize: bool = False    # histogram equalization of the luma channel Y
    gray: bool = False        # convert to grayscale (keep 3 channels)
    rotate: float = 0.0       # degrees, positive = counter-clockwise
    scale: float = 1.0
    shift_x: float = 0.0      # fraction of the width
    shift_y: float = 0.0
    flip: bool = False        # horizontal flip
    smooth: str = "none"      # none | mean | gaussian | median
    kernel: int = 5           # odd kernel side
    sigma: float = 1.2        # used only for gaussian


def _check_backend(backend):
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")


# ---------------------------------------------------------------- Module 1: colour
def apply_color(img, p, backend="opencv"):
    """Linear -> gamma -> histogram equalization -> grayscale."""
    _check_backend(backend)
    out = img
    if p.brightness != 0 or p.contrast != 1:
        if backend == "lab01":
            out = lab01.linear_transform(out, p.contrast, p.brightness)
        else:
            # Lookup table g = clip(round(alpha*f + beta)). convertScaleAbs is not used because it takes |alpha*f + beta|,
            # which would "mirror" dark pixels about 0 when beta < 0.
            lut = np.clip(np.rint(p.contrast * np.arange(256) + p.brightness), 0, 255).astype(np.uint8)
            out = cv2.LUT(out, lut)
    if p.gamma != 1:
        if backend == "lab01":
            out = lab01.gamma_transform(out, p.gamma)
        else:
            lut = np.clip(255 * (np.arange(256) / 255) ** p.gamma + .5, 0, 255).astype(np.uint8)
            out = cv2.LUT(out, lut)  # 256-entry lookup table
    if p.equalize:
        ycc = cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb)
        ycc[..., 0] = (lab01.equalize_histogram(np.ascontiguousarray(ycc[..., 0])) if backend == "lab01"
                       else cv2.equalizeHist(ycc[..., 0]))
        out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    if p.gray:
        g = (lab01.bgr_to_gray(np.ascontiguousarray(out[..., ::-1])) if backend == "lab01"
             else cv2.cvtColor(out, cv2.COLOR_RGB2GRAY))
        out = np.repeat(g[..., None], 3, axis=2)
    return out


# ---------------------------------------------------------------- Module 1: geometry
def affine_matrix(shape, angle, scale, shift_x, shift_y):
    """2x3 matrix: rotation + scaling about the image centre, then translation (same convention as cv2.getRotationMatrix2D)."""
    h, w = shape[:2]
    cx, cy = (w - 1) / 2, (h - 1) / 2
    a = scale * np.cos(np.deg2rad(angle))
    b = scale * np.sin(np.deg2rad(angle))
    return np.array([[a, b, (1 - a) * cx - b * cy + shift_x * w],
                     [-b, a, b * cx + (1 - a) * cy + shift_y * h]])


def apply_geometry(img, p, backend="opencv"):
    _check_backend(backend)
    out = img[:, ::-1] if p.flip else img
    if p.rotate or p.scale != 1 or p.shift_x or p.shift_y:
        m = affine_matrix(out.shape, p.rotate, p.scale, p.shift_x, p.shift_y)
        h, w = out.shape[:2]
        # The dataset background is white. Invert the image (255-f) so the 0 border of warp_affine becomes white after inverting back.
        inv = np.ascontiguousarray(255 - out)
        warped = (lab01.warp_affine(inv, m, (w, h)) if backend == "lab01"
                  else cv2.warpAffine(inv, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0))
        out = 255 - warped
    return np.ascontiguousarray(out)


# ---------------------------------------------------------------- Module 1: smoothing
def smooth(img, kind, k=5, sigma=1.2, backend="opencv"):
    _check_backend(backend)
    if kind == "none":
        return img
    if kind not in ("mean", "gaussian", "median"):
        raise ValueError(kind)
    if backend == "opencv":
        if kind == "mean":
            return cv2.blur(img, (k, k))
        if kind == "gaussian":
            return cv2.GaussianBlur(img, (k, k), sigma)
        return cv2.medianBlur(img, k)
    fn = {"mean": lambda c: lab01.mean_filter(c, k), "gaussian": lambda c: lab01.gaussian_filter(c, k, sigma),
          "median": lambda c: lab01.median_filter(c, k)}[kind]
    # The from-scratch filters accept only grayscale images, so filter each channel separately and stack them back.
    return np.stack([lab01.to_uint8(fn(np.ascontiguousarray(img[..., c]))) for c in range(3)], axis=2)


def process(img, p, backend="opencv"):
    """Module 1 chain: colour -> geometry -> smoothing."""
    out = apply_color(img, p, backend)
    out = apply_geometry(out, p, backend)
    return smooth(out, p.smooth, p.kernel, p.sigma, backend)


def add_noise(img, sigma, seed=None):
    """Additive Gaussian noise. The default seed is the CRC32 of the image bytes: each image gets its own reproducible noise sample."""
    if seed is None:
        seed = zlib.crc32(np.ascontiguousarray(img).tobytes())
    noise = np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def edge_map(img, kind="sobel"):
    """3-channel edge image (Sobel or Laplacian) to check whether a filter destroys the content."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if kind == "sobel":
        m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    else:
        m = np.abs(cv2.Laplacian(g, cv2.CV_32F))
    return np.repeat(np.clip(m, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


# ---------------------------------------------------------------- Preprocessing for the model
def pad_square(img):
    """Pad the image to a square with the median border colour (no cropping).

    Centre-cropping a 512x384 image to a square cuts off bottles and long boxes that reach the edge, so padding is used. 4:3 webcam frames are handled the same way.
    """
    h, w = img.shape[:2]
    if h == w:
        return img
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])  # the border pixels, shape (n, 3)
    side = max(h, w)
    out = np.empty((side, side, 3), img.dtype)
    out[:] = np.median(border, axis=0).astype(img.dtype)
    y0, x0 = (side - h) // 2, (side - w) // 2
    out[y0:y0 + h, x0:x0 + w] = img
    return out


def to_model_array(img, size=SIZE):
    """Any RGB -> uint8 (size, size, 3): pad to a square, then resize with area averaging (INTER_AREA). Shared by training and inference."""
    return cv2.resize(pad_square(img), (size, size), interpolation=cv2.INTER_AREA)


AUTO = "auto"       # roi value: automatically separate the object from the background; a float in (0, 1] is a fixed ROI at the frame centre
FALLBACK_ROI = 0.7  # fixed ROI used when auto mode finds no object


def roi_box(shape, fraction):
    """Square at the frame centre with side = fraction x the shorter side. Returns (x, y, side)."""
    h, w = shape[:2]
    side = max(8, int(round(min(h, w) * fraction)))
    return (w - side) // 2, (h - side) // 2, side


def auto_box(img, min_frac=0.02, max_frac=0.9, margin=0.12):
    """Find a box around the object on a plain background with classical image processing. Returns (x, y, w, h) or None.

    Background colour = median of the frame border pixels. Pixels that differ from the background (largest channel distance) by more than the Otsu threshold are the object; clean up with
    morphological closing/opening, take the largest contour, then expand the box by `margin`. Only reliable when the background is fairly uniform: a cluttered background or
    an object filling most of the frame returns None.
    """
    h, w = img.shape[:2]
    scale = min(1.0, 160 / max(h, w))  # work on a small image for speed
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
    small = cv2.GaussianBlur(small, (5, 5), 0)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    background = np.median(border, axis=0)
    dist = np.clip(np.abs(small.astype(np.float32) - background).max(axis=2), 0, 255).astype(np.uint8)
    if dist.max() < 25:  # nothing differs from the background
        return None
    thr, _ = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (dist > max(thr, 15)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best = max(contours, key=cv2.contourArea)
    sh, sw = small.shape[:2]
    if not min_frac <= cv2.contourArea(best) / (sh * sw) <= max_frac:
        return None
    x, y, bw, bh = cv2.boundingRect(best)
    mx, my = int(bw * margin) + 1, int(bh * margin) + 1
    x0, y0, x1, y1 = max(0, x - mx), max(0, y - my), min(sw, x + bw + mx), min(sh, y + bh + my)
    return int(x0 / scale), int(y0 / scale), int((x1 - x0) / scale), int((y1 - y0) / scale)


def roi_rect(img, roi):
    """Rectangle (x, y, w, h) and a `found` flag (True if an object was found automatically). roi: AUTO or a fixed fraction (<= 0 is invalid)."""
    h, w = img.shape[:2]
    if roi == AUTO:
        box = auto_box(img)
        if box is not None:
            return (*box, True)
        roi = FALLBACK_ROI
    if roi >= 1:
        return 0, 0, w, h, False
    x, y, side = roi_box(img.shape, roi)
    return x, y, side, side, False


def blend_rect(prev, new, alpha=0.6):
    """Smooth the box across frames (exponential average) so the ROI rectangle does not jitter during video/webcam playback."""
    if prev is None:
        return new
    return tuple(int(round(alpha * a + (1 - alpha) * b)) for a, b in zip(new[:4], prev[:4])) + (new[4],)


def crop_rect(img, rect):
    x, y, w, h = rect[:4]
    return img[y:y + h, x:x + w]


def draw_rect(img, rect):
    """Draw the rectangle on a copy: green if the object was found automatically, yellow for a fixed ROI."""
    x, y, w, h, found = rect
    out = np.ascontiguousarray(img.copy())
    cv2.rectangle(out, (x, y), (x + w, y + h), (60, 220, 90) if found else (255, 200, 0), max(2, max(out.shape[:2]) // 200))
    return out


def crop_roi(img, roi=1.0):
    """Crop the region of interest (ROI) before classification. roi >= 1: keep the whole image."""
    if roi != AUTO and roi >= 1:
        return img
    return crop_rect(img, roi_rect(img, roi))


def draw_roi(img, roi=1.0):
    """Draw the ROI rectangle on a copy of the image so the user can see which region is classified."""
    if roi != AUTO and roi >= 1:
        return img
    return draw_rect(img, roi_rect(img, roi))


def decode_image(data):
    """Bytes of a jpg/png file -> BGR uint8 image, or None if unreadable.

    Images with an alpha channel (transparent PNG cut-outs, common on the web) are composited on WHITE, the colour of the TrashNet background.
    Plain decoding would drop the alpha channel and show the colour stored under the transparent pixels, often black, which the model reads as cardboard.
    """
    raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)  # keep the alpha channel if there is one
    if raw is None:
        return None
    if raw.ndim == 2:  # grayscale file
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    if raw.shape[2] == 4:  # BGRA: blend with white using the alpha channel
        alpha = raw[..., 3:4].astype(np.float32) / 255
        return (raw[..., :3] * alpha + 255 * (1 - alpha)).round().astype(np.uint8)
    return raw


def to_tensor(arrays):
    """uint8 (N, SIZE, SIZE, 3) -> float32 (N, 3, SIZE, SIZE) in [0, 1]."""
    import torch
    return torch.from_numpy(np.ascontiguousarray(arrays)).permute(0, 3, 1, 2).float() / 255


class Classifier:
    """Wraps a ResNet, CNN or MLP checkpoint (.pt): RGB image -> softmax probabilities over C classes. fp16 weights are upcast to fp32 on load.

    `size` is the input side stored in the checkpoint (96 for checkpoints written before the ResNet existed).
    """

    def __init__(self, path):
        import torch
        from model import FEATURE_ARCHS, build
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.classes = tuple(ckpt["classes"])
        self.arch = ckpt["arch"]
        self.size = ckpt.get("size", SIZE)
        self.net = build(self.arch, len(self.classes), ckpt.get("width", 1), self.size)  # never downloads weights: the state is loaded below
        state = ckpt["state"]
        if ckpt.get("quant") == "int8":  # shipped checkpoint with int8 weights (quantize.py)
            from quantize import dequantize_state
            state = dequantize_state(state)
        self.net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
        self.net.eval()  # turn off dropout, use the BatchNorm running statistics
        stats = Path(path).with_suffix(".ood.npz")  # class statistics (means, precision matrix) for the Mahalanobis score
        self.ood = dict(np.load(stats)) if stats.exists() and self.arch in FEATURE_ARCHS else None

    def features_batch(self, arrays):
        """ResNet / CNN: features after global average pooling (N, last channels)."""
        import torch
        with torch.no_grad():
            return self.net.pool(self.net.features(self.net.norm(to_tensor(arrays)))).flatten(1).numpy()

    def _forward(self, arrays):
        """One forward pass -> (logits, features). features is None for the MLP."""
        import torch
        with torch.no_grad():
            if self.arch in ("cnn", "resnet"):
                feats = self.net.pool(self.net.features(self.net.norm(to_tensor(arrays)))).flatten(1)
                return self.net.output(feats).numpy(), feats.numpy()
            return self.net(to_tensor(arrays)).numpy(), None

    def _scores(self, logits, feats):
        out = ood_scores(logits)
        if self.ood is not None and feats is not None:
            out["mahalanobis"] = mahalanobis_score(feats, self.ood["mu"], self.ood["prec"])
        return out

    def scores_batch(self, arrays):
        """Scores of how much each image looks like a valid image, for a batch: msp, maxlogit, energy, and mahalanobis if statistics are available (ResNet, CNN)."""
        return self._scores(*self._forward(arrays))

    def logits_batch(self, arrays):
        """uint8 (N, SIZE, SIZE, 3) -> logits (N, C)."""
        import torch
        with torch.no_grad():
            return self.net(to_tensor(arrays)).numpy()

    def predict_batch(self, arrays):
        """uint8 (N, SIZE, SIZE, 3) -> probabilities (N, C)."""
        logits = self.logits_batch(arrays).astype(np.float64)
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

    def predict(self, img):
        """One RGB image -> (probabilities, preprocessing + inference time in ms)."""
        probs, _, ms = self.predict_full(img)
        return probs, ms

    def predict_full(self, img):
        """One RGB image -> (probabilities, rejection scores {name: value}, ms)."""
        t0 = time.perf_counter()
        logits, feats = self._forward(to_model_array(img, self.size)[None])  # a single forward pass gives both probabilities and scores
        scores = {k: float(v[0]) for k, v in self._scores(logits, feats).items()}
        logits = logits[0].astype(np.float64)
        e = np.exp(logits - logits.max())
        return (e / e.sum()).astype(np.float32), scores, (time.perf_counter() - t0) * 1000


def ood_scores(logits):
    """Valid-image scores from logits (N, C); a higher score means more similar to the training images.

    msp = maximum softmax probability, maxlogit = maximum logit, energy = logsumexp(logit) (this is -E in Liu et al., 2020).
    """
    logits = np.asarray(logits, dtype=np.float64)
    m = logits.max(axis=1)
    lse = m + np.log(np.exp(logits - m[:, None]).sum(axis=1))
    return {"msp": np.exp(m - lse), "maxlogit": m, "energy": lse}


def mahalanobis_score(feats, mu, prec):
    """Mahalanobis score (Lee et al., 2018): minus the smallest distance to a class mean, with a shared covariance matrix."""
    d = np.stack([np.einsum("ij,jk,ik->i", feats - m, prec, feats - m) for m in mu], axis=1)
    return -d.min(axis=1)


def fit_mahalanobis(feats, labels, classes=len(CLASSES), ridge=1e-4):
    """Per-class means and the precision matrix (inverse of the shared covariance) from the train image features."""
    feats = np.asarray(feats, dtype=np.float64)
    if any(not (labels == c).any() for c in range(classes)):
        raise ValueError("every class needs at least one training feature vector")
    mu = np.stack([feats[labels == c].mean(axis=0) for c in range(classes)])
    cov = sum(np.cov((feats[labels == c] - mu[c]).T, bias=True) * (labels == c).sum() for c in range(classes)) / len(labels)
    return mu, np.linalg.pinv(cov + ridge * np.eye(cov.shape[0]))


REJECT_LABEL = "uncertain"


def decide(scores, calibration, score, pct):
    """Reject unfamiliar images: a score below the `pct`th percentile of the valid (validation) images is treated as uncertain / not trash.

    scores: dict of scores for one image (Classifier.predict_full). calibration: {"quantiles": {score: {"5": threshold, ...}}} of
    the checkpoint in use (results/reject_calibration.json). Returns (rejected?, score, threshold). pct = 0 means no rejection.
    """
    value = float(scores[score])
    threshold = float(calibration["quantiles"][score][str(int(pct))]) if pct else float("-inf")
    return value < threshold, value, threshold


def top1(probs, classes=CLASSES):
    i = int(np.argmax(probs))
    return classes[i], float(probs[i])


def annotate(img, label, conf, ms):
    """Draw the top-1 label, confidence and time on the frame (a copy)."""
    out = np.ascontiguousarray(img.copy())
    scale = max(out.shape[:2]) / 400
    text = f"uncertain | {ms:.1f} ms" if label == REJECT_LABEL else f"{label} {conf * 100:.1f}% | {ms:.1f} ms"
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .6 * scale, max(1, int(2 * scale)))
    cv2.rectangle(out, (0, 0), (tw + 16, th + base + 14), (20, 30, 60), -1)  # dark background for readability
    cv2.putText(out, text, (8, th + 6), cv2.FONT_HERSHEY_SIMPLEX, .6 * scale, (255, 255, 255),
                max(1, int(2 * scale)), cv2.LINE_AA)
    return out


# ---------------------------------------------------------------- Video
def to_h264(src, dst):
    """Convert OpenCV's mp4v file to H.264/yuv420p so browsers can play it."""
    if shutil.which("ffmpeg") is None:
        shutil.copy(src, dst)  # No ffmpeg: keep the mp4v version unchanged.
        return False
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-pix_fmt",
                    "yuv420p", "-movflags", "+faststart", str(dst)], check=True)
    return True


def process_video(src, dst, params, clf, backend="opencv", stride=1, max_frames=None, progress=None, use_original=False, roi=1.0, reject=None):
    """Read each frame, run Module 1 + classification, and write an annotated video. Returns the per-frame prediction table.

    stride > 1 classifies only every stride-th frame and keeps the latest label for the remaining frames.
    use_original=True: display the Module 1 frame but classify the original frame (same meaning as in image mode).
    reject=(calibration, score, pct): write "uncertain" on the frame when the image is judged not to be trash (see decide).
    roi < 1: classify only the centred square (side = roi x shorter side); roi = AUTO: automatically separate the object from the background. The ROI rectangle is drawn on the video.
    """
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError(f"cannot open video {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    tmp = Path(dst).with_suffix(".tmp.mp4")
    writer, rows, last, rect = None, [], None, None
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok or (max_frames and idx >= max_frames):
            break
        raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frame = process(raw, params, backend)
        target = raw if use_original else frame
        if roi != AUTO and roi >= 1:
            rect = None  # no ROI
        else:
            rect = blend_rect(rect, roi_rect(target, roi)) if roi == AUTO else roi_rect(target, roi)
        if idx % stride == 0 or last is None:
            probs, scores, ms = clf.predict_full(target if rect is None else crop_rect(target, rect))
            rejected = bool(reject) and decide(scores, *reject)[0]
            last = (probs, ms, rejected)
            rows.append((idx, *probs, ms))
        label, conf = top1(last[0], clf.classes)
        shown = annotate(frame if rect is None else draw_rect(frame, rect), REJECT_LABEL if last[2] else label, conf, last[1])
        if writer is None:
            h, w = shown.shape[:2]
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(cv2.cvtColor(shown, cv2.COLOR_RGB2BGR))
        idx += 1
        if progress and total:
            progress(min(idx / total, 1.0))
    cap.release()
    if writer is not None:
        writer.release()
    if idx == 0:
        raise ValueError("video has no readable frames")
    to_h264(tmp, dst)
    tmp.unlink(missing_ok=True)
    return rows, fps
