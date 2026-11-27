"""Tests. Run from src/: python -m pytest -q test_pipeline.py (the split test needs the data directory)."""
import cv2
import numpy as np
import pytest
import torch

import pipeline as pl
from experiments import gradient_check
from metrics import confusion, report
from model import ReLU, Tanh, build
from pipeline import Params, process
import prepare_data
from prepare_data import DATA_ROOT, TRASH_DIR
from train import augment

RNG = np.random.default_rng(0)
IMG = RNG.integers(0, 256, (90, 120, 3), dtype=np.uint8)
SMOOTH = cv2.GaussianBlur(IMG, (0, 0), 6)


def test_identity_params_keep_image():
    assert np.array_equal(process(IMG, Params()), IMG)


@pytest.mark.parametrize("p", [
    Params(brightness=40, contrast=1.2), Params(brightness=-60), Params(brightness=-30, contrast=.8), Params(gamma=.6), Params(equalize=True), Params(gray=True),
    Params(flip=True), Params(smooth="mean", kernel=5), Params(smooth="median", kernel=5),
    Params(smooth="gaussian", kernel=5, sigma=1.2), Params(rotate=25, scale=.8, shift_x=.1)])
def test_numpy_backend_matches_opencv(p):
    # The from-scratch NumPy implementation and OpenCV may differ by at most a few gray levels due to rounding/interpolation.
    # Random noise is the worst case for interpolation (OpenCV uses 5-bit fixed-point weights), so rotation uses a smooth image.
    img = SMOOTH if p.rotate else IMG
    diff = np.abs(process(img, p, "lab01").astype(int) - process(img, p, "opencv"))
    assert diff.max() <= 3


def test_negative_brightness_clips_instead_of_mirroring():
    dark = np.full((8, 8, 3), 50, np.uint8)
    for backend in ("opencv", "lab01"):
        assert process(dark, Params(brightness=-90), backend).max() == 0  # 50 - 90 clips to 0, not |-40| = 40


def test_noise_differs_between_images_but_is_reproducible():
    a, b = np.full((16, 16, 3), 100, np.uint8), np.full((16, 16, 3), 101, np.uint8)
    na, nb = pl.add_noise(a, 20), pl.add_noise(b, 20)
    assert np.array_equal(na, pl.add_noise(a, 20)) and not np.array_equal(na.astype(int) - 100, nb.astype(int) - 101)


def test_rotation_90_degrees_equals_rot90():
    square = RNG.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    out = pl.apply_geometry(square, Params(rotate=90))
    assert np.abs(out.astype(int) - np.rot90(square)).max() <= 2  # positive = counterclockwise


def test_geometry_fills_with_white():
    out = pl.apply_geometry(np.zeros((50, 50, 3), np.uint8), Params(shift_x=.5))
    assert out[:, :20].min() == 255 and out[:, 30:].max() == 0  # the vacated area becomes white, like the dataset background


def test_gray_keeps_three_equal_channels():
    out = process(IMG, Params(gray=True))
    assert out.shape == IMG.shape and np.array_equal(out[..., 0], out[..., 2])


def test_to_model_array_pads_wide_frames_instead_of_cropping():
    wide = np.full((384, 512, 3), 200, np.uint8)  # light background, dark object touching the left and right edges
    wide[150:230, :] = 40
    out = pl.to_model_array(wide)
    assert out.shape == (pl.SIZE, pl.SIZE, 3)
    assert out[0].min() == 200 and out[-1].min() == 200  # the top and bottom padding bands take the border (background) color
    assert out[pl.SIZE // 2, 0].max() == 40 and out[pl.SIZE // 2, -1].max() == 40  # left/right edges are intact, not cropped


def test_pad_square_keeps_square_images_untouched():
    sq = RNG.integers(0, 256, (50, 50, 3), dtype=np.uint8)
    assert pl.pad_square(sq) is sq


def test_metrics_known_confusion():
    cm = confusion([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0], 3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    r = report([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0], 3)
    assert r["accuracy"] == pytest.approx(4 / 6)
    assert r["precision"][1] == pytest.approx(2 / 3) and r["recall"][0] == pytest.approx(.5)


def test_gradients_match_closed_forms():
    g = gradient_check()
    assert max(g.values()) < 1e-12  # dL/dz = sigma(z) - y (BCE) and softmax(z) - onehot(y) (CE)


@pytest.mark.parametrize("fn", [ReLU.apply, Tanh.apply])
def test_custom_activation_gradcheck(fn):
    x = torch.randn(5, 4, dtype=torch.double, requires_grad=True) + .1  # avoid sitting exactly at the kink at 0
    assert torch.autograd.gradcheck(fn, (x.detach().requires_grad_(),))


@pytest.mark.parametrize("arch", ["cnn", "mlp", "resnet"])
def test_model_output_shapes(arch):
    x = torch.rand(4, 3, pl.SIZE, pl.SIZE)
    assert build(arch, 3).eval()(x).shape == (4, 3)
    assert build(arch, 1).eval()(x).shape == (4,)  # binary head: 1 logit per image


def test_resnet_checkpoint_keeps_its_own_input_size(tmp_path):
    """A ResNet checkpoint written with size=160 is read back at 160 px and gives pooled 512-d features; old checkpoints default to SIZE."""
    torch.manual_seed(0)
    ckpt = tmp_path / "resnet_s1.pt"
    torch.save({"arch": "resnet", "classes": pl.CLASSES, "size": 160, "state": build("resnet", len(pl.CLASSES)).state_dict()}, ckpt)
    clf = pl.Classifier(ckpt)
    img = RNG.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    probs, scores, _ = clf.predict_full(img)
    assert clf.size == 160 and probs.shape == (6,) and abs(float(probs.sum()) - 1) < 1e-5 and "msp" in scores
    assert clf.features_batch(np.zeros((2, 160, 160, 3), np.uint8)).shape == (2, 512)
    assert pl.to_model_array(img, 160).shape == (160, 160, 3)


def test_decode_image_composites_transparent_png_on_white():
    """Alpha is blended with white (not dropped); opaque colour and grayscale files decode normally; garbage returns None."""
    rgba = np.zeros((4, 4, 4), np.uint8)  # all pixels black and fully transparent
    rgba[1:3, 1:3] = (0, 0, 200, 255)  # opaque red square in BGRA
    rgba[0, 0] = (0, 0, 0, 128)  # half-transparent black
    png = cv2.imencode(".png", rgba)[1].tobytes()
    out = pl.decode_image(png)
    assert out.shape == (4, 4, 3) and tuple(out[1, 1]) == (0, 0, 200) and tuple(out[3, 3]) == (255, 255, 255)
    assert 125 <= out[0, 0, 0] <= 130  # 50% black over white
    gray = pl.decode_image(cv2.imencode(".png", np.full((3, 3), 90, np.uint8))[1].tobytes())
    assert gray.shape == (3, 3, 3) and gray[0, 0, 0] == 90
    assert pl.decode_image(b"not an image") is None


def test_foreground_mask_and_background_composite():
    """The object on a plain backdrop is found, and composite() changes only the background of the chosen images."""
    import background as bg
    img = np.full((80, 80, 3), 240, np.uint8)
    img[25:55, 25:55] = (200, 30, 30)  # a red square on a light backdrop
    m = bg.foreground_mask(img)
    assert m[40, 40] > .95 and m[5, 5] < .05 and m[75, 75] < .05  # inside = object, corners = background
    x = torch.from_numpy(img).permute(2, 0, 1).float()[None].repeat(6, 1, 1, 1) / 255
    mask = torch.from_numpy(m)[None, None].repeat(6, 1, 1, 1)
    gen = torch.Generator().manual_seed(0)
    new = bg.composite(x, mask, gen, prob=1.0)
    assert (new[:, :, 40, 40] - x[:, :, 40, 40]).abs().max() < .05  # object pixels are kept
    assert (new[:, :, 5, 5] - x[:, :, 5, 5]).abs().amax() > .02  # the background changed
    assert torch.equal(bg.composite(x, mask, gen, prob=0.0), x)  # prob 0: nothing changes
    for fam in bg.TRAIN_FAMILIES + bg.HELDOUT_FAMILIES:  # every family gives valid images in [0, 1]
        b = bg.make_backgrounds(fam, 3, 32, torch.Generator().manual_seed(1), "cpu")
        assert b.shape == (3, 3, 32, 32) and b.min() >= 0 and b.max() <= 1


def test_int8_checkpoint_roundtrip_and_loading(tmp_path):
    """int8 storage keeps each weight within half a quantisation step, shrinks the file, and Classifier loads it transparently."""
    from quantize import dequantize_state, quantize_checkpoint, quantize_state
    torch.manual_seed(0)
    net = build("resnet", len(pl.CLASSES))
    state = {k: v.float() if v.is_floating_point() else v for k, v in net.state_dict().items()}
    q = quantize_state(state)
    assert q["features.4.0.conv1.weight"].dtype == torch.int8 and "features.4.0.conv1.weight.scale" in q
    assert q["features.1.weight"].dtype == torch.float32  # BatchNorm stays in float
    back = dequantize_state(q)
    w, wb = state["features.7.0.conv1.weight"], back["features.7.0.conv1.weight"]
    step = w.flatten(1).abs().amax(1) / 127
    assert ((w - wb).abs().flatten(1).amax(1) <= step / 2 + 1e-7).all()
    full, small = tmp_path / "resnet_s1.pt", tmp_path / "resnet_s2.pt"
    torch.save({"arch": "resnet", "classes": pl.CLASSES, "size": 160, "state": state}, full)
    quantize_checkpoint(full, small)
    assert small.stat().st_size < full.stat().st_size / 3
    img = RNG.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    p_full, p_small = pl.Classifier(full).predict(img)[0], pl.Classifier(small).predict(img)[0]
    assert np.abs(p_full - p_small).max() < 0.05  # same prediction up to the quantisation noise


def test_torchvision_key_mapping_covers_every_backbone_tensor():
    from model import from_torchvision
    assert from_torchvision("conv1.weight") == "features.0.weight" and from_torchvision("bn1.running_var") == "features.1.running_var"
    assert from_torchvision("layer1.0.conv1.weight") == "features.4.0.conv1.weight"
    assert from_torchvision("layer4.0.downsample.0.weight") == "features.7.0.downsample.0.weight"


def test_augment_shape_range_and_seed():
    x = torch.rand(8, 3, pl.SIZE, pl.SIZE)
    a = augment(x, torch.Generator().manual_seed(1))
    b = augment(x, torch.Generator().manual_seed(1))
    assert a.shape == x.shape and a.min() >= 0 and a.max() <= 1 and torch.equal(a, b)
    assert not torch.equal(a, x)


def test_roi_crop_and_box():
    img = RNG.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    assert pl.crop_roi(img, 1.0) is img  # 100%: unchanged
    crop = pl.crop_roi(img, .5)
    assert crop.shape == (60, 60, 3)  # side = 0.5 x short side (120)
    assert np.array_equal(crop, img[30:90, 50:110])  # centered in the frame
    drawn = pl.draw_roi(img, .5)
    assert drawn is not img and not np.array_equal(drawn, img) and pl.draw_roi(img, 1.0) is img


def test_annotate_does_not_modify_input():
    before = IMG.copy()
    out = pl.annotate(IMG, "rock", .987, 1.2)
    assert np.array_equal(IMG, before) and out.shape == IMG.shape and not np.array_equal(out, IMG)


def test_video_pipeline_end_to_end(tmp_path):
    ckpt = tmp_path / "net.pt"
    torch.manual_seed(0)
    net = build("cnn", len(pl.CLASSES))
    torch.save({"arch": "cnn", "classes": pl.CLASSES, "state": net.state_dict()}, ckpt)
    src = tmp_path / "in.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for i in range(12):
        w.write(np.full((120, 160, 3), 20 * i, np.uint8))
    w.release()
    dst = tmp_path / "out.mp4"
    rows, fps = pl.process_video(src, dst, Params(smooth="mean"), pl.Classifier(ckpt), stride=3, roi=.6)
    cap = cv2.VideoCapture(str(dst))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 12 and len(rows) == 4 and fps == pytest.approx(10)
    assert sum(rows[0][1:1 + len(pl.CLASSES)]) == pytest.approx(1, abs=1e-5)  # softmax probabilities sum to 1


@pytest.mark.skipif(not (DATA_ROOT / TRASH_DIR).exists(), reason="TrashNet data not available")
def test_split_is_grouped_clean_and_balanced():
    rows, _, hashes = prepare_data.build(manifest=False)
    kept = [r for r in rows if r[3] != "dropped"]
    group_split = {}
    for _, label, group, split in kept:
        group_split.setdefault((label, group), set()).add(split)
    assert all(len(s) == 1 for s in group_split.values())  # no near-duplicate group appears in two splits
    assert len(rows) == 2527 and sum(r[3] == "dropped" for r in rows) == 6  # 3 byte-identical pairs with different labels are dropped
    hash_split = {}
    for r, h in zip(rows, hashes):
        if r[3] != "dropped":
            hash_split.setdefault(h, set()).add(r[3])
    assert all(len(s) == 1 for s in hash_split.values())  # no byte-identical image appears in two splits
    for label in pl.CLASSES:  # every class appears in all three splits, train share close to 70%
        n = {s: sum(r[1] == label and r[3] == s for r in kept) for s in ("train", "validation", "test")}
        assert min(n.values()) > 0 and abs(n["train"] / sum(n.values()) - .70) < .03, (label, n)


def test_auto_box_finds_object_on_plain_background():
    img = np.full((240, 320, 3), 200, np.uint8)
    img[80:170, 120:230] = (30, 60, 200)  # dark object on a uniform light background
    x, y, w, h = pl.auto_box(img)
    assert x <= 120 and y <= 80 and x + w >= 230 and y + h >= 170  # the box fully encloses the object
    assert w < 320 * .7 and h < 240 * .7  # and is not the whole frame
    assert pl.auto_box(np.full((240, 320, 3), 200, np.uint8)) is None  # nothing differs from the background


def test_roi_rect_modes_and_fallback():
    blank = np.full((240, 320, 3), 200, np.uint8)
    x, y, w, h, found = pl.roi_rect(blank, pl.AUTO)  # no object found: fall back to the fixed 70% ROI
    assert (w, h, found) == (168, 168, False) and (x, y) == (76, 36)
    assert pl.roi_rect(blank, 1.0) == (0, 0, 320, 240, False)
    assert pl.crop_roi(blank, pl.AUTO).shape == (168, 168, 3)


def test_blend_rect_smooths_between_frames():
    assert pl.blend_rect(None, (10, 10, 50, 50, True)) == (10, 10, 50, 50, True)
    blended = pl.blend_rect((0, 0, 100, 100, True), (100, 100, 200, 200, True), alpha=.5)
    assert blended == (50, 50, 150, 150, True)


def test_ood_scores_known_values():
    s = pl.ood_scores(np.array([[0., 0., 0.], [10., 0., 0.]]))
    assert s["msp"][0] == pytest.approx(1 / 3) and s["msp"][1] > .99
    assert s["maxlogit"].tolist() == [0., 10.]
    assert s["energy"][0] == pytest.approx(np.log(3))  # logsumexp of three zeros


def test_mahalanobis_scores_points_near_a_class_higher():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(2), 200)
    feats = np.concatenate([rng.normal(0, 1, (200, 4)), rng.normal(8, 1, (200, 4))])
    mu, prec = pl.fit_mahalanobis(feats, labels, classes=2)
    near = pl.mahalanobis_score(np.array([[0.1, 0, 0, 0], [8., 8, 8, 8]]), mu, prec)
    far = pl.mahalanobis_score(np.array([[4., 4, 4, 4]]), mu, prec)  # midway between the two classes, far from both
    assert near.min() > far.max()


def test_decide_threshold_and_off():
    cal = {"quantiles": {"msp": {"5": .5}}}
    assert pl.decide({"msp": .4}, cal, "msp", 5)[0] is True
    assert pl.decide({"msp": .6}, cal, "msp", 5)[0] is False
    assert pl.decide({"msp": .0}, cal, "msp", 0)[0] is False  # pct = 0: no rejection


def test_classifier_scores_include_mahalanobis_when_stats_exist(tmp_path):
    torch.manual_seed(0)
    net = build("cnn", len(pl.CLASSES))
    ckpt = tmp_path / "cnn_s1.pt"
    torch.save({"arch": "cnn", "classes": pl.CLASSES, "state": net.state_dict()}, ckpt)
    arrays = RNG.integers(0, 256, (6, pl.SIZE, pl.SIZE, 3), dtype=np.uint8)
    assert "mahalanobis" not in pl.Classifier(ckpt).scores_batch(arrays)  # no statistics yet
    feats = pl.Classifier(ckpt).features_batch(arrays)
    mu, prec = pl.fit_mahalanobis(feats, np.arange(6), classes=6)
    np.savez(ckpt.with_suffix(".ood.npz"), mu=mu.astype(np.float32), prec=prec.astype(np.float32))
    clf = pl.Classifier(ckpt)
    scores = clf.scores_batch(arrays)
    assert set(scores) == {"msp", "maxlogit", "energy", "mahalanobis"} and scores["mahalanobis"].shape == (6,)
    probs, single, ms = clf.predict_full(arrays[0])
    assert probs.shape == (6,) and single["msp"] == pytest.approx(float(probs.max()), abs=1e-5)
