"""Streamlit interface: Module 1 (classical image processing) + Module 2 (multi-class classification).

Run: streamlit run src/app.py
"""
import csv
import json
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import pipeline as pl
from pipeline import Params
from prepare_data import DATA_ROOT, RESULTS

# ResNet-18 (the main model) first, then the from-scratch CNN and the MLP; the first entry is the default checkpoint.
MODELS = sorted((RESULTS / "models").glob("*.pt"), key=lambda p: (dict(resnet=0, cnn=1, mlp=2).get(p.stem.split("_s")[0], 9), p.stem))
DEFAULTS = dict(brightness=0, contrast=1.0, gamma=1.0, equalize=False, gray=False, rotate=0, scale=1.0,
                shift_x=0.0, shift_y=0.0, flip=False, smooth="none", kernel=5, sigma=1.2)
BACKEND_LABELS = {"OpenCV (fast)": "opencv", "NumPy (from scratch)": "lab01"}

st.set_page_config(page_title="Trash classification + image processing", layout="wide")


@st.cache_resource
def load_classifier(path):
    return pl.Classifier(path)


@st.cache_data
def load_calibration():
    """Reject thresholds per checkpoint (results/reject_calibration.json, written by ood_check.py). Without the file the feature is off."""
    path = RESULTS / "reject_calibration.json"
    return json.loads(path.read_text()) if path.exists() else {}


def reset_controls():
    # Called through on_click, so the widget values are reset before the next redraw.
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def sidebar():
    """Draw the controls and return (Params, backend, model, classify original?, ROI, reject configuration)."""
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.sidebar.header("Model")
    if not MODELS:
        st.sidebar.error("No checkpoint yet. Run src/train.py first.")
        st.stop()
    model = st.sidebar.selectbox("Checkpoint", MODELS, format_func=lambda p: p.stem)
    backend = BACKEND_LABELS[st.sidebar.radio("Image processor", list(BACKEND_LABELS), key="backend",
                                              help="The from-scratch NumPy backend is slower, especially the median filter and large kernels.")]
    target = st.sidebar.radio("Classify on", ["Processed image", "Original image"], key="target")
    roi_mode = st.sidebar.radio("Region of interest (ROI)", ["Off (whole frame)", "Fixed (frame centre)", "Automatic (separate object from background)"], key="roi_mode",
                                help="Only the part inside the ROI box is classified. Automatic mode separates the object from a plain background with "
                                     "classical image processing (green box); if no object is found it falls back to a fixed 70% box (yellow box). "
                                     "On a cluttered background, skin or clothes also count as objects.")
    roi = 1.0
    if roi_mode.startswith("Fixed"):
        roi = st.sidebar.slider("ROI side (% of short side)", 30, 95, 70, step=5, key="roi_pct") / 100
    elif roi_mode.startswith("Automatic"):
        roi = pl.AUTO
    st.sidebar.header("Module 1 · Traditional processing")
    st.sidebar.button("Reset all", on_click=reset_controls)
    with st.sidebar.expander("Colour transforms", expanded=True):
        st.slider("Brightness β", -100, 100, key="brightness")
        st.slider("Contrast α", 0.3, 2.5, step=0.05, key="contrast")
        st.slider("Gamma", 0.3, 3.0, step=0.05, key="gamma")
        st.checkbox("Histogram equalisation (luma)", key="equalize")
        st.checkbox("Grayscale", key="gray")
    with st.sidebar.expander("Geometric transforms", expanded=True):
        st.slider("Rotation (°)", -180, 180, key="rotate")
        st.slider("Scale", 0.3, 2.0, step=0.05, key="scale")
        st.slider("Shift x", -0.5, 0.5, step=0.01, key="shift_x")
        st.slider("Shift y", -0.5, 0.5, step=0.01, key="shift_y")
        st.checkbox("Flip horizontally", key="flip")
    with st.sidebar.expander("Smoothing", expanded=True):
        st.selectbox("Filter", ["none", "mean", "gaussian", "median"], key="smooth",
                     format_func={"none": "None", "mean": "Mean", "gaussian": "Gaussian",
                                  "median": "Median"}.get)
        st.slider("Kernel", 3, 31, step=2, key="kernel")
        st.slider("Sigma (Gaussian)", 0.3, 10.0, step=0.1, key="sigma")
    params = Params(**{k: st.session_state[k] for k in DEFAULTS})
    clf = load_classifier(model)
    cal = load_calibration().get(model.stem)
    reject = None
    st.sidebar.header("Reject unfamiliar images")
    if cal is None or clf.ood is None:
        st.sidebar.caption("Only available for ResNet and CNN checkpoints after running ood_check.py.")
    else:
        default = load_calibration().get("default_score", "mahalanobis")  # chosen on validation by ood_check.py
        if default not in ("mahalanobis", "msp", "energy"):
            default = "mahalanobis"
        labels = {"mahalanobis": "Mahalanobis", "msp": "Max softmax (msp)", "energy": "Energy"}
        names = {"Off": None, **{labels[k] + (" (recommended)" if k == default else ""): k for k in labels}}
        score = names[st.sidebar.radio("Method", list(names), index=list(names.values()).index(default), key="reject_method",
                                       help="A score below the threshold means the image does not look like the trash the model learned, and 'uncertain' is shown instead of a class. "
                                            "Mahalanobis measures distance in the network's feature space and separates unfamiliar images better than softmax.")]
        if score:
            pct = st.sidebar.slider("Reject the lowest q% of valid trash images", 1, 30, 5, key="reject_pct",
                                    help="The threshold comes from validation images. A larger q blocks more unfamiliar images but also wrongly rejects more real trash.")
            if roi != 1.0:
                st.sidebar.caption("Note: the thresholds were calibrated on whole images, without ROI. With an ROI the "
                                   "real rejection rate can differ from q%.")
            reject = (cal, score, pct)
    return params, backend, clf, target == "Original image", roi, reject


def prob_frame(probs, classes):
    return pd.DataFrame({"Probability (%)": np.asarray(probs) * 100}, index=list(classes))


def verdict_of(scores, reject):
    """(rejected?, score, threshold) or (False, None, None) when rejection is off."""
    return pl.decide(scores, *reject) if reject else (False, None, None)


def show_prediction(slot, probs, ms, classes, verdict=(False, None, None)):
    """Module 2: top-1 label, confidence, time and the probability chart of all classes. Rejected images show "uncertain"."""
    label, conf = pl.top1(probs, classes)
    rejected, value, threshold = verdict
    with slot.container():
        a, b, c = st.columns(3)
        a.metric("Top-1", pl.REJECT_LABEL if rejected else label)
        b.metric("Confidence", f"{conf * 100:.1f}%")
        c.metric("Time", f"{ms:.1f} ms")
        if rejected:
            st.warning(f"Possibly not trash: score {value:.1f} < threshold {threshold:.1f}. The model's original prediction is {label} ({conf * 100:.1f}%).")
        st.bar_chart(prob_frame(probs, classes), y="Probability (%)", horizontal=True)
    return pl.REJECT_LABEL if rejected else label, conf


def png_bytes(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


def sample_paths():
    """Sample images = the test-set images in the manifest (never used for training or model selection)."""
    manifest = RESULTS / "split_manifest.csv"
    if not manifest.exists():
        return []
    with open(manifest, newline="", encoding="utf-8") as f:
        rows = [r["image"] for r in csv.DictReader(f) if r["split"] == "test"]
    return sorted(r.split("/", 1)[1] for r in rows if (DATA_ROOT / r).exists())  # drop the dataset-resized/ prefix


def image_mode(params, backend, clf, use_original, roi, reject):
    left, right = st.columns([3, 2])
    upload = left.file_uploader("Upload image (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
    samples = sample_paths()
    pick = right.selectbox("Or pick a sample from the test set", ["—"] + samples) if samples else "—"
    if upload is not None:
        raw = pl.decode_image(upload.getvalue())  # decode a jpg/png; transparent PNGs are composited on white
        name = Path(upload.name).stem
        if raw is None:
            st.error("Could not read this image.")
            return
    elif pick != "—":
        raw = cv2.imread(str(DATA_ROOT / "dataset-resized" / pick), cv2.IMREAD_COLOR)
        name = Path(pick).stem
    else:
        st.info("Upload an image or pick a sample to start.")
        return
    original = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    t0 = time.perf_counter()
    processed = pl.process(original, params, backend)  # Module 1
    process_ms = (time.perf_counter() - t0) * 1000
    target = original if use_original else processed
    rect = None if (roi != pl.AUTO and roi >= 1) else pl.roi_rect(target, roi)  # one box for both the crop and the overlay
    probs, scores, infer_ms = clf.predict_full(target if rect is None else pl.crop_rect(target, rect))  # Module 2 (inside the ROI only)
    verdict = verdict_of(scores, reject)
    c1, c2 = st.columns(2)
    c1.image(original, caption=f"Original {original.shape[1]}×{original.shape[0]}", width=340)
    c2.image(processed if rect is None else pl.draw_rect(processed, rect), caption=f"After Module 1 ({process_ms:.1f} ms)" + (", automatic ROI" if roi == pl.AUTO else (f", ROI box {roi * 100:.0f}%" if roi < 1 else "")), width=340)
    label, conf = show_prediction(st.container(), probs, infer_ms, clf.classes, verdict)
    st.caption(f"Total pipeline time: {process_ms + infer_ms:.1f} ms · "
               f"classified on the {'original' if use_original else 'processed'} image")
    stamped = pl.annotate(processed if rect is None else pl.draw_rect(processed, rect), label, conf, process_ms + infer_ms)
    d1, d2 = st.columns(2)
    d1.download_button("Snapshot & export: PNG with label", png_bytes(stamped), f"{name}_{label}.png", "image/png")
    d2.download_button("Export probabilities (JSON)", json.dumps(
        {"image": name, "top1": label, "confidence": conf, "probabilities": dict(zip(clf.classes, map(float, probs))),
         "classified_on": "original" if use_original else "processed", "roi": roi, "rejected": verdict[0], "reject_score": verdict[1], "reject_threshold": verdict[2], "params": params.__dict__, "process_ms": process_ms, "infer_ms": infer_ms}, indent=1),
        f"{name}.json", "application/json")


def video_mode(params, backend, clf, use_original, roi, reject):
    upload = st.file_uploader("Upload video (.mp4, .avi, .mov, .mkv)", type=["mp4", "avi", "mov", "mkv"])
    stride = st.slider("Classify every N frames", 1, 10, 2)
    limit = st.number_input("Maximum frames (0 = whole video)", 0, 100000, 0)
    if upload is not None and st.button("Process video", type="primary"):
        work = Path(tempfile.mkdtemp())
        src, dst = work / "in.mp4", work / "annotated.mp4"
        src.write_bytes(upload.getvalue())
        bar = st.progress(0.0)
        rows, fps = pl.process_video(src, dst, params, clf, backend, stride, int(limit) or None, bar.progress,
                                     use_original=use_original, roi=roi, reject=reject)
        st.session_state["video"] = dict(rows=rows, fps=fps, data=dst.read_bytes(), name=Path(upload.name).stem)
        bar.empty()
    res = st.session_state.get("video")
    if res is None:
        st.info("Upload a video, then press Process video.")
        return
    probs = pd.DataFrame(res["rows"], columns=["frame", *clf.classes, "ms"]).set_index("frame")
    left, right = st.columns(2)
    left.video(res["data"], format="video/mp4")
    left.caption(f"{len(probs)} classifications · {probs['ms'].mean():.1f} ms on average · {res['fps']:.1f} fps")
    right.line_chart(probs[list(clf.classes)] * 100)  # per-class probability by frame
    votes = probs[list(clf.classes)].idxmax(axis=1).value_counts().reindex(clf.classes, fill_value=0)
    right.bar_chart(votes.rename("Number of predictions"), horizontal=True)
    st.download_button("Snapshot & export: annotated video (.mp4)", res["data"], f"{res['name']}_annotated.mp4",
                       "video/mp4")


def live_mode(params, backend, clf, use_original, roi, reject):
    st.caption("Webcam, video file or network stream. Enter a camera index (0, 1...) or a URL (rtsp/http).")
    c1, c2, c3 = st.columns([2, 1, 1])
    source = c1.text_input("Source", "0")
    record = c2.checkbox("Record video")
    run = c3.toggle("Start", key="live_run")
    frame_slot, pred_slot = st.columns([1, 1])
    img_slot, stat_slot = frame_slot.empty(), pred_slot.empty()
    if run:
        st.session_state.pop("live_tmp", None)  # the previous run's recording must not be exported for this run
        cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not cap.isOpened():
            st.error(f"Could not open source {source!r}.")
            return
        rect_prev = None
        writer, tmp, fps_avg, last_t = None, Path(tempfile.mkdtemp()) / "live.mp4", 0.0, time.perf_counter()
        rec_fps = cap.get(cv2.CAP_PROP_FPS) or 20.0  # record at the source frame rate, default 20 if the source does not report one
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    st.warning("End of stream.")
                    break
                t0 = time.perf_counter()
                raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frame = pl.process(raw, params, backend)
                target = raw if use_original else frame  # respect the "Classify on" choice
                if roi != pl.AUTO and roi >= 1:
                    rect = None
                else:
                    rect = pl.roi_rect(target, roi)
                    if roi == pl.AUTO:
                        rect = rect_prev = pl.blend_rect(rect_prev, rect)  # smooth so the box does not jitter
                probs, scores, ms = clf.predict_full(target if rect is None else pl.crop_rect(target, rect))
                verdict = verdict_of(scores, reject)
                label, conf = (pl.REJECT_LABEL, 0.0) if verdict[0] else pl.top1(probs, clf.classes)
                now = time.perf_counter()
                fps_avg = 0.9 * fps_avg + 0.1 / max(now - last_t, 1e-6) if fps_avg else 1 / max(now - last_t, 1e-6)
                last_t = now
                shown = pl.annotate(frame if rect is None else pl.draw_rect(frame, rect), label, conf, (now - t0) * 1000)
                img_slot.image(shown, channels="RGB", caption=f"{fps_avg:.1f} fps", width="stretch")
                show_prediction(stat_slot, probs, ms, clf.classes, verdict)
                st.session_state["last_frame"] = shown  # The snapshot uses the last frame when stopped.
                if record:
                    if writer is None:
                        writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), rec_fps,
                                                 (shown.shape[1], shown.shape[0]))
                        st.session_state["live_tmp"] = str(tmp)
                    writer.write(cv2.cvtColor(shown, cv2.COLOR_RGB2BGR))
        finally:
            cap.release()
            if writer is not None:
                writer.release()
    elif "last_frame" in st.session_state:
        st.image(st.session_state["last_frame"], caption="Last frame", width=480)
        st.download_button("Snapshot: download last frame (PNG)", png_bytes(st.session_state["last_frame"]),
                           "snapshot.png", "image/png")
        tmp = st.session_state.get("live_tmp")
        if tmp and Path(tmp).exists():
            out = Path(tmp).with_name("live_h264.mp4")
            if not out.exists():
                pl.to_h264(tmp, out)
            st.download_button("Export recorded video (.mp4)", out.read_bytes(), "live.mp4", "video/mp4")


def main():
    if shutil.which("ffmpeg") is None:
        st.warning("ffmpeg not found: exported video will be mp4v and may not play in a browser.")
    st.title("Multi-class image & video processing system — recycling trash classification")
    params, backend, clf, use_original, roi, reject = sidebar()
    st.caption(f"Model: {clf.arch.upper()} · {len(clf.classes)} classes ({', '.join(clf.classes)}). "
               "The training set (TrashNet) shows one object on a white board; images with other backgrounds may be misclassified.")
    mode = st.radio("Input source", ["Image", "Video", "Webcam / live stream"], horizontal=True)
    {"Image": image_mode, "Video": video_mode, "Webcam / live stream": live_mode}[mode](
        params, "opencv" if mode.startswith("Webcam") else backend, clf, use_original, roi, reject)


main()
