"""Build a test video from test images, take screenshots of the Streamlit interface and record the demo video with Playwright.

Extra requirement: pip install playwright && playwright install chromium. The TrashNet data must be in src/data.
"""
import argparse
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from pipeline import to_h264
from prepare_data import DATA_ROOT, RESULTS

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "demo"
FIGURES = ROOT.parent / "docs" / "figures"
LIVE_COPY = Path(tempfile.gettempdir()) / "trash_test.mp4"  # neutral path so screenshots do not reveal a personal folder
PICKS = [("plastic", 2), ("glass", 2), ("metal", 2), ("paper", 2), ("cardboard", 2), ("trash", 2)]  # test images for the test video


def test_files():
    """{class: [sorted test image paths]} read from split_manifest.csv."""
    import csv
    out = {}
    with open(RESULTS / "split_manifest.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test":
                out.setdefault(r["class"], []).append(r["image"])
    return {k: sorted(v) for k, v in out.items()}


def confident_names(label, n=1):
    """File names of test images of `label` that the first-seed ResNet predicts correctly with probability > 0.8 (read from results/predictions.csv).

    Lets the illustrative screenshots start from a correct prediction, so the effect of a filter is visible.
    """
    import csv
    with open(RESULTS / "predictions.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == "resnet"]
    seed = min(int(r["seed"]) for r in rows)
    ok = [Path(r["image"]).name for r in rows if int(r["seed"]) == seed and r["true"] == label == r["pred"] and float(r[f"p_{label}"]) > .8]
    return sorted(ok)[:n]


def make_test_video(path=DEMO / "trash_test.mp4", hold=12, fps=12):
    """Join test images (512x384) into a video: each image is held for `hold` frames, one image per class in turn."""
    DEMO.mkdir(exist_ok=True)
    files = test_files()
    tmp = path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (512, 384))
    for label, k in PICKS:
        frame = cv2.imread(str(DATA_ROOT / files[label][k]), cv2.IMREAD_COLOR)
        for _ in range(hold):
            writer.write(frame)
    writer.release()
    to_h264(tmp, path)
    tmp.unlink()
    return path


def make_sobel_upload():
    """Sobel edge image of a test image, saved temporarily so it can be uploaded in the reject-unfamiliar-image demo step.

    Picks the first confidently-and-correctly classified test image (metal, then the other classes) whose Sobel map the default checkpoint
    (first ResNet seed) rejects with the default method (Mahalanobis) at q=5, so the screenshot shows the rejection working.
    """
    import json
    import pipeline as pl
    ckpt = sorted((RESULTS / "models").glob("resnet_s*.pt"))[0]
    clf = pl.Classifier(ckpt)
    cal = json.loads((RESULTS / "reject_calibration.json").read_text())
    for label in ("metal", "glass", "plastic", "paper", "cardboard", "trash"):
        for name in confident_names(label, n=40):
            img = cv2.cvtColor(cv2.imread(str(DATA_ROOT / "dataset-resized" / label / name)), cv2.COLOR_BGR2RGB)
            edge = pl.edge_map(img, "sobel")
            _, scores, _ = clf.predict_full(edge)
            if pl.decide(scores, cal[ckpt.stem], cal.get("default_score", "mahalanobis"), 5)[0]:
                path = Path(tempfile.gettempdir()) / "sobel_demo.png"
                cv2.imwrite(str(path), cv2.cvtColor(edge, cv2.COLOR_RGB2BGR))
                return path
    raise RuntimeError("no Sobel image is rejected by the default checkpoint")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def slider(page, label, presses, key="ArrowRight"):
    """Move a Streamlit slider with the keyboard; each key press is one slider step."""
    thumb = page.locator('[data-testid="stSlider"]', has_text=label).locator('input[type="range"]').first
    thumb.focus()
    for _ in range(presses):
        page.keyboard.press(key)
        page.wait_for_timeout(120)
    page.wait_for_timeout(900)


def pick_sample(page, name):
    box = page.locator('[data-testid="stSelectbox"]', has_text="Or pick a sample")
    box.click()
    page.keyboard.type(name)
    page.wait_for_timeout(400)
    page.keyboard.press("Enter")
    page.wait_for_timeout(1500)


def shot(page, name, enabled=True, main_only=True):
    """Take the screenshot, then crop: drop the sidebar (main_only) and the white area at the bottom so the figure is compact in the report."""
    if not enabled:
        return
    from PIL import Image
    page.wait_for_timeout(1200)
    path = FIGURES / name
    page.screenshot(path=str(path), full_page=True)
    pixels = np.asarray(Image.open(path).convert("RGB"))
    if main_only:
        pixels = pixels[:, 304:]  # the sidebar is about 300 px wide; also drop its border
    content = np.where((pixels < 245).any(axis=(1, 2)))[0]
    Image.fromarray(pixels[60:content.max() + 24]).save(path)


def walk(page, port, test_video, shots):
    """Interaction script: image, Module 1, video, live stream. With shots=True it takes screenshots."""
    page.goto(f"http://localhost:{port}")
    page.wait_for_selector('[data-testid="stSidebar"]', timeout=60000)
    page.wait_for_timeout(2500)
    pick_sample(page, confident_names("plastic")[0])  # 1. Image mode, no filter (correct prediction)
    shot(page, "ui_image_plain.png", shots)
    slider(page, "Rotation", 12, "ArrowRight")  # 2. Module 1: rotate, darken, median smoothing
    slider(page, "Brightness", 20, "ArrowLeft")
    page.locator('[data-testid="stSelectbox"]', has_text="Filter").click()
    page.keyboard.type("Median")
    page.keyboard.press("Enter")
    page.wait_for_timeout(1500)
    slider(page, "Kernel", 4)
    shot(page, "ui_image_filtered.png", shots, main_only=False)
    page.get_by_role("button", name="Reset all").click()  # the next steps start from an unfiltered image
    page.wait_for_timeout(1500)
    pick_sample(page, confident_names("glass")[0])  # 3. Switch to other images to see the probabilities change
    pick_sample(page, confident_names("metal")[0])
    # 3b. Unfamiliar image (Sobel edge image of a test image): softmax stays confident, the Mahalanobis score rejects it
    upload = make_sobel_upload()
    page.locator('input[type="file"]').first.set_input_files(str(upload))
    page.wait_for_timeout(2500)
    shot(page, "ui_reject.png", shots)
    page.get_by_role("button", name="Reset all").click()
    page.wait_for_timeout(1500)
    page.get_by_text("Video", exact=True).first.click()  # 4. Video mode
    page.wait_for_timeout(1000)
    page.locator('input[type="file"]').set_input_files(str(test_video))
    page.wait_for_timeout(1500)
    page.get_by_role("button", name="Process video").click()
    page.wait_for_selector("video", timeout=120000)
    page.wait_for_timeout(2500)
    shot(page, "ui_video.png", shots)
    page.get_by_text("Webcam / live stream", exact=True).click()  # 5. Live stream, the source is the test video
    page.wait_for_timeout(1000)
    src = page.locator('[data-testid="stTextInput"] input').first
    src.fill(str(LIVE_COPY))  # neutral path, no personal folder in screenshots
    src.press("Enter")
    page.wait_for_timeout(1000)
    page.get_by_text("Start", exact=True).click()
    page.wait_for_timeout(4500)
    shot(page, "ui_live.png", shots)
    page.wait_for_timeout(2500)


def run_ui(video=True):
    """Pass 1: tall viewport to capture the whole page. Pass 2: 1280x800 viewport to record the demo video."""
    from playwright.sync_api import sync_playwright
    test_video = make_test_video()
    shutil.copy(test_video, LIVE_COPY)
    port = free_port()
    server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.port", str(port),
                               "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(6)
        FIGURES.mkdir(parents=True, exist_ok=True)
        rec = DEMO / "rec"
        shutil.rmtree(rec, ignore_errors=True)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            ctx = browser.new_context(viewport={"width": 1440, "height": 1500})
            walk(ctx.new_page(), port, test_video, True)
            ctx.close()
            if video:
                ctx = browser.new_context(viewport={"width": 1280, "height": 800}, record_video_dir=str(rec),
                                          record_video_size={"width": 1280, "height": 800})
                walk(ctx.new_page(), port, test_video, False)
                ctx.close()
            browser.close()
        if video:
            webm = next(rec.glob("*.webm"))
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(webm), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(DEMO / "demo_ui.mp4")], check=True)
            shutil.rmtree(rec)
    finally:
        server.terminate()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-video", action="store_true", help="screenshots only, no video recording")
    ap.add_argument("--make-test-video", action="store_true", help="only build the test video from test images")
    a = ap.parse_args()
    if a.make_test_video:
        print(make_test_video())
    else:
        run_ui(video=not a.no_video)
