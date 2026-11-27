# TrashNet ResNet classifier

An interactive recycling-trash classifier: upload an image or a video, or point a webcam at an object, and a **ResNet-18 fine-tuned on TrashNet** predicts one of six classes (cardboard, glass, metal, paper, plastic, trash). A Streamlit app wraps the model with classical image-processing controls, a region of interest, and a "not trash" rejection mechanism, and shows the top-1 label, confidence, latency and the probability of every class.

![Image mode](docs/figures/ui_image_plain.png)

## Features

- **Three input modes**: image, video (annotated MP4 export) and live webcam / stream.
- **Classical processing in front of the model**: colour (brightness, contrast, gamma, histogram equalisation, grayscale), geometry (rotate, scale, shift, flip) and smoothing (mean, Gaussian, median), with original-versus-processed view. Two backends: OpenCV and a from-scratch NumPy implementation.
- **Region of interest**: off, fixed centre square, or automatic (separates the object from a plain background with colour distance, Otsu and morphology).
- **Reject unfamiliar images**: Mahalanobis distance in the network's feature space (also max-softmax and energy), calibrated on validation images, so the app can answer "uncertain".
- **Snapshot & export** of the labelled image / probabilities (JSON) / annotated video.
- Three models in `src/model.py`: a hand-written **ResNet-18** (ImageNet-initialised, fine-tuned), a small **CNN trained from scratch**, and an **MLP** baseline (Tanh with a hand-written derivative).

## Results

TrashNet has no official split, so `src/prepare_data.py` builds one: byte-identical images with different labels are dropped, near-duplicates of the same class are grouped, and whole groups are split 70/15/15 (1,765 / 379 / 377 images) so that near-copies do not leak across splits. Three seeds per model; the test set is scored once, after the recipe is fixed on validation.

| Model | Input | Test accuracy | Macro-F1 | Parameters |
|---|---|---|---|---|
| **ResNet-18**, ImageNet init, fine-tuned (GPU) | 160 px | **87.36 ± 0.41 %** | 86.97 ± 0.76 % | 11.2 M |
| CNN trained from scratch (CPU) | 96 px | 76.48 ± 1.00 % | 75.63 ± 0.88 % | 0.24 M |
| MLP (Tanh, CPU) | 96 px | 46.68 ± 2.69 % | 40.20 ± 2.42 % | 1.77 M |

Reference levels on the test set: chance 16.7 %, always predicting *paper* 23.6 %. The ResNet's per-class recall (mean of 3 seeds): cardboard 98.3 %, metal 94.0 %, paper 94.0 %, trash 90.0 % (only 20 test images), glass 81.3 %, plastic 69.9 %.

![Confusion matrices](docs/figures/confusion.png)

Everything above was measured with the fp16 checkpoints of all three seeds; the repository ships one ResNet seed with int8 weights (11 MB instead of 22 MB). On that seed int8 gives the same test accuracy (87.27 %) and a validation accuracy within one image (`src/results/quantize_check.json`).

## What it does and does not handle

Honest limits, measured in `src/results/`:

- **Other backgrounds are the main weakness.** TrashNet is one object on a white board, so the model is closest to a *white-board classifier*. On 24 hand-picked web photos of a single object on a non-white background it got 11 right (46 %; `web_check.json`; the labels are mine and the sample is small, so read it as an indication). Training with random backgrounds (`src/background.py`, `src/tune_background.py`) lifted accuracy on synthetic backgrounds by about 20 points but did **not** help on those real photos, and cost about 4 points on white-board images, so it is not used. Fixing this needs labelled photos with varied backgrounds.
- **Classical filters in front of the model** (50 conditions, `robustness.csv`): flip and light smoothing are harmless; grayscale drops accuracy to 70.7 %, strong contrast reduction to 59.6 %, and Sobel/Laplacian edge images to 32 % / 25 % with the confidence still near 85–89 %.
- **Rejection is partial.** With the Mahalanobis score the AUROC against face photos (a proxy for skin) is 0.955, but at the default setting (rejecting 5 % of valid images) about 31 % of face photos still pass; it can also reject a valid object (seen once on a webcam with a plastic bottle that was otherwise recognised correctly).
- **ROI**: in a simulation where the object is shrunk onto a plain frame, the automatic ROI keeps accuracy near 78 % whether the object covers 100 %, 50 % or 35 % of the frame, but it *lowers* accuracy when the object already fills the frame (87.4 % to 78.3 %).
- **Webcam**: works in practice (a plastic bottle held in front of the camera is recognised), but no accuracy was measured on webcam frames and a network/CCTV URL source is untested.
- Transparent PNGs are composited on white before classification (decoding them plainly turns the transparent area black and the model answers "cardboard").

![Rejection](docs/figures/ui_reject.png)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0   # CPU build is enough to run everything except ResNet training
python -m pip install -r requirements.txt
cd src
streamlit run app.py          # opens http://localhost:8501
```

The repository includes the trained ResNet-18 (int8) and CNN, so the app runs without the dataset. To use the "pick a sample from the test set" box and to retrain, download TrashNet (`dataset-resized.zip` from the [TrashNet repository](https://github.com/garythung/trashnet)) into `src/data/` (layout in `src/data/README.txt`).

Tests (one test needs the dataset and is skipped without it): `cd src && python -m pytest -q test_pipeline.py`.

## Reproducing the experiments

```bash
cd src
python -B tune.py                          # scratch-CNN width / augmentation on validation -> results/pilot.csv
python -B tune_pretrained.py               # (GPU) backbone and input size on validation   -> results/pilot_pretrained.json
python -B tune_resnet.py                   # (GPU) regularisation check for the ResNet     -> results/pilot_resnet.csv
python -B train.py --archs cnn mlp         # scratch CNN + MLP, 3 seeds (CPU is fine)
python -B train.py --archs resnet --device cuda   # ResNet-18, 3 seeds (needs torchvision for the ImageNet weights; ~1 min per seed on a T4)
python -B experiments.py                   # gradient check, binary vs multiclass head, filter robustness
python -B ood_check.py --lfw /path/to/lfw-funneled.tgz   # rejection scores (LFW faces are used only as a proxy for "not trash")
python -B experiments.py --only roi        # ROI simulation
python -B audit_data.py                    # duplicates, groups, leakage risk
python -B bench.py                         # latency
python -B figures.py                       # figures in docs/figures
```

`train.py --archs ...` trains a subset and merges its results into the existing `summary.json` / `history.csv` / `predictions.csv`. Training the ResNet overwrites `results/models/resnet_s24127432.pt` with an fp16 checkpoint; `python quantize.py in.pt out.pt` converts a checkpoint to the int8 format the repository ships.

## Layout

```
src/
  app.py            Streamlit interface (image / video / webcam)
  pipeline.py       preprocessing, classical operations, ROI, classifier wrapper, rejection scores
  model.py          ResNet-18, small CNN, MLP (custom autograd for Tanh)
  train.py          training, checkpoint selection (lowest validation loss), test scoring
  prepare_data.py   leakage-aware split of TrashNet
  background.py     object masks + random backgrounds (experiment, not used by the shipped model)
  experiments.py ood_check.py audit_data.py bench.py tune*.py quantize*.py figures.py demo.py
  test_pipeline.py unit tests
  results/          metrics, predictions, calibration and the two shipped checkpoints
docs/figures/       figures used in this README
```

## Design notes

- **Preprocessing** pads the 4:3 image to a square with the median border colour instead of cropping (objects touch the left/right edges), then resizes with area averaging; training and inference share the same function.
- **Selection discipline**: the checkpoint is the epoch with the lowest validation cross-entropy; recipes (backbone, input size, regularisation) were chosen on validation only, with a pilot seed that is not one of the three reported seeds.
- The ResNet reaches ~100 % train accuracy while validation stays near 91 %, so it overfits; stronger augmentation and weight decay did not reduce validation loss (`results/pilot_resnet.csv`).

## Credits and licences

- Code: MIT (see `LICENSE`). This covers the code only.
- **TrashNet**: Gary Thung and Mindy Yang, MIT licence ([garythung/trashnet](https://github.com/garythung/trashnet)). Please cite their repository if you use the data. The dataset is not redistributed here.
- ResNet: He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016. The ResNet-18 here is re-implemented; the fine-tuned weights start from torchvision's ImageNet (`IMAGENET1K_V1`) weights, which carry their own terms.
- LFW (*Labeled Faces in the Wild*) is used only locally as a proxy for "not trash" in `ood_check.py`; no face images are included.
- 24 web photos from Wikimedia Commons were used once for a local sanity check; they are not included.
