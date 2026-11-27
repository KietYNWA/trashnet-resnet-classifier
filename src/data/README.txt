TrashNet (dataset-resized) - provenance notes and folder layout
===============================================================

Authors: Gary Thung and Mindy Yang (CS 229 final project, Stanford)
Original page: https://github.com/garythung/trashnet (accessed 2026-11-26)
Copy on Hugging Face: https://huggingface.co/datasets/garythung/trashnet
  Note: the Hugging Face card currently shows 5,054 rows, which differs from the 2,527 images of the GitHub version. The experiments use exactly the dataset-resized.zip file from GitHub.

Licence: the GitHub repository has a LICENSE file that is the MIT License (Copyright (c) 2017 Gary Thung) and the Hugging Face card lists "mit" in its metadata.
  Neither page states clearly which licence applies to the images. The authors ask (verbatim from the GitHub README):
  "If you are using the dataset, please give a citation of this repository."

Description (according to the authors): photos of a single object on a white poster board under sunlight and/or room lighting,
taken with an iPhone 7 Plus, an iPhone 5S and an iPhone SE, downsized to 512 x 384. Classes: glass, paper, cardboard, plastic, metal, trash.

Downloaded file (SHA-256 of dataset-resized.zip: see the end of this file):
  dataset-resized.zip   https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip   (42,834,870 bytes)

Folder layout (after unzipping, keep the names unchanged; ignore .DS_Store files and the __MACOSX folder if present):
  dataset-resized/cardboard/*.jpg  403 images      dataset-resized/plastic/*.jpg   482 images
  dataset-resized/glass/*.jpg      501 images      dataset-resized/paper/*.jpg     594 images
  dataset-resized/metal/*.jpg      410 images      dataset-resized/trash/*.jpg     137 images
  Total 2,527 JPEG images of 512x384. The images are not modified.

The dataset has no official split. The program (src/prepare_data.py) creates the split, recorded in src/results/split_manifest.csv:
  - Remove 6 images: 3 pairs of byte-identical images (SHA-256) with different labels (glass/metal, glass/plastic, glass/plastic).
  - Group near-duplicate images of the SAME class (mean absolute difference < 12 on the 24x18 colour image) into one group.
  - Split by group, stratified by class, ratio 70/15/15 (train 1,765, validation 379, test 377), seed 24127432.

Put the dataset-resized folder in src/data/ (or use --data /path/to) to run train.py and app.py.

SHA-256 of dataset-resized.zip: 0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2
