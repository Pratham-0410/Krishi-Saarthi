# Krishi Saarthi

Krishi Saarthi is a plant-health image classification project for wheat,
chickpea, and soybean.

| Crop | Task | Classes |
| --- | --- | ---: |
| Wheat | Disease / pest identification | 15 |
| Chickpea | Fusarium wilt severity (1, 3, 5, 7, 9) | 5 |
| Soybean | Healthy vs diseased | 2 |

**New to the team? Read [docs/START_HERE.md](docs/START_HERE.md) first.** It
covers setup, the team rules and your first task.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put the image folders under `datasets/` (shared via Drive; not in git).

## 1. Build the audited dataset manifest

```bash
python3 src/data/build_dataset_manifest.py
```

This never alters source images. It validates every image, groups exact
copies **and near-duplicates** (the same photo resized, re-encoded or saved
with a different EXIF rotation flag), excludes photos whose copies disagree on
the label, and makes a deterministic 70/15/15 train/validation/test split in
which all copies of a photo land in the same split. Paths are stored relative
to the repository root, so the manifest works on every machine.

Outputs in `results/data/`:

- `quality_report.json` — counts, duplicates, conflicts, class/split sizes.
- `source_manifest.csv` — every source image with its duplicate group.
- `clean_split_manifest.csv` — one image per photo; **the only file training uses**.
- `invalid_images.csv` — unreadable images, if any.
- `label_conflicts.csv` — copies of one photo with different labels (excluded).

Dataset scope:

- Wheat: all supplied folders, re-split (the supplied splits leak duplicates).
- Chickpea: only `FUSARIUM-22/dataset_raw`; the pre-augmented copies are excluded.
- Soybean: only labelled raw camera photos. Each photo is stored ~4 times with
  different EXIF rotation flags, so there are only ~260 unique photos and just
  17 unique healthy ones — treat soybean results as indicative only.

## 2. Train

**What is already in the repository:** `results/data/clean_split_manifest.csv`
(the exact train/validation/test split every model must use), the scores,
charts, test predictions and logs of all ResNet18 and MobileNetV3 Small runs,
and the model files the demo needs. New models (EfficientNet B0, SmallCNN)
must be trained on this same manifest with the default settings, so their
scores can be compared fairly. You still need the images in `datasets/`.

All models share `src/training/common.py` (data loading, preprocessing,
metrics), so results are directly comparable.

```bash
# Transfer learning: --mode frozen (head only) or finetune (head, then whole network)
python3 src/training/train_transfer.py --crop wheat --architecture resnet18 --mode finetune

# From-scratch SmallCNN baseline
python3 src/training/train_baseline.py --crop wheat

# Every crop × architecture × mode, one after another (logs in results/logs/)
bash src/training/run_experiments.sh
ARCHITECTURES="mobilenet_v3_small" CROPS="wheat" bash src/training/run_experiments.sh
```

Each run writes to `results/<crop>/<architecture>_<mode>/`:
`best_model.pt`, `metrics.json` (test scores, per-class report, confusion
matrix, model size, CPU latency, training history), `confusion_matrix.png`,
`training_curves.png`, and `test_predictions.csv`.

Protocol: seed 42, 224×224 input with ImageNet normalisation, class-weighted
loss, best epoch chosen by validation macro F1 with early stopping, and the
test split evaluated once at the end.

## 3. Live demo and predictions

```bash
python3 src/app/demo.py --open                 # web demo at http://127.0.0.1:7860
python3 src/inference/predict.py <image> --crop wheat
```

The demo lets you upload or click a leaf photo, shows the top predictions and
an advice card (signs, cause, what to do now, prevention) in English or Hindi,
and includes the results and data-cleaning story.

The advice text lives in `data/disease_info.json`, so it can be reviewed and
edited without touching code. Spray doses appear only where an ICAR or
Government of India source gives one; otherwise the card refers the farmer to
the KVK or the Kisan Call Centre (1800-180-1551). When the model is unsure, no
treatment is shown. Check the file after editing it:

```bash
python3 tests/test_disease_info.py
``` See
`docs/review_demo_guide.md` for the review walkthrough.

## 4. Inspect images

```bash
python3 src/tools/explore_datasets.py                       # folder tree and image counts
python3 src/tools/inspect_image.py <image>                  # file, EXIF and pixel statistics
python3 src/tools/preprocess_image.py <image> --augment     # exactly what the model sees
python3 src/tools/visualize.py image <image>                # main colours + histogram
python3 src/tools/visualize.py grid --crop wheat            # random images per class
```

Figures are saved to `results/figures/` (add `--show` to open a window).

See `docs/model_training_handoff.md` for results and the team protocol.
