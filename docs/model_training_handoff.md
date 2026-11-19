# Model Training Handoff

All experiments use `results/data/clean_split_manifest.csv` (rebuilt
2026-11-19 with near-duplicate grouping) and the shared code in
`src/training/common.py`. Results from before that date are in
`results/_old_split/` and are **not comparable**: the old split let ~10% of
wheat test images have a near-copy in the training set.

## Protocol (every run)

- Seed 42; 70/15/15 split with all copies of a photo in one split
- 224×224 input, ImageNet normalisation; training augmentation = random
  resized crop (70–100%), horizontal + vertical flips, light colour jitter
- Class-weighted cross-entropy with label smoothing 0.1, AdamW, cosine LR
- `frozen`: only the classifier head trains (backbone and its BatchNorm stay fixed), up to 12 epochs
- `finetune`: 2 head-only epochs, then the whole network (backbone LR 1e-4), up to 12 epochs total
- Early stopping after 4 epochs without validation macro-F1 gain; best epoch by validation macro F1
- Test split evaluated once, at the end

Re-run everything with `bash src/training/run_experiments.sh`.

## Results — ResNet18 and MobileNetV3 Small (Pratham)

Test set. Macro F1 is the main metric (every class counts equally).

| Crop | Model | Mode | Test accuracy | Test macro F1 | Weakest class (recall) |
| --- | --- | --- | ---: | ---: | --- |
| Wheat | ResNet18 | frozen | 72.4% | 69.5% | tan_spot (20%) |
| Wheat | ResNet18 | **finetune** | **87.6%** | **85.9%** | tan_spot (60%) |
| Wheat | MobileNetV3 Small | frozen | 82.8% | 80.3% | tan_spot (48%) |
| Wheat | MobileNetV3 Small | finetune | 85.0% | 83.1% | tan_spot (56%) |
| Chickpea | ResNet18 | frozen | 52.8% | 54.4% | severity 5 (42%) |
| Chickpea | ResNet18 | finetune | 62.0% | 63.0% | severity 7 (55%) |
| Chickpea | MobileNetV3 Small | frozen | 62.9% | 63.6% | severity 5 (55%) |
| Chickpea | MobileNetV3 Small | **finetune** | **64.0%** | **66.2%** | severity 5 (49%) |
| Soybean* | ResNet18 | frozen | 69.2% | 52.8% | healthy (67%) |
| Soybean* | ResNet18 | finetune | 94.9% | 81.9% | healthy (67%) |
| Soybean* | MobileNetV3 Small | frozen | 66.7% | 54.8% | diseased (64%) |
| Soybean* | MobileNetV3 Small | finetune | 82.1% | 67.7% | diseased (81%) |

\* Soybean has only 39 test images, 3 of them healthy. One healthy image
changes macro F1 by ~15 points, so these numbers are **not reliable**.

| Model | Checkpoint size | Parameters | CPU latency (Mac, PyTorch) |
| --- | ---: | ---: | ---: |
| ResNet18 | 45 MB | 11.2 M | ~7 ms / image |
| MobileNetV3 Small | 6 MB | 1.5 M | ~27 ms / image |

The CPU latency is desktop PyTorch, where MobileNet's depthwise layers are
poorly optimised. On a phone (TFLite / Core ML / ONNX Runtime) MobileNet is
normally much faster than ResNet18, so measure it again after export.

## What the results say

1. **Fine-tuning wins on every crop**: +16 F1 points for ResNet18 on wheat.
2. **Wheat:** ResNet18 fine-tuned is the most accurate (85.9%). MobileNetV3 is
   only 2.8 points behind at one-seventh the size, so it's the better choice
   for a phone app.
3. **Wheat fine-tuning had not finished improving:** the best epochs were 11
   and 12 of 12. A longer run (e.g. `--epochs 20`) should gain a little more.
4. **tan_spot is the hardest wheat class** for every model. The class grid
   (`python3 src/tools/visualize.py grid --crop wheat`) shows why: many
   "tan_spot" images are leaves of other plants, not wheat.
5. **Chickpea is hard, but the errors are near-misses.** Severity levels are
   ordered, and the model mostly confuses neighbouring levels. For MobileNetV3
   fine-tuned, 94.5% of test predictions are correct or one level off. Report
   this "within one level" accuracy alongside exact accuracy.
6. **Soybean needs more data** (more unique healthy photos) before its results
   mean anything.

## Known data issues

- **Wheat images are scraped from the web.** They include book covers, a tree
  photo in common_root_rot, non-wheat leaves (tan_spot, mite), and stock-photo
  watermarks and text overlays (fusarium_head_blight, mildew). The model can
  learn overlays as shortcuts, so a manual clean-up pass would make results
  more trustworthy.
- **Soybean:** each photo is stored ~4 times with different EXIF rotation
  flags, and 29 photos were filed as both healthy and diseased (excluded).
  Only 17 unique healthy photos remain.
- **Runs aren't bit-for-bit reproducible.** On the Mac GPU (MPS), a repeat run
  can differ by about ±0.5 F1 points.

## Remaining work

- **EfficientNet B0 (Member 2):** add it to `build_model` in
  `src/training/train_transfer.py` (return the model and its classifier
  block), add it to `ARCHITECTURES`, then run
  `ARCHITECTURES="efficientnet_b0" bash src/training/run_experiments.sh`.
- **SmallCNN baseline (Member 2):** `python3 src/training/train_baseline.py --crop <crop>` for each crop.
- Then compare all `results/<crop>/*/metrics.json` files and pick the app model.
