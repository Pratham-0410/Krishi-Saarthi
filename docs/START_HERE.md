# Start here: joining Krishi Saarthi

Read this before you change anything. It takes about 10 minutes and saves a
lot of re-training.

> `docs/team_workload.pdf` is older than this guide. Where they disagree,
> follow this guide. In particular, `results/` **is** now in the repository on
> purpose (see [What to commit](#6-what-to-commit-and-what-not-to)).

## 1. What the project is

Krishi Saarthi diagnoses crop problems from a leaf photo:

| Crop | The model predicts | Classes |
| --- | --- | ---: |
| Wheat | Which disease or pest | 15 |
| Chickpea | Fusarium wilt severity on the 1–9 scale | 5 |
| Soybean | Healthy or diseased | 2 |

After each diagnosis the demo app shows an advice card (what to do now,
prevention) in English or Hindi.

## 2. What is already done

| Done | Where |
| --- | --- |
| Clean, leak-free train / validation / test split | `results/data/clean_split_manifest.csv` |
| ResNet18 and MobileNetV3 Small, frozen and fine-tuned, on all 3 crops (12 runs), plus 25-epoch checks (4 runs) | `results/<crop>/<model>_<mode>/` |
| Demo web app with advice cards | `src/app/demo.py`, advice text in `data/disease_info.json` |
| Command-line prediction | `src/inference/predict.py` |

Best test macro F1 so far: wheat 85.9% (ResNet18), chickpea 67.3%
(MobileNetV3, 25 epochs), soybean 81.9% (ResNet18, unreliable: only 3 healthy
test photos).

Every run folder holds `metrics.json` (all scores, model size, speed and
training history), `confusion_matrix.png`, `training_curves.png` and
`test_predictions.csv`. Only some folders include `best_model.pt`; see section 6.

## 3. Set up (once)

```bash
git clone https://github.com/Pratham-0410/Krishi-Saarthi.git
cd Krishi-Saarthi
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then get the image folders from the team Drive and put them so the repository
looks like this (the folder names must match exactly):

```text
Krishi-Saarthi/
  datasets/
    wheat/data/{train,valid,test}/<Class name>/...
    chickpea/FUSARIUM-22/dataset_raw/...
    soyabean/SoyNet .../...
```

Check that everything works:

```bash
python3 tests/test_disease_info.py
python3 src/app/demo.py --open
```

The demo opens at http://127.0.0.1:7860. Click a test image and press
**Diagnose**. The demo works without `datasets/`; training does not.

## 4. Team rules (please follow all of them)

1. **Always train on `results/data/clean_split_manifest.csv`.** Never on the
   raw `datasets/.../train|valid|test` folders: they contain duplicates across
   splits, which inflates scores. Do not rebuild the manifest unless the team
   agrees, because every model would then need re-training.
2. **Use the default settings** of the training scripts (seed 42, 224×224
   input, batch 32, up to 12 epochs with early stopping). Different settings
   make the model comparison unfair.
3. **The test set is used once,** at the end of each run, by the script.
   Never choose settings by looking at test scores; use validation scores.
4. **Work on your own branch and open a pull request.** Do not push to `main`.
5. **Never commit `datasets/` or `.venv/`.** The `.gitignore` already blocks them.

Branch workflow:

```bash
git checkout main
git pull
git checkout -b yourname-efficientnet     # one branch per task
# ... work, then:
git add -A
git commit -m "Add EfficientNet B0 results"
git push -u origin yourname-efficientnet
```

Then open a pull request on GitHub and ask a teammate to review it.

## 5. Your first task

Tasks and owners are in `docs/team_workload.pdf`. The most urgent one:

### Train EfficientNet B0 and the SmallCNN baseline

**Step 1: add EfficientNet B0.** In `src/training/train_transfer.py`, change
the `ARCHITECTURES` line and add one block to `build_model`, before the final
`raise`:

```python
ARCHITECTURES = ("resnet18", "mobilenet_v3_small", "efficientnet_b0")
```

```python
    if architecture == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, classes)
        return model, model.classifier
```

(EfficientNet B0's classifier is `Dropout` followed by `Linear(1280, 1000)`;
we replace that `Linear` with one for our classes, about 4.0 M parameters in total.)

**Step 2: smoke test (1–2 minutes).** This checks that the code runs; ignore its scores:

```bash
python3 src/training/train_transfer.py --crop soybean --architecture efficientnet_b0 --mode finetune --epochs 3 --max-batches 3 --output-dir /tmp/effnet_smoke
```

(Fine-tune mode needs more epochs than its 2 head-only epochs, hence `--epochs 3`.
It should end with a `test_macro_f1=` line and write five files to `/tmp/effnet_smoke`.)

**Step 3: train all six EfficientNet runs** (3 crops × frozen and fine-tuned):

```bash
ARCHITECTURES="efficientnet_b0" bash src/training/run_experiments.sh
```

Logs go to `results/logs/`. Our 12 ResNet18 and MobileNet runs took about 50
minutes in total on an Apple-silicon Mac; EfficientNet B0 is larger, so allow
more time. Without a GPU it is much slower. On Windows, `run_experiments.sh`
does not run; call `train_transfer.py` once per crop and mode instead.

**Step 4: train the SmallCNN baseline,** once per crop:

```bash
python3 src/training/train_baseline.py --crop wheat
python3 src/training/train_baseline.py --crop chickpea
python3 src/training/train_baseline.py --crop soybean
```

**Step 5: check the results.** Each run must have created
`results/<crop>/efficientnet_b0_<mode>/metrics.json` or
`results/<crop>/smallcnn/metrics.json`. Print the scores:

```bash
python3 -c "import json,glob; [print(p, round(json.load(open(p))['test_macro_f1'],3)) for p in sorted(glob.glob('results/*/*/metrics.json')) if '_old_split' not in p]"
```

Compare them with the existing ResNet18 and MobileNet numbers in the same list.

**Step 6: commit on your branch** (section 6 explains what goes in), then open a pull request.

### Known issues to fix along the way

- **The demo cannot load the SmallCNN.** `src/inference/predict.py` builds
  models with `build_model` from `train_transfer.py`, which does not know
  `smallcnn`. After you train it, the SmallCNN appears in the demo's model
  menu but fails if chosen. Fix: in `load_model`, build the SmallCNN from
  `train_baseline.py` when `saved["architecture"] == "smallcnn"`.
- **The report charts only know ResNet18 and MobileNet.** In
  `src/tools/make_report_figures.py`, add `efficientnet_b0` (and `smallcnn`)
  to `MODEL_COLOURS` and `MODEL_NAMES` before running it. Otherwise it crashes
  if EfficientNet becomes the best wheat model.

## 6. What to commit and what not to

| Commit | Do not commit |
| --- | --- |
| Code changes | `datasets/` (images; shared via Drive) |
| Every run's `metrics.json`, `.png` charts, `test_predictions.csv`, logs | `.venv/` |
| `best_model.pt` **only** for models the app needs (see below) | Other `best_model.pt` files (ResNet18 ones are 43 MB each) |

`.gitignore` blocks model files by default and allows only the MobileNet
models and the two ResNet18 models the demo uses. To share a new model, for
example the best EfficientNet, add a line to `.gitignore`:

```gitignore
!results/wheat/efficientnet_b0_finetune/best_model.pt
```

GitHub rejects files over 100 MB; all our models are well under that.

Before committing, check what will go in:

```bash
git status --short
```

## 7. Where things are

| Path | What it is |
| --- | --- |
| `src/data/build_dataset_manifest.py` | Builds the clean split (finds duplicates, label conflicts) |
| `src/training/common.py` | Shared loading, preprocessing and metrics; used by every model |
| `src/training/train_transfer.py` | ResNet18 / MobileNet (and EfficientNet) training |
| `src/training/train_baseline.py` | SmallCNN trained from scratch |
| `src/training/run_experiments.sh` | Runs every crop × model × mode |
| `src/inference/predict.py` | Predicts one image from the command line |
| `src/inference/advice.py` + `data/disease_info.json` | Advice cards (English and Hindi) |
| `src/app/demo.py` | The Gradio demo app |
| `src/tools/` | Image inspection, preprocessing preview, class grids, report charts |
| `tests/test_disease_info.py` | Checks the advice file; run after editing it |

## 8. Questions

Ask Pratham (model training lead) about training, the data split or the demo.
If something in this guide is wrong, fix it in your pull request.
