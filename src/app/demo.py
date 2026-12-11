"""Krishi Saarthi live demo: upload a leaf photo and see what the model predicts.

Runs on your own computer (no internet needed once the models are trained):

    python3 src/app/demo.py            # then open http://127.0.0.1:7860
    python3 src/app/demo.py --open     # also opens the browser automatically

Tabs:
  1. Diagnose a leaf — choose a crop and model, upload or click a photo, see
     the top predictions.  "Test images" are photos the model never saw.
  2. Results — scores of every trained model, confusion matrix and training curve.
  3. Data cleaning — what was wrong with the raw data and what we fixed.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import gradio as gr
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from advice import LOW_CONFIDENCE, advice_card, advice_confidence  # noqa: E402
from common import IMAGE_SIZE, PROJECT_ROOT, RESIZE_SIZE, RESULTS_DIR, load_rgb_image  # noqa: E402
from predict import DEFAULT_RUNS, load_model, predict_image  # noqa: E402

CROPS = {"Wheat": "wheat", "Chickpea": "chickpea", "Soybean": "soybean"}
LANGUAGES = {"English": "en", "हिन्दी": "hi"}
ADVICE_PLACEHOLDER = "_Advice on what to do appears here after you press Diagnose._"
EXAMPLES_PER_CROP = 4

CROP_NOTES = {
    "wheat": "Identifies 15 conditions: 14 diseases/pests and healthy.",
    "chickpea": ("Predicts **Fusarium wilt severity** on the 1–9 scale: 1 = highly resistant (0–10% wilted) · "
                 "3 = resistant (11–20%) · 5 = moderately resistant (21–30%) · 7 = susceptible (31–50%) · "
                 "9 = highly susceptible (>50%)."),
    "soybean": ("Healthy vs diseased. ⚠️ Trained on only 17 unique healthy photos, so treat these "
                "predictions as a prototype."),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def pretty(label: str) -> str:
    if label.startswith("severity_"):
        _, level, *words = label.split("_")
        return f"Severity {level} – {' '.join(words)}"
    return label.replace("_", " ").capitalize()


def read_metrics(crop: str) -> dict[str, dict]:
    runs = {}
    for path in sorted((RESULTS_DIR / crop).glob("*/metrics.json")):
        runs[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    return runs


def run_title(run: str, metrics: dict) -> str:
    architecture = metrics.get("architecture", run)
    name = {"resnet18": "ResNet18", "mobilenet_v3_small": "MobileNetV3 Small"}.get(architecture, architecture)
    mode = metrics.get("mode", "?")
    if mode == "finetune":
        mode = f"fine-tuned ({metrics['settings']['epochs']} ep max)" if "settings" in metrics else "fine-tuned"
    return f"{name} · {mode} · test F1 {metrics['test_macro_f1']:.1%}"


def model_choices(crop: str) -> tuple[list[tuple[str, str]], str]:
    runs = read_metrics(crop)
    choices = [(run_title(run, m), run) for run, m in
               sorted(runs.items(), key=lambda item: -item[1]["test_macro_f1"])]
    default = DEFAULT_RUNS[crop] if DEFAULT_RUNS[crop] in runs else (choices[0][1] if choices else None)
    return choices, default


def test_examples(crop: str) -> list[list]:
    """A few held-out test photos (never used for training) with their true label."""
    predictions = RESULTS_DIR / crop / DEFAULT_RUNS[crop] / "test_predictions.csv"
    if not predictions.exists():
        return []
    with predictions.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    rng = random.Random(7)
    by_label: dict[str, list[dict]] = {}
    for row in rows:
        by_label.setdefault(row["true_label"], []).append(row)
    labels = sorted(by_label)
    rng.shuffle(labels)
    picked = [rng.choice(by_label[label]) for label in labels[:EXAMPLES_PER_CROP]]
    examples = []
    for row in picked:
        thumbnail = load_rgb_image(PROJECT_ROOT / row["path"])
        thumbnail.thumbnail((640, 640))  # big camera photos load slowly in the browser
        cache = RESULTS_DIR / "demo_examples" / crop
        cache.mkdir(parents=True, exist_ok=True)
        target = cache / f"{Path(row['path']).stem}.jpg"
        if not target.exists():
            thumbnail.save(target, quality=90)
        examples.append([str(target), next(k for k, v in CROPS.items() if v == crop), pretty(row["true_label"])])
    return examples


def model_view(image: Image.Image) -> Image.Image:
    """The centre crop the model actually looks at."""
    picture = image.convert("RGB")
    scale = RESIZE_SIZE / min(picture.size)
    picture = picture.resize((round(picture.width * scale), round(picture.height * scale)))
    left, top = (picture.width - IMAGE_SIZE) // 2, (picture.height - IMAGE_SIZE) // 2
    return picture.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

def on_crop_change(crop_name: str):
    crop = CROPS[crop_name]
    choices, default = model_choices(crop)
    return gr.update(choices=choices, value=default), CROP_NOTES[crop], ADVICE_PLACEHOLDER, None


def render_advice(last: dict | None, language: str) -> str:
    """The advice card for the last diagnosis, in the chosen language."""
    if not last:
        return ADVICE_PLACEHOLDER
    return advice_card(last["crop"], last["label"], last["confidence"], LANGUAGES.get(language, "en"),
                       alternatives=last["alternatives"], top=last["top"])


def diagnose(image: Image.Image | None, crop_name: str, run: str, true_label: str, language: str):
    if image is None:
        return None, "⬅️ Upload a leaf photo or click one of the test images below.", None, ADVICE_PLACEHOLDER, None
    crop = CROPS[crop_name]
    loaded = load_model((RESULTS_DIR / crop / run / "best_model.pt").resolve())
    result = predict_image(loaded, image, top_k=5)
    scores = {pretty(label): probability for label, probability in result.top}

    lines = [f"## {pretty(result.label)} — {result.confidence:.0%} confident"]
    if advice_confidence(crop, result.label, result.top) < LOW_CONFIDENCE:
        lines.append("⚠️ **Low confidence.** The model is unsure, so no treatment is shown. Please retake the "
                     "photo closer to the leaf, in good light.")
    elif result.confidence < LOW_CONFIDENCE:
        lines.append("ℹ️ The exact severity level is uncertain, but neighbouring levels need the same action.")
    if true_label:
        verdict = "✅ Correct" if true_label == pretty(result.label) else "❌ Wrong"
        lines.append(f"**Test image — true label: {true_label}.** {verdict}")
    lines.append(f"<sub>Model: {run_title(run, read_metrics(crop)[run])}</sub>")
    last = {"crop": crop, "label": result.label, "confidence": result.confidence,
            "alternatives": [label for label, _ in result.top[:3]], "top": result.top}
    return scores, "\n\n".join(lines), model_view(image), render_advice(last, language), last


def results_table(crop: str) -> str:
    runs = read_metrics(crop)
    if not runs:
        return "_No trained models for this crop yet._"
    rows = ["| Model | Mode | Test accuracy | Test macro F1 | Size | Weakest class (recall) |",
            "| --- | --- | ---: | ---: | ---: | --- |"]
    for run, m in sorted(runs.items(), key=lambda item: -item[1]["test_macro_f1"]):
        report = m["classification_report"]
        worst = min(m["labels"], key=lambda label: report[label]["recall"])
        name, mode = run_title(run, m).split(" · ")[:2]
        rows.append(f"| {name} | {mode} | {m['test_accuracy']:.1%} | **{m['test_macro_f1']:.1%}** | "
                    f"{m['model_size_mb']:.0f} MB | {pretty(worst)} ({report[worst]['recall']:.0%}) |")
    sizes = next(iter(runs.values()))["split_sizes"]
    counts = " · ".join(f"{split}: {sum(values.values()):,}" for split, values in sizes.items())
    return "\n".join(rows) + f"\n\nImages per split — {counts}"


def on_results_crop(crop_name: str):
    crop = CROPS[crop_name]
    choices, default = model_choices(crop)
    return results_table(crop), gr.update(choices=choices, value=default), *run_figures(crop_name, default)


def run_figures(crop_name: str, run: str | None):
    if not run:
        return None, None
    folder = RESULTS_DIR / CROPS[crop_name] / run
    matrix, curves = folder / "confusion_matrix.png", folder / "training_curves.png"
    return (str(matrix) if matrix.exists() else None), (str(curves) if curves.exists() else None)


def data_story() -> str:
    report_path = RESULTS_DIR / "data" / "quality_report.json"
    if not report_path.exists():
        return "_Run `python3 src/data/build_dataset_manifest.py` first._"
    r = json.loads(report_path.read_text(encoding="utf-8"))
    return f"""
| Step | Images |
| --- | ---: |
| Raw labelled images found | {r['candidate_images']:,} |
| Exact duplicate copies removed | −{r['duplicate_file_copies']:,} |
| Near-duplicate copies removed (resized / re-saved / rotation-flagged) | −{r['near_duplicate_copies']:,} |
| Photos removed because copies had **different labels** | {r['label_conflict_group_count']:,} photos |
| **Clean, unique images used for training/testing** | **{r['canonical_images_for_training']:,}** |

**Why this matters:** if a copy of a test photo is also in the training set, the model has effectively
"seen the exam paper", so its score is inflated. Removing only identical files was not enough: in soybean,
160 of 167 test photos still had a re-saved copy in training (wheat: 11 photos). Now every copy of a photo stays in the same split (70% train / 15% validation /
15% test), so the test score is honest.

**Problems still open:** the wheat images are scraped from the web (some book covers, non-wheat leaves,
watermarks), and soybean has only 17 unique healthy photos, because each photo was stored about 4 times
with different rotation flags.
"""


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def build_app() -> gr.Blocks:
    start_choices, start_default = model_choices("wheat")
    with gr.Blocks(title="Krishi Saarthi") as app:
        gr.Markdown("# 🌾 Krishi Saarthi — crop disease detection\n"
                    "Photograph a leaf → the model identifies the disease (wheat), the wilt severity "
                    "(chickpea) or whether it is healthy (soybean).")
        with gr.Tab("Diagnose a leaf"):
            with gr.Row():
                with gr.Column(scale=1):
                    crop = gr.Radio(list(CROPS), value="Wheat", label="Crop")
                    crop_note = gr.Markdown(CROP_NOTES["wheat"])
                    model = gr.Dropdown(start_choices, value=start_default, label="Model")
                    image = gr.Image(type="pil", label="Leaf photo", sources=["upload", "webcam", "clipboard"],
                                     height=320)
                    true_label = gr.Textbox(visible=False, label="True label")
                    language = gr.Radio(list(LANGUAGES), value="English", label="Advice language / सलाह की भाषा")
                    button = gr.Button("Diagnose", variant="primary")
                with gr.Column(scale=1):
                    verdict = gr.Markdown("⬅️ Upload a leaf photo or click one of the test images below.")
                    with gr.Group():
                        advice = gr.Markdown(ADVICE_PLACEHOLDER, padding=True)
                    last = gr.State(None)
                    scores = gr.Label(num_top_classes=5, label="Top predictions")
                    seen = gr.Image(label=f"What the model sees ({IMAGE_SIZE}×{IMAGE_SIZE} centre crop)",
                                    height=224, interactive=False)
            for crop_name, crop_key in CROPS.items():
                examples = test_examples(crop_key)
                if examples:
                    gr.Examples(examples, inputs=[image, crop, true_label],
                                label=f"{crop_name} test images (never seen during training) — click one, then Diagnose",
                                examples_per_page=EXAMPLES_PER_CROP)
            crop.change(on_crop_change, crop, [model, crop_note, advice, last])
            image.upload(lambda: "", None, true_label)  # an uploaded photo has no known answer
            button.click(diagnose, [image, crop, model, true_label, language], [scores, verdict, seen, advice, last])
            language.change(render_advice, [last, language], advice)

        with gr.Tab("Results"):
            results_crop = gr.Radio(list(CROPS), value="Wheat", label="Crop")
            table = gr.Markdown(results_table("wheat"))
            results_model = gr.Dropdown(start_choices, value=start_default, label="Show details for")
            first_matrix, first_curves = run_figures("Wheat", start_default)
            with gr.Row():
                matrix = gr.Image(first_matrix, label="Confusion matrix (test set)", interactive=False)
                curves = gr.Image(first_curves, label="Training curves", interactive=False)
            results_crop.change(on_results_crop, results_crop, [table, results_model, matrix, curves])
            results_model.change(run_figures, [results_crop, results_model], [matrix, curves])

        with gr.Tab("Data cleaning"):
            gr.Markdown(data_story())
            grid = RESULTS_DIR / "figures" / "class_grid_wheat.png"
            if grid.exists():
                gr.Image(str(grid), label="Random wheat training images per class", interactive=False)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open", action="store_true", help="Open the browser automatically.")
    args = parser.parse_args()
    for crop in CROPS.values():  # load models once at start so the first click is instant
        path = RESULTS_DIR / crop / DEFAULT_RUNS[crop] / "best_model.pt"
        if path.exists():
            load_model(path.resolve())
    build_app().launch(server_name="127.0.0.1", server_port=args.port, inbrowser=args.open,
                       allowed_paths=[str(RESULTS_DIR)], theme=gr.themes.Soft(primary_hue="green"))


if __name__ == "__main__":
    main()
