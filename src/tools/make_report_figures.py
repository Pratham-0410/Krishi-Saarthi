"""Make the summary charts used in the presentation and the project explainer.

Reads every ``results/<crop>/<run>/metrics.json`` and ``results/data/quality_report.json``
and writes PNGs to ``results/figures/report/``:

* ``model_comparison.png`` — test macro F1 for every model, mode and crop
* ``learning_curves_<crop>.png`` — validation macro F1 per epoch (was training finished?)
* ``data_cleaning.png`` — how many images each cleaning step removed
* ``per_class_recall_wheat.png`` — which wheat classes the best model finds hardest

Usage::

    python3 src/tools/make_report_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results"
OUTPUT = RESULTS / "figures" / "report"
CROPS = ("wheat", "chickpea", "soybean")

# Validated categorical slots (blue, orange): colour = model, never rank.
MODEL_COLOURS = {"resnet18": "#2a78d6", "mobilenet_v3_small": "#eb6834"}
MODEL_NAMES = {"resnet18": "ResNet18", "mobilenet_v3_small": "MobileNetV3 Small"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
})


def load_runs(crop: str) -> dict[str, dict]:
    return {path.parent.name: json.loads(path.read_text()) for path in sorted((RESULTS / crop).glob("*/metrics.json"))}


def run_variant(run: str) -> str:
    """frozen / finetune / finetune_long from a folder name like resnet18_finetune_long."""
    for architecture in MODEL_COLOURS:
        if run.startswith(architecture + "_"):
            return run[len(architecture) + 1:]
    return run


VARIANT_LABEL = {"frozen": "Frozen", "finetune": "Fine-tuned\n(12 ep)", "finetune_long": "Fine-tuned\n(25 ep)"}
VARIANT_ORDER = ("frozen", "finetune", "finetune_long")


def model_comparison() -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for axis, crop in zip(axes, CROPS):
        runs = load_runs(crop)
        variants = [v for v in VARIANT_ORDER if any(run_variant(r) == v for r in runs)]
        width = 0.38
        for offset, architecture in ((-width / 2, "resnet18"), (width / 2, "mobilenet_v3_small")):
            for index, variant in enumerate(variants):
                metrics = runs.get(f"{architecture}_{variant}")
                if not metrics:
                    continue
                value = metrics["test_macro_f1"]
                frozen = variant == "frozen"
                axis.bar(index + offset, value, width * 0.92, color=MODEL_COLOURS[architecture],
                         alpha=0.45 if frozen else 1.0, edgecolor="white", linewidth=2,
                         label=MODEL_NAMES[architecture] if index == len(variants) - 1 else None)
                axis.text(index + offset, value + 0.015, f"{value:.0%}", ha="center", fontsize=8.5, color=INK)
        axis.set_xticks(range(len(variants)), [VARIANT_LABEL[v] for v in variants])
        axis.set_ylim(0, 1)
        title = crop.capitalize() + (" (unreliable: 3 healthy test images)" if crop == "soybean" else "")
        axis.set_title(title, fontsize=11, color=INK, loc="left")
        axis.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test macro F1 (higher is better)")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    handles, labels = axes[0].get_legend_handles_labels()
    for axis in axes[1:]:
        more_handles, more_labels = axis.get_legend_handles_labels()
        handles += [h for h, l in zip(more_handles, more_labels) if l not in labels]
        labels += [l for l in more_labels if l not in labels]
    figure.legend(handles, labels, loc="upper right", ncol=2, bbox_to_anchor=(0.995, 1.0))
    figure.suptitle("Model comparison on the held-out test set (pale bars = frozen backbone)",
                    x=0.01, ha="left", fontsize=12, color=INK)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(OUTPUT / "model_comparison.png", dpi=170)
    plt.close(figure)


def learning_curves(crop: str) -> None:
    runs = load_runs(crop)
    if not runs:
        return
    figure, axis = plt.subplots(figsize=(8, 4.4))
    lowest = 1.0
    styles = {"frozen": (":", "o"), "finetune": ("--", "s"), "finetune_long": ("-", "D")}
    for run, metrics in runs.items():
        variant = run_variant(run)
        architecture = metrics["architecture"]
        if variant not in styles:
            continue
        line, marker = styles[variant]
        epochs = [row["epoch"] for row in metrics["history"]]
        scores = [row["validation_macro_f1"] for row in metrics["history"]]
        lowest = min(lowest, *scores)
        axis.plot(epochs, scores, line, color=MODEL_COLOURS[architecture], linewidth=2, marker=marker,
                  markersize=4, label=f"{MODEL_NAMES[architecture]} · {VARIANT_LABEL[variant].replace(chr(10), ' ')}")
        best = metrics["best_epoch"]
        axis.plot(best, scores[best - 1], marker="*", markersize=13, color=MODEL_COLOURS[architecture],
                  markeredgecolor="white", zorder=5)
    axis.set(xlabel="Epoch (one full pass over the training images)", ylabel="Validation macro F1",
             ylim=(max(0.0, int(lowest * 10) / 10 - 0.05), 1))
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axis.set_title(f"{crop.capitalize()}: validation score after each epoch (★ = epoch kept)",
                   loc="left", fontsize=11, color=INK)
    axis.legend(fontsize=8, loc="lower right", ncol=2)
    figure.tight_layout()
    figure.savefig(OUTPUT / f"learning_curves_{crop}.png", dpi=170)
    plt.close(figure)


def data_cleaning() -> None:
    report_path = RESULTS / "data" / "quality_report.json"
    if not report_path.exists():
        return
    report = json.loads(report_path.read_text())
    steps = [
        ("Raw labelled images", report["candidate_images"]),
        ("After removing identical copies", report["candidate_images"] - report["duplicate_file_copies"]),
        ("After removing re-saved / resized copies",
         report["candidate_images"] - report["duplicate_file_copies"] - report["near_duplicate_copies"]),
        ("After removing photos with conflicting labels", report["canonical_images_for_training"]),
    ]
    figure, axis = plt.subplots(figsize=(9, 3.2))
    labels = [name for name, _ in steps][::-1]
    values = [value for _, value in steps][::-1]
    axis.barh(labels, values, color="#2a78d6", height=0.6, edgecolor="white", linewidth=2)
    for index, value in enumerate(values):
        axis.text(value + 200, index, f"{value:,}", va="center", fontsize=9, color=INK)
    axis.set_xlim(0, max(values) * 1.15)
    axis.set_xlabel("Images")
    axis.grid(axis="y", visible=False)
    figure.suptitle("Data cleaning: every copy of a photo is counted once and kept in one split",
                    x=0.01, ha="left", fontsize=11, color=INK)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(OUTPUT / "data_cleaning.png", dpi=170)
    plt.close(figure)


def per_class_recall(crop: str = "wheat") -> None:
    runs = load_runs(crop)
    if not runs:
        return
    run, metrics = max(runs.items(), key=lambda item: item[1]["test_macro_f1"])
    report = metrics["classification_report"]
    labels = sorted(metrics["labels"], key=lambda label: report[label]["recall"])
    recalls = [report[label]["recall"] for label in labels]
    figure, axis = plt.subplots(figsize=(8, 5.2))
    axis.barh([label.replace("_", " ") for label in labels], recalls,
              color=MODEL_COLOURS.get(metrics["architecture"], "#2a78d6"), height=0.65, edgecolor="white", linewidth=2)
    for index, value in enumerate(recalls):
        axis.text(value + 0.01, index, f"{value:.0%}", va="center", fontsize=8.5, color=INK)
    axis.set_xlim(0, 1.08)
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axis.set_xlabel("Recall: share of test photos of this class the model identified correctly")
    axis.grid(axis="y", visible=False)
    name = f"{MODEL_NAMES[metrics['architecture']]} {VARIANT_LABEL[run_variant(run)].replace(chr(10), ' ')}"
    axis.set_title(f"{crop.capitalize()} per-class recall, best model ({name})", loc="left", fontsize=11, color=INK)
    figure.tight_layout()
    figure.savefig(OUTPUT / f"per_class_recall_{crop}.png", dpi=170)
    plt.close(figure)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model_comparison()
    for crop in CROPS:
        learning_curves(crop)
    data_cleaning()
    per_class_recall("wheat")
    for path in sorted(OUTPUT.glob("*.png")):
        print(path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
