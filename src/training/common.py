"""Shared data loading, preprocessing, evaluation and reporting for training.

Every training script imports from here so that all models see exactly the same
images, preprocessing, and metrics.  The inference/app code should also use
``build_transform(training=False)`` and ``load_rgb_image`` so predictions match
what the model saw during training.
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib

if "matplotlib.pyplot" not in sys.modules:
    # Training only saves figures; a window-less backend is faster and safe in
    # DataLoader workers.  Tools that import pyplot first keep their own backend.
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "results" / "data" / "clean_split_manifest.csv"
RESULTS_DIR = PROJECT_ROOT / "results"

# Keep downloaded ImageNet weights inside the project instead of a user-wide cache.
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".cache" / "torch"))

# Short crop name used on the command line -> task name used in the manifest.
TASKS = {
    "wheat": "wheat_condition",
    "chickpea": "chickpea_fusarium_severity",
    "soybean": "soybean_health",
}
SPLITS = ("train", "validation", "test")

IMAGE_SIZE = 224
RESIZE_SIZE = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str


# ---------------------------------------------------------------------------
# Reproducibility and hardware
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS generators


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple-silicon GPU
        return torch.device("mps")
    return torch.device("cpu")


def default_workers() -> int:
    return min(6, max(0, (os.cpu_count() or 1) - 2))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def resolve_path(path: str) -> Path:
    """Manifest paths are relative to the repository root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def read_samples(manifest: Path, crop: str) -> tuple[dict[str, list[Sample]], list[str]]:
    """Read one crop's train/validation/test samples from the clean manifest."""
    task = TASKS[crop]
    samples: dict[str, list[Sample]] = {split: [] for split in SPLITS}
    with manifest.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["task"] == task and row["split"] in samples:
                samples[row["split"]].append(Sample(resolve_path(row["path"]), row["label"]))
    labels = sorted({sample.label for values in samples.values() for sample in values})
    missing = [split for split, values in samples.items() if not values]
    if not labels or missing:
        raise ValueError(f"Manifest has no {task} images for split(s): {missing or list(SPLITS)}")
    for split, values in samples.items():
        absent = set(labels) - {sample.label for sample in values}
        if absent:
            raise ValueError(f"{task} {split} split has no images for: {sorted(absent)}")
    return samples, labels


def load_rgb_image(path: Path) -> Image.Image:
    """Open an image upright (EXIF rotation applied) as RGB.

    ``draft`` lets the JPEG decoder skip full resolution for large camera photos
    (e.g. 4608x3456 soybean images), which makes loading many times faster
    without affecting the 224x224 model input.
    """
    with Image.open(path) as image:
        image.draft("RGB", (RESIZE_SIZE * 2, RESIZE_SIZE * 2))
        upright = ImageOps.exif_transpose(image)
        return upright.convert("RGB")


def build_transform(training: bool) -> transforms.Compose:
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if training:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),  # leaves have no fixed "up" in close-ups
            # No RandomRotation: it fills the corners with black, which the model
            # can learn as a fake clue (and nearest-neighbour rotation is jagged).
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize(RESIZE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        normalize,
    ])


class ManifestDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(self, samples: list[Sample], label_to_index: dict[str, int], training: bool) -> None:
        self.samples = samples
        self.label_to_index = label_to_index
        self.transform = build_transform(training)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        return self.transform(load_rgb_image(sample.path)), self.label_to_index[sample.label]


def make_loaders(samples: dict[str, list[Sample]], labels: list[str], batch_size: int,
                 workers: int, seed: int, dataset_cls: type[Dataset] = ManifestDataset) -> dict[str, DataLoader]:
    label_to_index = {label: index for index, label in enumerate(labels)}
    generator = torch.Generator().manual_seed(seed)
    common: dict = {"batch_size": batch_size, "num_workers": workers}
    if workers > 0:
        common["persistent_workers"] = True
        if sys.platform == "darwin":
            # macOS's default "spawn" workers stall ~5 s each when shutting down
            # (20-30 s per loader per epoch); "forkserver" workers exit at once.
            common["multiprocessing_context"] = "forkserver"
    return {
        "train": DataLoader(dataset_cls(samples["train"], label_to_index, training=True),
                            shuffle=True, generator=generator, **common),
        "validation": DataLoader(dataset_cls(samples["validation"], label_to_index, training=False), **common),
        "test": DataLoader(dataset_cls(samples["test"], label_to_index, training=False), **common),
    }


def class_weights(train_samples: list[Sample], labels: list[str], device: torch.device) -> torch.Tensor:
    """Inverse-frequency weights so rare classes count as much as common ones."""
    counts = Counter(sample.label for sample in train_samples)
    total = len(train_samples)
    return torch.tensor([total / (len(labels) * counts[label]) for label in labels],
                        dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# Training and evaluation helpers
# ---------------------------------------------------------------------------

def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
                    optimizer: torch.optim.Optimizer, device: torch.device,
                    prepare_train_mode=None) -> float:
    if prepare_train_mode is None:
        model.train()
    else:
        prepare_train_mode(model)
    total_loss = total = 0.0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(targets)
        total += len(targets)
    return total_loss / total


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[int], list[int], list[float]]:
    """Return (true labels, predicted labels, confidence of each prediction)."""
    model.eval()
    truth: list[int] = []
    predicted: list[int] = []
    confidence: list[float] = []
    for images, targets in loader:
        probabilities = torch.softmax(model(images.to(device)), dim=1).cpu()
        best, guessed = probabilities.max(dim=1)
        truth.extend(targets.tolist())
        predicted.extend(guessed.tolist())
        confidence.extend(best.tolist())
    return truth, predicted, confidence


def accuracy(truth: list[int], predicted: list[int]) -> float:
    return float(np.mean(np.asarray(truth) == np.asarray(predicted))) if truth else 0.0


def macro_f1(truth: list[int], predicted: list[int], classes: int) -> float:
    return float(f1_score(truth, predicted, labels=list(range(classes)), average="macro", zero_division=0))


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


@torch.no_grad()
def cpu_latency_ms(model: nn.Module, runs: int = 30) -> float:
    """Median single-image CPU inference time — a rough proxy for phone speed."""
    cpu_model = model.to("cpu").eval()
    image = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    for _ in range(5):
        cpu_model(image)
    timings = []
    for _ in range(runs):
        start = time.perf_counter()
        cpu_model(image)
        timings.append((time.perf_counter() - start) * 1000)
    return float(np.median(timings))


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def save_confusion_matrix(matrix: np.ndarray, labels: list[str], output: Path, title: str = "") -> None:
    """Counts plus row-normalised recall colouring, so small classes stay readable."""
    rows = matrix.sum(axis=1, keepdims=True)
    normalised = np.divide(matrix, rows, out=np.zeros_like(matrix, dtype=float), where=rows > 0)
    size = max(5, 0.75 * len(labels) + 3)
    figure, axis = plt.subplots(figsize=(size + 1.5, size))
    image = axis.imshow(normalised, interpolation="nearest", cmap="Greens", vmin=0, vmax=1)
    figure.colorbar(image, ax=axis, label="Share of true class")
    axis.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
             ylabel="True label", xlabel="Predicted label", title=title)
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.set_yticklabels(labels)
    for row, column in np.ndindex(matrix.shape):
        axis.text(column, row, matrix[row, column], ha="center", va="center", fontsize=8,
                  color="white" if normalised[row, column] > 0.5 else "black")
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def save_training_curves(history: list[dict], output: Path, title: str = "") -> None:
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(epochs, [row["train_loss"] for row in history], marker="o")
    left.set(xlabel="Epoch", ylabel="Training loss", title="Training loss")
    right.plot(epochs, [row["validation_macro_f1"] for row in history], marker="o", label="macro F1")
    right.plot(epochs, [row["validation_accuracy"] for row in history], marker="s", label="accuracy")
    right.set(xlabel="Epoch", ylabel="Score", title="Validation", ylim=(0, 1))
    right.legend()
    for row in history:
        if row.get("stage") == "finetune" and (row["epoch"] == 1 or history[row["epoch"] - 2].get("stage") != "finetune"):
            for axis in (left, right):
                axis.axvline(row["epoch"] - 0.5, color="grey", linestyle="--", linewidth=1)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output, dpi=140)
    plt.close(figure)


def write_test_predictions(samples: list[Sample], labels: list[str], truth: list[int],
                           predicted: list[int], confidence: list[float], output: Path) -> None:
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "true_label", "predicted_label", "confidence", "correct"])
        for sample, actual, guess, score in zip(samples, truth, predicted, confidence):
            path = sample.path.relative_to(PROJECT_ROOT).as_posix() if sample.path.is_relative_to(PROJECT_ROOT) else str(sample.path)
            writer.writerow([path, labels[actual], labels[guess], f"{score:.4f}", actual == guess])


def test_report(truth: list[int], predicted: list[int], labels: list[str]) -> dict:
    indices = list(range(len(labels)))
    return {
        "test_accuracy": accuracy(truth, predicted),
        "test_macro_f1": macro_f1(truth, predicted, len(labels)),
        "classification_report": classification_report(
            truth, predicted, labels=indices, target_names=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=indices).tolist(),
    }


def split_sizes(samples: dict[str, list[Sample]], labels: list[str]) -> dict[str, dict[str, int]]:
    return {split: {label: sum(sample.label == label for sample in values) for label in labels}
            for split, values in samples.items()}


def write_json(data: dict, output: Path) -> None:
    output.write_text(json.dumps(data, indent=2), encoding="utf-8")
