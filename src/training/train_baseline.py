"""Train and evaluate a small from-scratch CNN baseline on one crop.

This script deliberately consumes only ``results/data/clean_split_manifest.csv``
and never uses the original supplier split directories. Its small CNN is a
sanity-check baseline: it verifies that the data loader, preprocessing,
training loop, and evaluation outputs work before transfer-learning experiments.

    python3 src/training/train_baseline.py --crop wheat --epochs 8

Outputs go to ``results/<crop>/smallcnn/``.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DEFAULT_MANIFEST, IMAGE_SIZE, RESULTS_DIR, TASKS, Sample, accuracy, class_weights, default_workers,
    load_rgb_image, macro_f1, make_loaders, pick_device, predict, read_samples, save_confusion_matrix,
    save_training_curves, set_seed, split_sizes, test_report, train_one_epoch, write_json,
)


class BaselineDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(self, samples: list[Sample], label_to_index: dict[str, int], training: bool) -> None:
        self.samples = samples
        self.label_to_index = label_to_index
        self.augment = training

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        image = load_rgb_image(sample.path)
        # Center-crop after resizing the shorter edge. This avoids black padding
        # becoming a spurious visual feature for the classifier.
        width, height = image.size
        scale = IMAGE_SIZE / min(width, height)
        image = image.resize((round(width * scale), round(height * scale)), Image.Resampling.BILINEAR)
        left = (image.width - IMAGE_SIZE) // 2
        top = (image.height - IMAGE_SIZE) // 2
        image = image.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
        if self.augment and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(pixels).permute(2, 0, 1)
        # ImageNet-like normalization is not required for this from-scratch model,
        # but centering the input makes optimization more stable.
        tensor = (tensor - 0.5) / 0.5
        return tensor, self.label_to_index[sample.label]


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(128, num_classes))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crop", choices=sorted(TASKS), default="wheat")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive")

    set_seed(args.seed)
    samples, labels = read_samples(args.manifest.resolve(), args.crop)
    device = pick_device(args.device)
    output_dir = args.output_dir or RESULTS_DIR / args.crop / "smallcnn"
    output_dir.mkdir(parents=True, exist_ok=True)
    loaders = make_loaders(samples, labels, args.batch_size, args.workers, args.seed, BaselineDataset)

    model = SmallCNN(len(labels)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss(weight=class_weights(samples["train"], labels, device))

    best_validation_f1 = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        truth, predicted, _ = predict(model, loaders["validation"], device)
        row = {"epoch": epoch, "train_loss": train_loss, "validation_accuracy": accuracy(truth, predicted),
               "validation_macro_f1": macro_f1(truth, predicted, len(labels))}
        history.append(row)
        print(f"epoch={epoch} loss={train_loss:.4f} val_accuracy={row['validation_accuracy']:.4f} "
              f"val_macro_f1={row['validation_macro_f1']:.4f}", flush=True)
        if row["validation_macro_f1"] > best_validation_f1:
            best_validation_f1 = row["validation_macro_f1"]
            torch.save({"architecture": "smallcnn", "crop": args.crop, "model_state": model.state_dict(),
                        "labels": labels, "image_size": IMAGE_SIZE}, output_dir / "best_model.pt")

    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    truth, predicted, _ = predict(model, loaders["test"], device)
    report = test_report(truth, predicted, labels)
    save_confusion_matrix(np.array(report["confusion_matrix"]), labels, output_dir / "confusion_matrix.png",
                          f"{args.crop} · smallcnn · test macro F1 {report['test_macro_f1']:.3f}")
    save_training_curves(history, output_dir / "training_curves.png", f"{args.crop} · smallcnn")
    metrics = {"crop": args.crop, "task": TASKS[args.crop], "architecture": "smallcnn", "mode": "scratch",
               "device": str(device), "seed": args.seed, "labels": labels,
               "split_sizes": split_sizes(samples, labels), "epochs_run": len(history), **report, "history": history}
    write_json(metrics, output_dir / "metrics.json")
    print(f"test_accuracy={metrics['test_accuracy']:.4f} test_macro_f1={metrics['test_macro_f1']:.4f}")
    print(f"outputs={output_dir}")


if __name__ == "__main__":
    main()
