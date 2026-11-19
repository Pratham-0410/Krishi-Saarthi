"""Train an ImageNet-pretrained model on one Krishi Saarthi crop.

Two training modes:

* ``frozen``   — the pretrained backbone stays fixed (BatchNorm statistics
  included); only the classifier head learns.  Fast, and a fair "how good are
  ImageNet features alone" reference.
* ``finetune`` — first trains the head for ``--head-epochs`` with the backbone
  frozen, then unfreezes the whole network and keeps training with a small
  learning rate for the backbone.  Usually much more accurate.

The best epoch is chosen by validation macro F1 (with early stopping), and the
held-out test split is evaluated exactly once at the end.

Examples::

    python3 src/training/train_transfer.py --crop wheat --architecture resnet18 --mode frozen
    python3 src/training/train_transfer.py --crop chickpea --architecture mobilenet_v3_small --mode finetune

Outputs go to ``results/<crop>/<architecture>_<mode>/``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DEFAULT_MANIFEST, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, PROJECT_ROOT, RESIZE_SIZE, RESULTS_DIR,
    TASKS, accuracy, class_weights, count_parameters, cpu_latency_ms, default_workers, macro_f1,
    make_loaders, pick_device, predict, read_samples, save_confusion_matrix, save_training_curves,
    set_seed, split_sizes, test_report, train_one_epoch, write_json, write_test_predictions,
)

# To add a model (e.g. EfficientNet B0): add an entry returning (model, head_module).
ARCHITECTURES = ("resnet18", "mobilenet_v3_small")


def build_model(architecture: str, classes: int, pretrained: bool = True) -> tuple[nn.Module, nn.Module]:
    """Return the model and its classifier head (the part trained in frozen mode)."""
    if architecture == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, classes)
        return model, model.fc
    if architecture == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, classes)
        return model, model.classifier
    raise ValueError(f"Unsupported architecture: {architecture}")


def set_backbone_trainable(model: nn.Module, head: nn.Module, trainable: bool) -> None:
    head_ids = {id(parameter) for parameter in head.parameters()}
    for parameter in model.parameters():
        parameter.requires_grad = trainable or id(parameter) in head_ids


def frozen_train_mode(head: nn.Module):
    """Train mode for the head only.

    A frozen backbone must stay in eval mode: in train mode BatchNorm layers keep
    updating their running statistics even though their weights are frozen,
    which silently changes the "frozen" features.
    """
    def prepare(model: nn.Module) -> None:
        model.eval()
        head.train()
    return prepare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crop", choices=sorted(TASKS), required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--mode", choices=("frozen", "finetune"), required=True)
    parser.add_argument("--epochs", type=int, default=12, help="Maximum total epochs (including head epochs).")
    parser.add_argument("--head-epochs", type=int, default=2, help="finetune only: head-only warm-up epochs.")
    parser.add_argument("--patience", type=int, default=4, help="Stop after this many epochs without validation macro-F1 gain.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Head learning rate.")
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-4, help="finetune only.")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-batches", type=int, default=0, help="Debug only: limit batches per epoch.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise ValueError("epochs, batch-size and patience must be positive")
    if args.mode == "finetune" and not 0 <= args.head_epochs < args.epochs:
        raise ValueError("finetune needs 0 <= head-epochs < epochs")

    run_name = f"{args.architecture}_{args.mode}"
    output_dir = args.output_dir or RESULTS_DIR / args.crop / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = pick_device(args.device)

    samples, labels = read_samples(args.manifest.resolve(), args.crop)
    if args.max_batches:
        limit = args.max_batches * args.batch_size
        samples = {split: values[:limit] if split == "train" else values for split, values in samples.items()}
    loaders = make_loaders(samples, labels, args.batch_size, args.workers, args.seed)
    print(f"crop={args.crop} model={run_name} device={device} classes={len(labels)} "
          f"train={len(samples['train'])} val={len(samples['validation'])} test={len(samples['test'])}", flush=True)

    model, head = build_model(args.architecture, len(labels))
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(samples["train"], labels, device),
                                    label_smoothing=args.label_smoothing)

    head_epochs = args.epochs if args.mode == "frozen" else args.head_epochs
    stages = [("head", head_epochs), ("finetune", args.epochs - head_epochs)]
    checkpoint_path = output_dir / "best_model.pt"
    history: list[dict] = []
    best_f1, best_epoch, stale = -1.0, 0, 0
    started = time.perf_counter()

    for stage, stage_epochs in stages:
        if stage_epochs <= 0 or stale >= args.patience:
            continue
        if stage == "head":
            set_backbone_trainable(model, head, trainable=False)
            optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            prepare = frozen_train_mode(head)
        else:
            set_backbone_trainable(model, head, trainable=True)
            head_ids = {id(parameter) for parameter in head.parameters()}
            backbone = [parameter for parameter in model.parameters() if id(parameter) not in head_ids]
            optimizer = torch.optim.AdamW([
                {"params": backbone, "lr": args.backbone_learning_rate},
                {"params": head.parameters(), "lr": args.backbone_learning_rate * 3},
            ], weight_decay=args.weight_decay)
            prepare = None
            stale = 0  # a new stage gets a fresh patience budget
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage_epochs)

        for _ in range(stage_epochs):
            epoch = len(history) + 1
            epoch_start = time.perf_counter()
            loader = loaders["train"]
            if args.max_batches:
                loader = [batch for _, batch in zip(range(args.max_batches), loader)]
            train_loss = train_one_epoch(model, loader, criterion, optimizer, device, prepare)
            scheduler.step()
            truth, predicted, _ = predict(model, loaders["validation"], device)
            row = {
                "epoch": epoch, "stage": stage, "train_loss": train_loss,
                "validation_accuracy": accuracy(truth, predicted),
                "validation_macro_f1": macro_f1(truth, predicted, len(labels)),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "seconds": round(time.perf_counter() - epoch_start, 1),
            }
            history.append(row)
            improved = row["validation_macro_f1"] > best_f1
            if improved:
                best_f1, best_epoch, stale = row["validation_macro_f1"], epoch, 0
                torch.save({
                    "architecture": args.architecture, "crop": args.crop, "task": TASKS[args.crop],
                    "mode": args.mode, "labels": labels, "image_size": IMAGE_SIZE, "resize_size": RESIZE_SIZE,
                    "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD), "epoch": epoch,
                    "model_state": model.state_dict(),
                }, checkpoint_path)
            else:
                stale += 1
            print(f"epoch={epoch:2d} stage={stage:8s} loss={train_loss:.4f} "
                  f"val_acc={row['validation_accuracy']:.4f} val_f1={row['validation_macro_f1']:.4f} "
                  f"time={row['seconds']}s{'  *best*' if improved else ''}", flush=True)
            if stale >= args.patience:
                print(f"early stop: no validation improvement for {args.patience} epochs", flush=True)
                break

    training_seconds = time.perf_counter() - started
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    truth, predicted, confidence = predict(model, loaders["test"], device)
    report = test_report(truth, predicted, labels)
    title = f"{args.crop} · {run_name} · test macro F1 {report['test_macro_f1']:.3f}"
    save_confusion_matrix(torch.tensor(report["confusion_matrix"]).numpy(), labels,
                          output_dir / "confusion_matrix.png", title)
    save_training_curves(history, output_dir / "training_curves.png", f"{args.crop} · {run_name}")
    write_test_predictions(samples["test"], labels, truth, predicted, confidence, output_dir / "test_predictions.csv")

    total_params, _ = count_parameters(model)
    metrics = {
        "crop": args.crop, "task": TASKS[args.crop], "architecture": args.architecture, "mode": args.mode,
        "pretrained": "imagenet", "device": str(device), "seed": args.seed,
        "settings": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
        "labels": labels, "split_sizes": split_sizes(samples, labels),
        "epochs_run": len(history), "best_epoch": best_epoch, "best_validation_macro_f1": best_f1,
        "training_minutes": round(training_seconds / 60, 2),
        "parameters": total_params,
        "model_size_mb": round(checkpoint_path.stat().st_size / 1e6, 2),
        "cpu_latency_ms_per_image": round(cpu_latency_ms(model), 2),
        **report,
        "history": history,
    }
    write_json(metrics, output_dir / "metrics.json")
    print(f"test_accuracy={metrics['test_accuracy']:.4f} test_macro_f1={metrics['test_macro_f1']:.4f} "
          f"best_epoch={best_epoch} minutes={metrics['training_minutes']}")
    print(f"outputs={output_dir.relative_to(PROJECT_ROOT) if output_dir.is_relative_to(PROJECT_ROOT) else output_dir}")


if __name__ == "__main__":
    main()
