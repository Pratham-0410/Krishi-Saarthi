"""Load a trained checkpoint and predict the condition shown in a leaf photo.

Uses exactly the same preprocessing as training (``src/training/common.py``),
so predictions match the reported test results.

Usage::

    python3 src/inference/predict.py <image> --crop wheat
    python3 src/inference/predict.py <image> --checkpoint results/wheat/resnet18_finetune/best_model.pt
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from common import PROJECT_ROOT, RESULTS_DIR, build_transform, load_rgb_image  # noqa: E402
from train_transfer import build_model  # noqa: E402

# Default model per crop: best test macro F1 among the fine-tuned runs.
DEFAULT_RUNS = {
    "wheat": "resnet18_finetune",
    "chickpea": "mobilenet_v3_small_finetune",
    "soybean": "resnet18_finetune",
}


@dataclass
class Prediction:
    label: str
    confidence: float
    top: list[tuple[str, float]]  # (label, probability), most likely first


@dataclass
class LoadedModel:
    model: torch.nn.Module
    labels: list[str]
    architecture: str
    crop: str
    checkpoint: Path


def checkpoint_path(crop: str, run: str | None = None) -> Path:
    return RESULTS_DIR / crop / (run or DEFAULT_RUNS[crop]) / "best_model.pt"


@lru_cache(maxsize=16)
def load_model(checkpoint: Path) -> LoadedModel:
    if not checkpoint.exists():
        raise FileNotFoundError(f"No trained model at {checkpoint}. Train it first (see README).")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model, _ = build_model(saved["architecture"], len(saved["labels"]), pretrained=False)
    model.load_state_dict(saved["model_state"])
    model.eval()
    return LoadedModel(model, list(saved["labels"]), saved["architecture"], saved.get("crop", "?"), checkpoint)


@torch.no_grad()
def predict_image(loaded: LoadedModel, image: Image.Image | Path | str, top_k: int = 5) -> Prediction:
    picture = load_rgb_image(Path(image)) if isinstance(image, (str, Path)) else image.convert("RGB")
    batch = build_transform(training=False)(picture).unsqueeze(0)
    probabilities = torch.softmax(loaded.model(batch), dim=1)[0]
    values, indices = probabilities.topk(min(top_k, len(loaded.labels)))
    top = [(loaded.labels[i], float(v)) for v, i in zip(values, indices)]
    return Prediction(label=top[0][0], confidence=top[0][1], top=top)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path)
    parser.add_argument("--crop", choices=sorted(DEFAULT_RUNS), default="wheat")
    parser.add_argument("--run", help="Result folder name, e.g. mobilenet_v3_small_finetune")
    parser.add_argument("--checkpoint", type=Path, help="Path to a best_model.pt (overrides --crop/--run)")
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()

    checkpoint = args.checkpoint or checkpoint_path(args.crop, args.run)
    loaded = load_model(checkpoint.resolve())
    result = predict_image(loaded, args.image, args.top)
    shown = checkpoint.resolve()
    print(f"Model: {shown.relative_to(PROJECT_ROOT) if shown.is_relative_to(PROJECT_ROOT) else shown}")
    for label, probability in result.top:
        print(f"  {label:32s} {probability:6.1%}")


if __name__ == "__main__":
    main()
