"""Show exactly what the model receives for one image.

Runs the same evaluation preprocessing the training scripts and the app use
(``src/training/common.py``): EXIF rotation → resize shorter side to 256 →
centre-crop 224 × 224 → scale to [0, 1] → ImageNet normalisation.  Use
``--augment`` to see a few random training-time augmentations instead.

This replaces the old letterbox (black-padding) preprocessor, which did not
match what the models were trained on.

Usage::

    python3 src/tools/preprocess_image.py datasets/wheat/data/train/Healthy/healthy_0.png
    python3 src/tools/preprocess_image.py <image> --augment --output aug.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from common import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, RESIZE_SIZE, build_transform, load_rgb_image  # noqa: E402
from inspect_image import display_path, image_path_from_cli, load_image  # noqa: E402

FIGURES_DIR = Path(__file__).resolve().parents[2] / "results" / "figures"


def to_displayable(tensor: torch.Tensor) -> torch.Tensor:
    """Undo ImageNet normalisation so a model input can be shown as a picture."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (tensor * std + mean).clamp(0, 1).permute(1, 2, 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", nargs="?")
    parser.add_argument("--augment", action="store_true", help="Show 5 random training augmentations.")
    parser.add_argument("--output", type=Path, help="Where to save the figure (default: results/figures/).")
    parser.add_argument("--show", action="store_true", help="Also open the figure in a window.")
    args = parser.parse_args()

    path = image_path_from_cli(args.image, "python3 src/tools/preprocess_image.py <image>")
    load_image(path).close()  # clear error for missing/corrupt files
    original = load_rgb_image(path)
    model_input = build_transform(training=False)(original)

    print("=" * 56)
    print("MODEL INPUT REPORT")
    print("=" * 56)
    print(f"File           : {display_path(path)}")
    print(f"Upright size   : {original.width} × {original.height} (after EXIF rotation)")
    print(f"Steps          : resize shorter side → {RESIZE_SIZE}, centre-crop → {IMAGE_SIZE}×{IMAGE_SIZE}, "
          f"ImageNet normalise")
    print(f"Tensor         : shape {tuple(model_input.shape)} (channels, height, width), dtype {model_input.dtype}")
    for name, channel in zip("RGB", model_input):
        print(f"  {name}: min {channel.min():6.3f}  max {channel.max():6.3f}  "
              f"mean {channel.mean():6.3f}  std {channel.std():6.3f}")
    print("=" * 56)

    panels = [("Original (upright)", original), ("Model input (eval)", to_displayable(model_input))]
    if args.augment:
        augment = build_transform(training=True)
        panels += [(f"Training augmentation {i + 1}", to_displayable(augment(original))) for i in range(5)]
    figure, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6))
    for axis, (title, picture) in zip(axes, panels):
        axis.imshow(picture)
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    figure.tight_layout()
    output = args.output or FIGURES_DIR / f"preprocess_{path.stem}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140)
    print(f"Saved figure: {display_path(output)}")
    if args.show:
        plt.show()
    plt.close(figure)


if __name__ == "__main__":
    main()
