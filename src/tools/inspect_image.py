"""Inspect one image file: file metadata, EXIF orientation, and pixel statistics.

Merges the former ``image_inspector.py`` / ``inspect_image.py`` (file metadata)
and ``pixel_inspector.py`` / ``image_pixels.py`` (pixel values).

Usage::

    python3 src/tools/inspect_image.py datasets/wheat/data/train/Healthy/healthy_0.png
    python3 src/tools/inspect_image.py            # picks the first dataset image it finds
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "datasets"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EXIF_ORIENTATION_TAG = 274
EXIF_ORIENTATIONS = {
    1: "normal", 2: "mirrored", 3: "rotated 180°", 4: "flipped vertically",
    5: "mirrored + rotated 90° CCW", 6: "rotated 90° CW", 7: "mirrored + rotated 90° CW", 8: "rotated 90° CCW",
}
MODE_CHANNELS = {"1": 1, "L": 1, "P": 1, "I": 1, "F": 1, "LA": 2, "RGB": 3, "YCbCr": 3,
                 "LAB": 3, "HSV": 3, "RGBA": 4, "CMYK": 4}


# ---------------------------------------------------------------------------
# Shared helpers (also used by preprocess_image.py and visualize.py)
# ---------------------------------------------------------------------------

def load_image(image_path: Path | str) -> Image.Image:
    """Open and verify an image, raising a clear error if it is missing or corrupt."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: '{path}'")
    if not path.is_file():
        raise ValueError(f"Path is a directory, not a file: '{path}'")
    try:
        with Image.open(path) as probe:
            probe.verify()  # checks structure; the probe cannot be used afterwards
        return Image.open(path)
    except UnidentifiedImageError as error:
        raise UnidentifiedImageError(f"Unsupported or invalid image format: '{path.name}'") from error
    except OSError as error:
        raise OSError(f"Corrupted image file '{path.name}': {error}") from error


def find_sample_image(datasets_dir: Path = DATASETS_DIR) -> Path | None:
    """First image under ``datasets/`` (skipping hidden files), for demo runs."""
    if not datasets_dir.is_dir():
        return None
    for path in sorted(datasets_dir.rglob("*")):
        if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file() and not any(
                part.startswith(".") for part in path.relative_to(datasets_dir).parts):
            return path
    return None


def image_path_from_cli(argument: str | None, usage: str) -> Path:
    if argument:
        return Path(argument)
    sample = find_sample_image()
    if sample is None:
        sys.exit(f"Usage: {usage}")
    print(f"No path given — using sample image: {display_path(sample)}\n")
    return sample


def display_path(path: Path) -> str:
    resolved = path.resolve()
    return str(resolved.relative_to(PROJECT_ROOT)) if resolved.is_relative_to(PROJECT_ROOT) else str(resolved)


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------

@dataclass
class ImageReport:
    path: Path
    format: str
    mode: str
    channels: int
    width: int
    height: int
    aspect_ratio: str
    orientation: str
    exif_orientation: str
    upright_size: tuple[int, int]
    size_kb: float
    dtype: str
    channel_min: list[float]
    channel_max: list[float]
    channel_mean: list[float]
    channel_std: list[float]
    sample_pixels: dict[str, object]


def inspect_image(image_path: Path | str) -> ImageReport:
    path = Path(image_path)
    with load_image(path) as image:
        width, height = image.size
        exif_value = image.getexif().get(EXIF_ORIENTATION_TAG, 1)
        upright = ImageOps.exif_transpose(image)
        pixels = np.asarray(image)
        divisor = math.gcd(width, height) or 1
        flat = pixels.reshape(-1, 1) if pixels.ndim == 2 else pixels.reshape(-1, pixels.shape[2])
        h, w = pixels.shape[:2]
        sample = {name: pixels[y, x].tolist() if pixels.ndim == 3 else pixels[y, x].item()
                  for name, (y, x) in {"top_left": (0, 0), "center": (h // 2, w // 2),
                                       "bottom_right": (h - 1, w - 1)}.items()}
        return ImageReport(
            path=path,
            format=image.format or path.suffix.strip(".").upper(),
            mode=image.mode,
            channels=MODE_CHANNELS.get(image.mode, len(image.mode)),
            width=width, height=height,
            aspect_ratio=f"{width // divisor}:{height // divisor} ({width / height:.3f})",
            orientation="Square" if width == height else "Landscape" if width > height else "Portrait",
            exif_orientation=f"{exif_value} ({EXIF_ORIENTATIONS.get(exif_value, 'unknown')})",
            upright_size=upright.size,
            size_kb=round(path.stat().st_size / 1024, 1),
            dtype=str(pixels.dtype),
            channel_min=flat.min(axis=0).tolist(),
            channel_max=flat.max(axis=0).tolist(),
            channel_mean=[round(float(v), 2) for v in flat.mean(axis=0)],
            channel_std=[round(float(v), 2) for v in flat.std(axis=0)],
            sample_pixels=sample,
        )


def format_report(report: ImageReport) -> str:
    names = list(report.mode) if report.mode in {"RGB", "RGBA", "CMYK", "LA"} else [report.mode]
    stats = "\n".join(
        f"  {name:<4} min {lo:>5}  max {hi:>5}  mean {mean:>7}  std {std:>7}"
        for name, lo, hi, mean, std in zip(names, report.channel_min, report.channel_max,
                                           report.channel_mean, report.channel_std))
    warning = ""
    if report.upright_size != (report.width, report.height) or not report.exif_orientation.startswith("1"):
        warning = ("\n  ⚠ EXIF says this photo should be rotated. Training code applies the rotation "
                   "(ImageOps.exif_transpose);\n    tools that ignore EXIF will show it sideways.")
    return "\n".join([
        "=" * 56,
        "IMAGE INSPECTION REPORT",
        "=" * 56,
        f"File            : {display_path(report.path)}",
        f"Format / Mode   : {report.format} / {report.mode} ({report.channels} channels)",
        f"Resolution      : {report.width} × {report.height}  ({report.orientation}, aspect {report.aspect_ratio})",
        f"EXIF rotation   : {report.exif_orientation}  → upright size {report.upright_size[0]} × {report.upright_size[1]}",
        f"File size       : {report.size_kb:,} KB",
        f"Pixel dtype     : {report.dtype}",
        "Pixel statistics per channel:",
        stats,
        "Sample pixels   : " + ", ".join(f"{k}={v}" for k, v in report.sample_pixels.items()),
        "=" * 56,
    ]) + warning


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", nargs="?", help="Image path (default: first image under datasets/)")
    args = parser.parse_args()
    path = image_path_from_cli(args.image, "python3 src/tools/inspect_image.py <image>")
    try:
        print(format_report(inspect_image(path)))
    except (OSError, ValueError) as error:
        sys.exit(f"❌ Inspection failed: {error}")


if __name__ == "__main__":
    main()
