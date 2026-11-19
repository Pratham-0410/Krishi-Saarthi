"""Visualise images: one-image colour analysis, or a sample grid per class.

``image`` — analyse one photo:
  * brightness from perceived luminance (0.299 R + 0.587 G + 0.114 B), not a plain average;
  * the 5 main colours found by colour clustering (median-cut), each with its
    share of the image.  Averaging all pixels (the old approach) mixes a green
    leaf and its brown lesions into one muddy colour that is in neither;
  * a figure with the photo, its colour palette, and per-channel histograms.

``grid`` — a contact sheet of random images per class from the clean manifest,
to eyeball label quality and how classes differ.

Usage::

    python3 src/tools/visualize.py image datasets/wheat/data/train/Healthy/healthy_0.png
    python3 src/tools/visualize.py grid --crop wheat --per-class 6

Figures are saved under results/figures/ (add --show to also open a window).
"""

from __future__ import annotations

import argparse
import colorsys
import csv
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))

from inspect_image import PROJECT_ROOT, display_path, image_path_from_cli, load_image  # noqa: E402

FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
MANIFEST = PROJECT_ROOT / "results" / "data" / "clean_split_manifest.csv"
TASKS = {"wheat": "wheat_condition", "chickpea": "chickpea_fusarium_severity", "soybean": "soybean_health"}


# ---------------------------------------------------------------------------
# Colour analysis
# ---------------------------------------------------------------------------

def brightness_level(mean_luminance: float) -> str:
    return "Low" if mean_luminance < 85 else "Medium" if mean_luminance <= 170 else "High"


def contrast_level(std_luminance: float) -> str:
    return "Low" if std_luminance < 40 else "Medium" if std_luminance <= 75 else "High"


def colour_name(red: int, green: int, blue: int) -> str:
    """Name an RGB colour by its hue, with grey/black/white for unsaturated colours."""
    hue, saturation, value = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
    degrees = hue * 360
    if value < 0.15:
        return "Black"
    if saturation < 0.15:
        return "White" if value > 0.85 else "Gray"
    if degrees < 15 or degrees >= 345:
        return "Red"
    if degrees < 45:
        return "Brown" if value < 0.6 else "Orange"
    if degrees < 70:
        return "Olive" if value < 0.45 else "Yellow"
    if degrees < 165:
        return "Dark green" if value < 0.35 else "Green"
    if degrees < 255:
        return "Blue"
    if degrees < 290:
        return "Purple"
    return "Pink"


@dataclass
class ColourReport:
    width: int
    height: int
    mode: str
    mean_luminance: float
    std_luminance: float
    mean_rgb: tuple[int, int, int]
    palette: list[tuple[tuple[int, int, int], float, str]]  # (rgb, share 0-1, name)

    @property
    def dominant(self) -> str:
        return self.palette[0][2] if self.palette else "Unknown"


def main_colours(image: Image.Image, count: int = 5) -> list[tuple[tuple[int, int, int], float, str]]:
    small = image.copy()
    small.thumbnail((200, 200))
    quantised = small.quantize(colors=count, method=Image.Quantize.MEDIANCUT)
    palette = quantised.getpalette()[: count * 3]
    pixels = small.width * small.height
    colours = []
    for frequency, index in sorted(quantised.getcolors(), reverse=True):
        rgb = tuple(palette[index * 3: index * 3 + 3])
        colours.append((rgb, frequency / pixels, colour_name(*rgb)))
    return colours


def analyse(image_path: Path) -> tuple[ColourReport, Image.Image]:
    with load_image(image_path) as raw:
        mode = raw.mode
        image = ImageOps.exif_transpose(raw).convert("RGB")
    luminance = np.asarray(image.convert("L"), dtype=np.float32)
    rgb = np.asarray(image, dtype=np.float32).reshape(-1, 3).mean(axis=0)
    report = ColourReport(
        width=image.width, height=image.height, mode=mode,
        mean_luminance=float(luminance.mean()), std_luminance=float(luminance.std()),
        mean_rgb=tuple(int(round(v)) for v in rgb), palette=main_colours(image),
    )
    return report, image


def format_report(path: Path, report: ColourReport) -> str:
    palette = "\n".join(f"  {share:6.1%}  {name:<11} RGB{rgb}" for rgb, share, name in report.palette)
    return "\n".join([
        "=" * 50,
        "IMAGE COLOUR ANALYSIS",
        "=" * 50,
        f"File        : {display_path(path)}",
        f"Resolution  : {report.width} × {report.height} (upright), mode {report.mode}",
        f"Brightness  : {brightness_level(report.mean_luminance)} (mean luminance {report.mean_luminance:.1f}/255)",
        f"Contrast    : {contrast_level(report.std_luminance)} (luminance std {report.std_luminance:.1f})",
        f"Average RGB : {report.mean_rgb}",
        f"Dominant    : {report.dominant}",
        "Main colours (share of image):",
        palette,
        "=" * 50,
    ])


def plot_image_analysis(path: Path, report: ColourReport, image: Image.Image) -> plt.Figure:
    figure = plt.figure(figsize=(12, 5))
    grid = figure.add_gridspec(2, 2, width_ratios=[1.3, 1], height_ratios=[1, 3])
    photo = figure.add_subplot(grid[:, 0])
    photo.imshow(image)
    photo.set_title(f"{path.name}\n{report.width}×{report.height} · dominant: {report.dominant}", fontsize=10)
    photo.axis("off")

    bar = figure.add_subplot(grid[0, 1])
    left = 0.0
    for rgb, share, name in report.palette:
        bar.barh(0, share, left=left, color=np.array(rgb) / 255, edgecolor="white")
        if share > 0.08:
            bar.text(left + share / 2, 0, f"{name}\n{share:.0%}", ha="center", va="center", fontsize=8,
                     color="white" if sum(rgb) < 380 else "black")
        left += share
    bar.set(xlim=(0, 1), yticks=[], title="Main colours")
    bar.set_xticks([])

    histogram = figure.add_subplot(grid[1, 1])
    pixels = np.asarray(image)
    for channel, colour in enumerate(("red", "green", "blue")):
        counts, edges = np.histogram(pixels[..., channel], bins=64, range=(0, 255))
        histogram.plot(edges[:-1], counts / counts.sum(), color=colour, linewidth=1.3)
        histogram.fill_between(edges[:-1], counts / counts.sum(), color=colour, alpha=0.12)
    histogram.set(title="Colour histogram", xlabel="Pixel value", ylabel="Share of pixels", xlim=(0, 255))
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------------------
# Class grid
# ---------------------------------------------------------------------------

def plot_class_grid(crop: str, per_class: int, split: str, seed: int) -> plt.Figure:
    by_label: dict[str, list[Path]] = {}
    with MANIFEST.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["task"] == TASKS[crop] and (split == "all" or row["split"] == split):
                by_label.setdefault(row["label"], []).append(PROJECT_ROOT / row["path"])
    if not by_label:
        raise SystemExit(f"No {crop} images in {display_path(MANIFEST)} — run build_dataset_manifest.py first.")
    rng = random.Random(seed)
    labels = sorted(by_label)
    figure, axes = plt.subplots(len(labels), per_class, figsize=(1.9 * per_class, 1.9 * len(labels)), squeeze=False)
    for row, label in enumerate(labels):
        paths = rng.sample(by_label[label], min(per_class, len(by_label[label])))
        for column in range(per_class):
            axis = axes[row][column]
            axis.axis("off")
            if column < len(paths):
                with Image.open(paths[column]) as raw:
                    raw.draft("RGB", (256, 256))
                    picture = ImageOps.exif_transpose(raw).convert("RGB")
                picture.thumbnail((256, 256))
                axis.imshow(picture)
        axes[row][0].text(-0.08, 0.5, f"{label}\n({len(by_label[label])})", transform=axes[row][0].transAxes,
                          ha="right", va="center", fontsize=9)
    figure.suptitle(f"{crop}: {per_class} random images per class ({split} split; count in brackets)")
    figure.tight_layout(rect=(0.12, 0, 1, 0.97))
    return figure


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def save(figure: plt.Figure, output: Path, show: bool) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=130)
    print(f"Saved figure: {display_path(output)}")
    if show:
        plt.show()
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("image", help="Colour analysis of one image")
    one.add_argument("path", nargs="?")
    many = commands.add_parser("grid", help="Random sample grid per class")
    many.add_argument("--crop", choices=sorted(TASKS), default="wheat")
    many.add_argument("--per-class", type=int, default=6)
    many.add_argument("--split", choices=("train", "validation", "test", "all"), default="train")
    many.add_argument("--seed", type=int, default=42)
    for sub in (one, many):
        sub.add_argument("--output", type=Path)
        sub.add_argument("--show", action="store_true", help="Also open the figure in a window.")
    args = parser.parse_args()

    if args.command == "image":
        path = image_path_from_cli(args.path, "python3 src/tools/visualize.py image <image>")
        try:
            report, image = analyse(path)
        except (OSError, ValueError) as error:
            sys.exit(f"❌ Visualisation failed: {error}")
        print(format_report(path, report))
        save(plot_image_analysis(path, report, image), args.output or FIGURES_DIR / f"colours_{path.stem}.png", args.show)
    else:
        save(plot_class_grid(args.crop, args.per_class, args.split, args.seed),
             args.output or FIGURES_DIR / f"class_grid_{args.crop}.png", args.show)


if __name__ == "__main__":
    main()
