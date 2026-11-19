"""Build a clean, reproducible manifest from Krishi Saarthi source images.

The script never moves, deletes, or modifies source images.  It records raw
image metadata, validates readability, finds byte-identical duplicates, and
creates deterministic train/validation/test assignments from unique images.

Near-duplicates (the same photo re-encoded, resized, or saved with a different
EXIF rotation flag) are detected with a 256-bit difference hash of the raw
pixels.  All copies of one photo are kept in the same split, only one copy is
used for modelling, and copies that disagree on the label are excluded.

Paths in the CSV outputs are relative to the repository root so the manifest
works on every team member's machine.

Only labelled raw images are eligible for modelling:
* wheat: all currently supplied images, re-split independently of their
  supplied train/valid/test directories because those directories leak images;
* chickpea: FUSARIUM-22/dataset_raw (not the pre-augmented directory);
* soybean: labelled Raw_SoyNet_Data/Camera Clicks images.  The unlabelled
  Mobile Click directory is deliberately excluded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASETS_DIR = PROJECT_ROOT / "datasets"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "data"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLIT_NAMES = ("train", "validation", "test")
DHASH_SIZE = 16  # 16 x 16 comparisons = 256-bit perceptual hash


@dataclass(frozen=True)
class ImageRecord:
    """One candidate source image and the task label it can support."""

    path: str
    crop: str
    task: str
    label: str
    source_dataset: str
    source_split: str


def relative_path(path: Path) -> str:
    """Store paths relative to the repository root (portable across machines)."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:  # datasets kept outside the repository
        return resolved.as_posix()


def absolute_path(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def canonical_wheat_label(name: str) -> str:
    """Map naming differences across supplied wheat folders to one label."""
    cleaned = re.sub(r"_(?:test|valid)$", "", name.strip().lower())
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned.replace("blast_test", "blast")


def wheat_records(datasets_dir: Path) -> Iterable[ImageRecord]:
    root = datasets_dir / "wheat" / "data"
    for supplied_split in ("train", "valid", "test"):
        split_dir = root / supplied_split
        if not split_dir.is_dir():
            continue
        for class_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            label = canonical_wheat_label(class_dir.name)
            for path in sorted(class_dir.iterdir()):
                if is_image(path):
                    yield ImageRecord(
                        relative_path(path), "wheat", "wheat_condition", label,
                        "wheat", supplied_split,
                    )


CHICKPEA_LABELS = {
    "1(HR)": "severity_1_highly_resistant",
    "3(R)": "severity_3_resistant",
    "5(MR)": "severity_5_moderately_resistant",
    "7(S)": "severity_7_susceptible",
    "9(HS)": "severity_9_highly_susceptible",
}


def chickpea_records(datasets_dir: Path) -> Iterable[ImageRecord]:
    root = datasets_dir / "chickpea" / "FUSARIUM-22" / "dataset_raw"
    for directory_name, label in CHICKPEA_LABELS.items():
        class_dir = root / directory_name
        for path in sorted(class_dir.iterdir()) if class_dir.is_dir() else []:
            if is_image(path):
                yield ImageRecord(
                    relative_path(path), "chickpea", "chickpea_fusarium_severity", label,
                    "FUSARIUM-22_raw", "raw",
                )


def soybean_records(datasets_dir: Path) -> Iterable[ImageRecord]:
    root = (
        datasets_dir / "soyabean"
        / "SoyNet Indian Soybean Image dataset with quality images captured from the agriculture field ( healthy and disease Images)"
        / "SoyNet" / "Raw_SoyNet_Data" / "Camera Clicks"
    )
    labels = {"Disease_Pic": "diseased", "Healthy Pic": "healthy"}
    for directory_name, label in labels.items():
        class_dir = root / directory_name
        for path in sorted(class_dir.iterdir()) if class_dir.is_dir() else []:
            if is_image(path):
                yield ImageRecord(
                    relative_path(path), "soybean", "soybean_health", label,
                    "SoyNet_raw_camera", "raw",
                )


def difference_hash(image: Image.Image) -> str:
    """256-bit dHash of the raw (non EXIF-rotated) pixels, as hex.

    Copies of one photo that differ only by JPEG re-encoding, resizing, or an
    EXIF orientation flag produce the same hash.
    """
    image.draft("L", (DHASH_SIZE * 4, DHASH_SIZE * 4))  # fast JPEG decode
    pixels = np.asarray(
        image.convert("L").resize((DHASH_SIZE + 1, DHASH_SIZE), Image.Resampling.BILINEAR),
        dtype=np.int16,
    )
    return np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes().hex()


def sha256_and_verify(record: ImageRecord) -> tuple[ImageRecord, str | None, str | None, str | None]:
    """Return (record, SHA-256 digest, perceptual hash, readable-image error)."""
    path = absolute_path(record.path)
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            perceptual = difference_hash(image)
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        return record, digest, perceptual, None
    except (OSError, UnidentifiedImageError, ValueError) as error:
        return record, None, None, f"{type(error).__name__}: {error}"


def split_groups(
    groups: list[tuple[str, list[ImageRecord]]], seed: int,
    ratios: tuple[float, float, float],
) -> dict[str, str]:
    """Deterministically split photo groups, stratified by task/label.

    Splitting whole groups guarantees no photo appears in two splits.
    """
    by_label: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for digest, records in groups:
        sample = records[0]
        by_label[(sample.crop, sample.task, sample.label)].append(digest)

    assignments: dict[str, str] = {}
    for key, hashes in sorted(by_label.items()):
        rng = random.Random(f"{seed}:{'|'.join(key)}")
        rng.shuffle(hashes)
        count = len(hashes)
        validation_count = round(count * ratios[1])
        test_count = round(count * ratios[2])
        # Keep a training image for every class that has data.
        while validation_count + test_count >= count and (validation_count or test_count):
            if test_count >= validation_count and test_count:
                test_count -= 1
            else:
                validation_count -= 1
        for index, digest in enumerate(hashes):
            assignments[digest] = (
                "validation" if index < validation_count else
                "test" if index < validation_count + test_count else "train"
            )
    return assignments


def write_csv(path: Path, rows: Iterable[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_manifest(datasets_dir: Path, output_dir: Path, seed: int) -> dict[str, object]:
    candidates = list(wheat_records(datasets_dir))
    candidates.extend(chickpea_records(datasets_dir))
    candidates.extend(soybean_records(datasets_dir))
    if not candidates:
        raise FileNotFoundError(f"No supported source images found under {datasets_dir}")

    with ThreadPoolExecutor() as executor:
        inspected = list(executor.map(sha256_and_verify, candidates))

    invalid = []
    hash_groups: dict[str, list[ImageRecord]] = defaultdict(list)
    perceptual_of: dict[str, str] = {}
    for record, digest, perceptual, error in inspected:
        if error:
            invalid.append({"path": record.path, "error": error})
        elif digest:
            hash_groups[digest].append(record)
            perceptual_of[digest] = perceptual or digest

    # Near-duplicate groups: every exact-duplicate group that shares a perceptual
    # hash is the same photo.  The group id is the smallest SHA-256 in it.
    by_perceptual: dict[str, list[str]] = defaultdict(list)
    for digest in sorted(hash_groups):
        by_perceptual[perceptual_of[digest]].append(digest)
    group_of = {digest: digests[0] for digests in by_perceptual.values() for digest in digests}
    photo_groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for digest, records in hash_groups.items():
        photo_groups[group_of[digest]].extend(records)

    conflicting = []
    valid_groups: list[tuple[str, list[ImageRecord]]] = []
    for group_id, records in sorted(photo_groups.items()):
        labels = {(r.crop, r.task, r.label) for r in records}
        if len(labels) != 1:
            conflicting.append(group_id)
        else:
            valid_groups.append((group_id, records))

    assignments = split_groups(valid_groups, seed, (0.70, 0.15, 0.15))
    output_dir.mkdir(parents=True, exist_ok=True)

    sha_of = {record.path: digest for digest, records in hash_groups.items() for record in records}
    all_rows = []
    clean_rows = []
    for group_id, records in sorted(photo_groups.items()):
        conflict = group_id in conflicting
        for index, record in enumerate(sorted(records, key=lambda row: row.path)):
            digest = sha_of[record.path]
            row = asdict(record) | {
                "sha256": digest,
                "near_duplicate_group": group_id,
                "duplicate_group_size": str(len(hash_groups[digest])),
                "near_duplicate_group_size": str(len(records)),
                "is_canonical": str(index == 0 and not conflict).lower(),
                "split": assignments.get(group_id, "excluded_label_conflict"),
            }
            all_rows.append(row)
            if index == 0 and not conflict:
                clean_rows.append(row)

    fields = ["path", "crop", "task", "label", "source_dataset", "source_split", "sha256",
              "near_duplicate_group", "duplicate_group_size", "near_duplicate_group_size", "is_canonical", "split"]
    conflict_rows = []
    for group_id in conflicting:
        for record in sorted(photo_groups[group_id], key=lambda row: row.path):
            digest = sha_of[record.path]
            conflict_rows.append({
                "near_duplicate_group": group_id, "sha256": digest, "path": record.path,
                "crop": record.crop, "task": record.task, "label": record.label,
                "conflict_type": "exact_copy" if len({(r.label) for r in hash_groups[digest]}) > 1 else "near_duplicate",
            })

    write_csv(output_dir / "source_manifest.csv", all_rows, fields)
    write_csv(output_dir / "clean_split_manifest.csv", clean_rows, fields)
    write_csv(output_dir / "invalid_images.csv", invalid, ["path", "error"])
    write_csv(
        output_dir / "label_conflicts.csv", conflict_rows,
        ["near_duplicate_group", "sha256", "path", "crop", "task", "label", "conflict_type"],
    )

    counts = Counter()
    split_counts = Counter()
    for row in clean_rows:
        counts[f"{row['crop']}::{row['task']}::{row['label']}"] += 1
        split_counts[f"{row['crop']}::{row['task']}::{row['label']}::{row['split']}"] += 1
    duplicate_copies = sum(len(records) - 1 for records in hash_groups.values() if len(records) > 1)
    near_duplicate_copies = sum(len(records) - 1 for records in photo_groups.values()) - duplicate_copies
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "split_ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "scope": {
            "included": ["wheat supplied images (re-split)", "chickpea raw", "soybean raw camera clicks"],
            "excluded": ["chickpea pre-augmented", "soybean preprocessed", "soybean unlabelled mobile clicks"],
        },
        "candidate_images": len(candidates),
        "valid_images": sum(len(records) for records in hash_groups.values()),
        "unique_exact_images": len(hash_groups),
        "duplicate_file_copies": duplicate_copies,
        "unique_photos_after_near_duplicate_grouping": len(photo_groups),
        "near_duplicate_copies": near_duplicate_copies,
        "invalid_images": invalid,
        "label_conflict_group_count": len(conflicting),
        "label_conflict_image_count": len(conflict_rows),
        "canonical_images_for_training": len(clean_rows),
        "class_counts": dict(sorted(counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
    }
    (output_dir / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_manifest(args.datasets_dir.resolve(), args.output_dir.resolve(), args.seed)
    print("Dataset manifest created successfully")
    print(f"Canonical training candidates: {report['canonical_images_for_training']}")
    print(f"Exact duplicate copies excluded: {report['duplicate_file_copies']}")
    print(f"Near-duplicate copies excluded: {report['near_duplicate_copies']}")
    print(f"Images excluded for label conflicts: {report['label_conflict_image_count']}")
    print(f"Report: {(args.output_dir / 'quality_report.json').resolve()}")


if __name__ == "__main__":
    main()
