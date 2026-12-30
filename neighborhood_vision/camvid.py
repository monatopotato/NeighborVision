"""Inspect paired CamVid RGB frames and masks before training."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import re

import cv2
import numpy as np

from .overlay import letterbox_rgb


CLASS_NAMES = ("other", "tree", "car", "building", "road", "sign")
IGNORE_ID = 255
INPUT_SIZE = (256, 192)  # width, height
LOW_COVERAGE_FRAMES = 5

# Original CamVid RGB palette (label_colors.txt), grouped into project IDs.
TARGET_LABELS = {
    "tree": [(128, 128, 0)],
    "car": [(64, 0, 128), (64, 128, 192)],  # Car and SUVPickupTruck
    "building": [(128, 0, 0)],
    "road": [(128, 64, 128), (128, 0, 192)],  # Road and LaneMkgsDriv
    "sign": [(192, 128, 128)],  # SignSymbol
    "other": [
        (64, 128, 64), (192, 0, 128), (0, 128, 192), (0, 128, 64), (64, 0, 192),
        (192, 128, 64), (192, 192, 128), (64, 64, 128), (192, 0, 64), (128, 128, 64),
        (192, 0, 192), (128, 64, 64), (64, 192, 128), (64, 64, 0), (128, 128, 192),
        (0, 0, 192), (128, 128, 128), (0, 0, 64), (0, 64, 64), (192, 64, 128),
        (192, 128, 192), (64, 0, 64), (192, 192, 0), (64, 192, 0),
    ],
}

# The 1 Hz and 15 Hz footage of 16E5 share a recording and must stay together.
SPLIT_BY_RECORDING = {"16e5": "train", "01tp": "train", "06r0": "val", "05vd": "test"}
RECORDING_PREFIX = re.compile(r"^(?:seq|0*)(16e5|01tp|06r0|05vd)(?:_|$)")
SPLITS = ("train", "val", "test")
DISPLAY_BGR = np.array([
    (95, 95, 95), (80, 220, 85), (240, 145, 40),
    (200, 105, 205), (155, 110, 60), (45, 205, 255),
], dtype=np.uint8)


@dataclass(frozen=True)
class FramePair:
    frame_id: str
    recording: str
    split: str
    image: Path
    mask: Path


def index_frames(root: Path, *, masks: bool) -> dict[str, Path]:
    if not root.is_dir():
        raise ValueError(f"No directory at {root}")
    entries = {}
    valid_suffixes = {".png"} if masks else {".png", ".jpg", ".jpeg"}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in valid_suffixes:
            continue
        if path.name.startswith("."):
            continue
        frame_id = path.stem.lower()
        if masks:
            frame_id = frame_id.removesuffix("_l")
        if frame_id in entries:
            raise ValueError(f"Duplicate frame ID {frame_id!r} in {root}")
        entries[frame_id] = path.relative_to(root)
    if not entries:
        raise ValueError(f"No {'PNG masks' if masks else 'images'} found in {root}")
    return entries


def pair_frames(images_root: Path, masks_root: Path) -> list[FramePair]:
    images = index_frames(images_root, masks=False)
    masks = index_frames(masks_root, masks=True)
    missing_masks = sorted(images.keys() - masks.keys())
    missing_images = sorted(masks.keys() - images.keys())
    if missing_masks or missing_images:
        raise ValueError(
            f"Unmatched frames. Missing masks: {len(missing_masks)} {missing_masks[:5]}. "
            f"Missing images: {len(missing_images)} {missing_images[:5]}."
        )
    pairs = []
    for frame_id, image in images.items():
        match = RECORDING_PREFIX.match(frame_id)
        if match is None:
            raise ValueError(f"Unknown CamVid recording for {image}. Review its original filename.")
        recording = match[1]
        pairs.append(FramePair(frame_id, recording, SPLIT_BY_RECORDING[recording], image, masks[frame_id]))
    return pairs


def build_palette() -> np.ndarray:
    """Look up the class by packing R, G and B into a single integer."""
    palette = np.full(1 << 24, 254, dtype=np.uint8)  # 254 marks unknown RGB colors during inspection.
    palette[0] = IGNORE_ID  # Black is CamVid Void.
    for class_id, name in enumerate(CLASS_NAMES):
        for red, green, blue in TARGET_LABELS[name]:
            palette[(red << 16) | (green << 8) | blue] = class_id
    return palette


PALETTE = build_palette()


def read_pair(image_path: Path, mask_path: Path, *, flip: bool = False) -> tuple[np.ndarray, np.ndarray, int]:
    """Return an RGB uint8 image, a uint8 class map, and the source unknown-pixel count."""
    bgr = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    mask_bgr = cv2.imdecode(np.fromfile(mask_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or mask_bgr is None:
        raise ValueError(f"Could not decode {image_path} or {mask_path}")
    if bgr.shape != mask_bgr.shape:
        raise ValueError(f"Image and label dimensions differ for {image_path.name}")

    blue, green, red = (channel.astype(np.uint32) for channel in cv2.split(mask_bgr))
    ids = PALETTE[(red << 16) | (green << 8) | blue]
    unknown = ids == 254
    unknown_pixels = int(np.count_nonzero(unknown))
    ids[unknown] = IGNORE_ID

    width, height = INPUT_SIZE
    rgb, content = letterbox_rgb(bgr, INPUT_SIZE)
    target = np.full((height, width), IGNORE_ID, dtype=np.uint8)
    target[content.region] = cv2.resize(ids, (content.width, content.height), interpolation=cv2.INTER_NEAREST)
    if flip:
        rgb, target = cv2.flip(rgb, 1), cv2.flip(target, 1)
    return rgb, target, unknown_pixels


def contact_row(rgb: np.ndarray, target: np.ndarray, caption: str) -> np.ndarray:
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    mask = np.zeros_like(image)
    overlay = image.copy()
    known = target != IGNORE_ID
    mask[known] = DISPLAY_BGR[target[known]]
    queried = known & (target != 0)
    overlay[queried] = cv2.addWeighted(image, 0.55, mask, 0.45, 0)[queried]
    row = cv2.copyMakeBorder(np.hstack((image, mask, overlay)), 24, 4, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(row, caption, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(images_root: Path, masks_root: Path, output: Path) -> None:
    pairs = pair_frames(images_root, masks_root)
    grouped = {split: [pair for pair in pairs if pair.split == split] for split in SPLITS}
    for split, group in grouped.items():
        if not group:
            raise ValueError(f"No matched frames in {split}. Check that both archive folders are complete.")

    coverage_rows, previews, unknown_rows = [], [], []
    manifest_rows = {}
    for split, group in grouped.items():
        frames = np.zeros(256, dtype=np.int64)
        pixels = np.zeros(256, dtype=np.int64)
        manifest_rows[split] = []
        for index, pair in enumerate(group):
            rgb, target, unknown = read_pair(images_root / pair.image, masks_root / pair.mask)
            histogram = np.bincount(target.ravel(), minlength=256)
            if histogram[:len(CLASS_NAMES)].sum() == 0:
                raise ValueError(f"No trainable pixels remain after resizing {pair.frame_id}")
            pixels += histogram
            frames += histogram > 0
            manifest_rows[split].append(dict(
                frame_id=pair.frame_id, recording=pair.recording, split=split,
                image=pair.image.as_posix(), mask=pair.mask.as_posix(), unknown_rgb_pixels=unknown,
            ))
            if unknown:
                unknown_rows.append((pair.frame_id, unknown))
            if index in {len(group) // 4, 3 * len(group) // 4}:
                previews.append(contact_row(rgb, target, f"{split} {pair.frame_id} | image / class mask / overlay"))

        print(f"\n{split}: {len(group)} frames from {', '.join(sorted({p.recording for p in group}))}")
        for class_id in (*range(len(CLASS_NAMES)), IGNORE_ID):
            name = "ignore" if class_id == IGNORE_ID else CLASS_NAMES[class_id]
            low = 0 < class_id < len(CLASS_NAMES) and frames[class_id] < LOW_COVERAGE_FRAMES
            coverage_rows.append(dict(
                split=split, class_id=class_id, class_name=name,
                frames=int(frames[class_id]), pixels=int(pixels[class_id]), low_coverage=low,
            ))
            note = f"  [fewer than {LOW_COVERAGE_FRAMES} frames]" if low else ""
            print(f"  {name:8} {frames[class_id]:4} frames {pixels[class_id]:10,} pixels{note}")

    output.mkdir(parents=True, exist_ok=True)
    for split, rows in manifest_rows.items():
        write_csv(output / f"{split}.csv", rows)
    write_csv(output / "coverage.csv", coverage_rows)
    sheet = np.vstack(previews)
    ok, encoded = cv2.imencode(".png", sheet)
    if not ok:
        raise ValueError("Could not encode the CamVid contact sheet")
    encoded.tofile(output / "contact_sheet.png")
    if unknown_rows:
        first = ", ".join(f"{frame_id} ({count:,})" for frame_id, count in unknown_rows[:5])
        print(f"\nUnknown RGB colors mapped to ignore in {len(unknown_rows)} frames: {first}")
    print(f"\nWrote manifests, coverage, and contact sheet to {output.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path, help="Extracted 701_StillsRaw_full directory")
    parser.add_argument("--masks", required=True, type=Path, help="Extracted LabeledApproved_full directory")
    parser.add_argument("--output", type=Path, default=Path("artifacts/camvid"))
    args = parser.parse_args()
    try:
        prepare(args.images, args.masks, args.output)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"CamVid preparation failed: {error}\n")


if __name__ == "__main__":
    main()
