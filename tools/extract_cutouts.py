"""Cut objects out of an instance-segmentation dataset into RGBA PNGs for ``mon.data.augment.CutoutPool``.

Usage (from a mon checkout)::

    # COCO-style JSON (polygons or RLE), e.g. COCO, LVIS, or any exporter that writes COCO
    uv run python tools/extract_cutouts.py coco --images $DATASETS_DIR/coco/train2017 \\
        --annotations instances_train2017.json --classes person car --out $DATA_DIR/cutouts/coco

    # Cityscapes-style instance-ID maps (id = labelId * 1000 + instance), e.g. Cityscapes gtFine
    uv run python tools/extract_cutouts.py instance-ids --images leftImg8bit/train --instances gtFine/train \\
        --classes person rider car --out $DATA_DIR/cutouts/cityscapes

Each object becomes ``<out>/<class>/<image stem>_<k>.png``: RGB plus alpha (255 inside the mask,
0 outside), cropped to the mask's box (plus ``--pad`` transparent pixels). Load them with
``CutoutPool.from_folder(out, classes=[...])``. Classes are written under the names given to
``--classes`` (all classes when omitted), so map them to the target dataset's class ids when
building the pool.

Filters (they decide cutout quality more than anything else):

- ``--min-area`` and ``--min-height`` drop tiny objects, which paste as noise;
- truncated objects (touching the image border) are skipped unless ``--keep-truncated``, as half
  a person pasted mid-image teaches the wrong shape;
- COCO ``iscrowd`` regions are always skipped (they cover groups, not objects);
- ``--max-per-class`` caps each class, for balance or a quick try.

Masks of occluded objects cover only their visible part, so occluded objects come out with
holes; raise ``--min-area`` or look through the output and delete bad cutouts.

Use training images only; cutouts from validation or test images leak them into training.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from mon.data.io import read_image, write_image
from mon.data.zoo.cityscapes import CITYSCAPES_CLASSES

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


@dataclass
class Filters:
    min_area      : int = 1024
    min_height    : int = 32
    keep_truncated: bool = False
    pad           : int = 0
    max_per_class : int | None = None


# --- Masks ---

def rle_from_string(counts: str) -> list[int]:
    """Decode COCO's compressed RLE string into run lengths (pycocotools' ``rleFrString``)."""
    runs: list[int] = []
    p = 0
    while p < len(counts):
        x, k, more = 0, 0, True
        while more:
            c = ord(counts[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and c & 0x10:
                x |= -1 << (5 * k)
        if len(runs) > 2:
            x += runs[-2]
        runs.append(x)
    return runs


def decode_rle(runs: Sequence[int], height: int, width: int) -> np.ndarray:
    """Run lengths (background first, column-major) → ``H × W`` bool mask."""
    flat = np.zeros(height * width, dtype=bool)
    pos, value = 0, False
    for run in runs:
        if value:
            flat[pos:pos + run] = True
        pos += run
        value = not value
    return flat.reshape(width, height).T


def coco_mask(segmentation: object, height: int, width: int) -> np.ndarray:
    """A COCO ``segmentation`` (polygon list, uncompressed RLE, or compressed RLE) → ``H × W`` bool mask."""
    if isinstance(segmentation, list):
        mask = np.zeros((height, width), dtype=np.uint8)
        polys = [np.round(np.asarray(p, dtype=np.float64).reshape(-1, 2)).astype(np.int32)
                 for p in segmentation if len(p) >= 6]
        if polys:
            cv2.fillPoly(mask, polys, 1)
        return mask.astype(bool)
    if isinstance(segmentation, dict):
        counts = segmentation["counts"]
        h, w = segmentation.get("size", (height, width))
        runs = rle_from_string(counts) if isinstance(counts, str) else list(counts)
        return decode_rle(runs, int(h), int(w))
    raise ValueError(f"unknown segmentation type {type(segmentation).__name__}")


# --- Cutting ---

def cutout(image: torch.Tensor, mask: np.ndarray, filters: Filters) -> torch.Tensor | None:
    """RGBA crop of ``image`` (``[3, H, W]`` uint8) under ``mask``, or ``None`` if a filter rejects it."""
    if int(mask.sum()) < filters.min_area:
        return None
    rows, cols = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
    y1, y2, x1, x2 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    H, W = mask.shape
    if y2 - y1 < filters.min_height:
        return None
    if not filters.keep_truncated and (x1 == 0 or y1 == 0 or x2 == W or y2 == H):
        return None
    p = filters.pad
    y1, y2, x1, x2 = max(0, y1 - p), min(H, y2 + p), max(0, x1 - p), min(W, x2 + p)
    rgb   = image[:3, y1:y2, x1:x2]
    alpha = torch.from_numpy(mask[y1:y2, x1:x2].astype(np.uint8) * 255)[None]
    return torch.cat([rgb, alpha])


def _save(rgba: torch.Tensor, out: Path, name: str, stem: str, k: int, overwrite: bool) -> bool:
    path = out / name / f"{stem}_{k}.png"
    if path.exists() and not overwrite:
        return False
    write_image(rgba, path)
    return True


# --- COCO ---

def extract_coco(
    images     : Path,
    annotations: Path,
    out        : Path,
    classes    : Sequence[str] | None,
    filters    : Filters,
    overwrite  : bool = False,
) -> Counter[str]:
    """Write cutouts for every annotation of ``classes`` (all if ``None``) in a COCO JSON file."""
    data = json.loads(annotations.read_text())
    names = {c["id"]: c["name"] for c in data["categories"]}
    if classes is not None:
        unknown = set(classes) - set(names.values())
        if unknown:
            raise SystemExit(
                f"classes not in {annotations.name}: {sorted(unknown)}; available: {sorted(names.values())}",
            )
    wanted = set(classes) if classes is not None else set(names.values())
    by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in data["annotations"]:
        if not ann.get("iscrowd", 0) and names.get(ann["category_id"]) in wanted:
            by_image.setdefault(ann["image_id"], []).append(ann)
    counts: Counter[str] = Counter()
    for info in data["images"]:
        anns = by_image.get(info["id"])
        if not anns:
            continue
        path = images / info["file_name"]
        if not path.exists():
            print(f"missing image, skipped: {path}", file=sys.stderr)
            continue
        image = read_image(path).as_subclass(torch.Tensor)
        H, W = image.shape[1:]
        for ann in anns:
            name = names[ann["category_id"]]
            if filters.max_per_class is not None and counts[name] >= filters.max_per_class:
                continue
            mask = coco_mask(ann["segmentation"], H, W)
            rgba = cutout(image, mask, filters)
            stem = Path(info["file_name"]).stem
            if rgba is not None and _save(rgba, out, name, stem, int(ann["id"]), overwrite):
                counts[name] += 1
    return counts


# --- Instance-ID maps ---

def _pairs(images: Path, instances: Path, image_suffix: str, instance_suffix: str) -> Iterator[tuple[Path, Path]]:
    for inst in sorted(instances.rglob(f"*{instance_suffix}")):
        stem = inst.name[: -len(instance_suffix)]
        rel  = inst.parent.relative_to(instances)
        img  = images / rel / f"{stem}{image_suffix}"
        if img.exists():
            yield img, inst
        else:
            print(f"no image for {inst}, skipped", file=sys.stderr)


def parse_classes(specs: Iterable[str]) -> dict[str, int]:
    """``name=labelId`` pairs; a bare name takes its Cityscapes ``labelId``."""
    out: dict[str, int] = {}
    for spec in specs:
        name, _, value = spec.partition("=")
        if value:
            out[name] = int(value)
        else:
            try:
                source = CITYSCAPES_CLASSES[name].source_id
            except KeyError:
                raise SystemExit(f"unknown Cityscapes class {name!r}; give it as {name}=<labelId>") from None
            assert source is not None
            out[name] = source
    return out


def extract_instance_ids(
    images         : Path,
    instances      : Path,
    out            : Path,
    classes        : dict[str, int],
    filters        : Filters,
    image_suffix   : str = "_leftImg8bit.png",
    instance_suffix: str = "_gtFine_instanceIds.png",
    overwrite      : bool = False,
) -> Counter[str]:
    """Write cutouts from instance-ID maps (``id // 1000`` is the class id; ids < 1000 are crowd regions)."""
    by_id  = {v: k for k, v in classes.items()}
    counts: Counter[str] = Counter()
    for img_path, inst_path in _pairs(images, instances, image_suffix, instance_suffix):
        ids = read_image(inst_path, mode="unchanged").as_subclass(torch.Tensor)[0].to(torch.int64).numpy()
        image = None
        stem  = img_path.name[: -len(image_suffix)] if img_path.name.endswith(image_suffix) else img_path.stem
        for value in np.unique(ids):
            name = by_id.get(int(value) // 1000) if value >= 1000 else None
            if name is None or (filters.max_per_class is not None and counts[name] >= filters.max_per_class):
                continue
            if image is None:
                image = read_image(img_path).as_subclass(torch.Tensor)
            rgba = cutout(image, ids == value, filters)
            if rgba is not None and _save(rgba, out, name, stem, int(value) % 1000, overwrite):
                counts[name] += 1
    return counts


# --- CLI ---

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub    = parser.add_subparsers(dest="mode", required=True)
    coco   = sub.add_parser("coco", help="COCO-style JSON with polygon or RLE masks")
    coco.add_argument("--images", type=Path, required=True, help="folder that file_name entries are relative to")
    coco.add_argument("--annotations", type=Path, required=True, help="COCO instances JSON")
    ids    = sub.add_parser("instance-ids", help="Cityscapes-style instance-ID maps")
    ids.add_argument("--images", type=Path, required=True, help="image folder (subfolders mirrored by --instances)")
    ids.add_argument("--instances", type=Path, required=True, help="instance-ID map folder")
    ids.add_argument("--image-suffix", default="_leftImg8bit.png")
    ids.add_argument("--instance-suffix", default="_gtFine_instanceIds.png")
    for p in (coco, ids):
        p.add_argument("--out", type=Path, required=True, help="output folder (<out>/<class>/*.png)")
        p.add_argument("--classes", nargs="+", default=None,
                       help="class names (instance-ids: also name=labelId); default: all (coco only)")
        p.add_argument("--min-area", type=int, default=1024, help="minimum mask pixels (default 1024)")
        p.add_argument("--min-height", type=int, default=32, help="minimum mask height in pixels (default 32)")
        p.add_argument("--keep-truncated", action="store_true", help="keep objects touching the image border")
        p.add_argument("--pad", type=int, default=0, help="transparent margin around each crop, pixels")
        p.add_argument("--max-per-class", type=int, default=None, help="stop a class after this many cutouts")
        p.add_argument("--overwrite", action="store_true", help="replace existing cutouts")
    args = parser.parse_args(argv)
    filters = Filters(args.min_area, args.min_height, args.keep_truncated, args.pad, args.max_per_class)
    if args.mode == "coco":
        counts = extract_coco(args.images, args.annotations, args.out, args.classes, filters, args.overwrite)
    else:
        if not args.classes:
            parser.error("instance-ids needs --classes")
        counts = extract_instance_ids(
            args.images, args.instances, args.out, parse_classes(args.classes), filters,
            args.image_suffix, args.instance_suffix, args.overwrite,
        )
    for name, n in sorted(counts.items()):
        print(f"{name:20s} {n}")
    print(f"{sum(counts.values())} cutouts in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
