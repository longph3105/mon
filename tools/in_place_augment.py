"""Write an in-place augmented copy of a stationary-camera detection dataset (Otgonbold et al., CVPRW 2024).

Usage (from a mon checkout)::

    # The paper's FishEye8K "3X": up to 3 objects per class pasted into each image of an 8.5% subset
    uv run python tools/in_place_augment.py fisheye8k --fraction 0.085 --n 3 --out $DATA_DIR/runs/fisheye8k_3x

    # Per class (its "Assembled" idea), and UA-DETRAC with the area outside the traffic blurred
    uv run python tools/in_place_augment.py fisheye8k --per-class Bus=3 Bike=10 --out <folder>
    uv run python tools/in_place_augment.py ua_detrac --fraction 0.085 --n 10 --blur-roi --out <folder>

Writes ``<out>/<split>/images/`` and ``<out>/<split>/labels/`` (YOLO), so the dataset's own class loads it:
``FishEye8K("train", root=<out>)``. ``--n 0`` writes the subset without pasting (the paper's baseline).
The same ``--seed`` and ``--fraction`` choose the same images, whatever the other options.

With ``--fraction``, images are drawn at random from every camera group, and objects come only from the
drawn images, as if nothing else were labeled (``--bank-all`` takes them from the whole split). The paper
does not say how it chose its subset. See ``help(mon.data.augment.in_place)`` for the method.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from mon.data.augment.in_place import (
    BlurOutsideROI, GroupFn, InPlaceBank, InPlaceCopyPaste, fisheye8k_group, ua_detrac_group,
)
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.labels import write_yolo

GROUPS: dict[str, GroupFn] = {"fisheye8k": fisheye8k_group, "ua_detrac": ua_detrac_group}


def subset(stems: Sequence[str], group: GroupFn, fraction: float, seed: int) -> list[int]:
    """Random indices: ``fraction`` of every group, at least one each."""
    if not 0 < fraction <= 1:
        raise SystemExit(f"--fraction must be in (0, 1], got {fraction}")
    generator = torch.Generator().manual_seed(seed)
    by_group: dict[str, list[int]] = {}
    for i, stem in enumerate(stems):
        by_group.setdefault(group(stem), []).append(i)
    out: list[int] = []
    for _, members in sorted(by_group.items()):
        n = max(1, round(fraction * len(members)))
        out += [members[k] for k in torch.randperm(len(members), generator=generator)[:n].tolist()]
    return sorted(out)


def parse_counts(specs: Sequence[str], names: dict[str, int]) -> dict[int, int]:
    """``["Bus=3"]`` → ``{class id: 3}``."""
    out: dict[int, int] = {}
    for spec in specs:
        name, _, n = spec.partition("=")
        if name not in names or not n.isdigit():
            raise SystemExit(f"bad --per-class {spec!r}; use <class>=<count> with a class of {list(names)}")
        out[names[name]] = int(n)
    return out


def augment(
    dataset : Any,
    group   : GroupFn,
    out     : Path,
    n       : int | dict[int, int],
    *,
    fraction: float = 1.0,
    bank_all: bool = False,
    blur_roi: bool = False,
    seed    : int = 0,
    quality : int = 95,
) -> tuple[int, int, int]:
    """Write the augmented split; returns the numbers of images, original boxes, and written boxes."""
    folder = out / dataset.split.value
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty")
    chosen = subset([stem for stem, _ in dataset.items()], group, fraction, seed)
    bank   = InPlaceBank(dataset, group, indices=None if bank_all else chosen)
    paste  = InPlaceCopyPaste(bank, n, generator=torch.Generator().manual_seed(seed))
    blur   = BlurOutsideROI(bank) if blur_roi else None
    before = after = 0
    for i in chosen:
        sample  = dataset[i]
        before += len(sample["labels"])
        sample  = paste(sample)
        if blur is not None:
            sample = blur(sample)
        after  += len(sample["labels"])
        meta    = sample["meta"]
        suffix  = meta.paths["image"].suffix
        write_image(sample["image"], folder / "images" / f"{meta.stem}{suffix}",
                    quality=quality if suffix.lower() in (".jpg", ".jpeg") else None)
        write_yolo(folder / "labels" / f"{meta.stem}.txt", sample["boxes"], sample["labels"])
    return len(chosen), before, after


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", choices=sorted(GROUPS))
    parser.add_argument("--out", type=Path, required=True, help="new dataset root")
    parser.add_argument("--root", type=Path, default=None, help="source dataset root (default: the registered one)")
    parser.add_argument("--split", default="train", help="split to augment (default: train)")
    count = parser.add_mutually_exclusive_group()
    count.add_argument("--n", type=int, default=3, help="most objects to paste per class and image (default: 3)")
    count.add_argument("--per-class", nargs="+", metavar="CLASS=N", help="counts per class; others get none")
    parser.add_argument("--fraction", type=float, default=1.0, help="share of the images to use (the paper: 0.085)")
    parser.add_argument("--bank-all", action="store_true", help="take objects from the whole split, not the subset")
    parser.add_argument("--blur-roi", action="store_true", help="blur outside the hull of each camera's boxes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality (default: 95)")
    args = parser.parse_args(argv)

    dataset = DATASETS.build(args.dataset, args.split, root=args.root)
    n = parse_counts(args.per_class, {c.name: c.id for c in dataset.classes}) if args.per_class else args.n
    images, before, after = augment(
        dataset, GROUPS[args.dataset], args.out, n, fraction=args.fraction, bank_all=args.bank_all,
        blur_roi=args.blur_roi, seed=args.seed, quality=args.quality,
    )
    print(f"{images} images, {before} -> {after} boxes in {args.out / args.split}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
