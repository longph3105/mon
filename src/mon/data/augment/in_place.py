"""In-place copy-paste for stationary cameras: paste objects from other frames where the same camera saw them.

Random placement puts road users where they never are, at viewing angles the camera never sees.
With a fixed camera there is a simple fix (Otgonbold et al.): take labeled objects from *other frames
of the same camera* and paste them at their *original position*, wherever they overlap nothing.
Place, size, perspective, and lens distortion are then right by construction, which makes it a
good fit for fisheye traffic cameras. It raises the number of objects per image, not the number
of images, and balances classes when the count is set per class.

    ================  ==============================================================================
    Part              Role
    ================  ==============================================================================
    InPlaceBank       Index of every labeled object by camera group and class. YOLO datasets are
                      indexed from their label files; pixels are read only when pasted.
    InPlaceCopyPaste  The transform: up to ``n_per_class`` objects per class, without overlap.
    BlurOutsideROI    Blurs what lies outside the polygon around all labeled boxes of a camera, for
                      datasets with unlabeled parked vehicles beside the road (UA-DETRAC).
    ================  ==============================================================================

A *group* is the set of frames that may exchange objects: the same camera at the same time of day,
so daylight cars don't land in night frames. A function from ``meta.stem`` to a group name defines
it; ``fisheye8k_group`` and ``ua_detrac_group`` are ready-made.

Usage::

    from mon.data.augment import InPlaceBank, InPlaceCopyPaste, fisheye8k_group
    from mon.data.zoo.fisheye8k import FishEye8K

    bank  = InPlaceBank(FishEye8K("train"), fisheye8k_group)       # no transform on this one
    train = FishEye8K("train", transform=v2.Compose([
        InPlaceCopyPaste(bank, n_per_class=3),                     # first: needs original pixels
        v2.Resize((1280, 1280)),
        v2.RandomHorizontalFlip(),
    ]))

- **Paper settings:** ``n_per_class`` of 3, 10, and 20 are its 3X, 10X, and 20X. Its "Assembled" set
  uses the best level per class, i.e. a mapping: ``n_per_class={1: 10}`` pastes only bikes. On
  FishEye8K, 3X had the best mAP@.5:.95 of the fixed levels, 10X the best mAP@.5, and 20X was worse
  than no augmentation, so start low.
- **Order:** put it before every geometric transform. Positions are those of the stored image; a
  changed size raises, but a flip can't be detected.
- **Speed:** every source frame is decoded once per call, so 10 or 20 objects per class cost many
  image reads. For those, write the augmented set once with ``tools/in_place_augment.py`` (what the
  paper trains on); the transform draws new objects each epoch instead.
- **Few labels:** to simulate a small labeled set, restrict the bank to the same images
  (``indices=``), or objects from the other images leak in.

Choices where the paper gives no detail (no official code was found):

- Classes take turns, in a random order, so a frequent class can't fill the image before a rare one
  gets its share.
- Overlap is tested between boxes, against both original and pasted ones; ``max_overlap`` relaxes it.
- The region of interest is the convex hull of the boxes; the blur is Gaussian, ``sigma`` in pixels.
- Boxes are rounded to whole pixels when pasted.

The paper copies whole boxes, so background comes along. Samples with instance ``masks`` paste only
the object instead, and ``blend`` can feather or color-match the patch (``HistogramMatch``), in the
direction of Pham et al.'s balanced variant, which uses SAM 2 masks and color transfer.

References:
    - Otgonbold et al., "Simple In-place Data Augmentation for Surveillance Object Detection", CVPRW 2024.
      https://doi.org/10.1109/CVPRW63382.2024.00716
"""

__all__ = [
    "BlurOutsideROI",
    "GroupFn",
    "InPlaceBank",
    "InPlaceCopyPaste",
    "fisheye8k_group",
    "ua_detrac_group",
]

import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F

from mon.core.size import Size
from mon.data.augment._common import chance, to_unit
from mon.data.augment.blending import Blend
from mon.data.augment.copy_paste import CopyPaste
from mon.data.augment.placement import OriginalPlacement
from mon.data.augment.sources import ObjectList, PasteObject
from mon.data.dataset import FolderDataset
from mon.data.io import read_image
from mon.data.labels import read_yolo
from mon.data.structures import SampleMeta

type GroupFn = Callable[[str], str]
"""Maps a sample's ``meta.stem`` to its group: frames of one camera (and time of day) that may share objects."""

_FISHEYE8K = re.compile(r"(camera\d+)_([AMEN])(?:_|$)")
_UA_DETRAC = re.compile(r"(.+)_img\d+$")


# --- Groups ---

def fisheye8k_group(stem: str) -> str:
    """Camera plus day or night for FishEye8K stems (``camera<id>_<A|M|E|N>_<frame>``).

    Morning, afternoon, and evening count as day, as the paper separates only day and night.

    Examples:
        >>> fisheye8k_group("camera3_A_12"), fisheye8k_group("camera3_N_7")
        ('camera3_day', 'camera3_night')
    """
    match = _FISHEYE8K.search(stem)
    if match is None:
        raise ValueError(f"not a FishEye8K stem (camera<id>_<A|M|E|N>_<frame>): {stem!r}")
    return f"{match[1]}_{'night' if match[2] == 'N' else 'day'}"


def ua_detrac_group(stem: str) -> str:
    """The sequence of a UA-DETRAC stem (``<seq>_img<NNNNN>``): one camera at one time of day.

    Examples:
        >>> ua_detrac_group("MVI_20011_img00001")
        'MVI_20011'
    """
    match = _UA_DETRAC.match(stem)
    if match is None:
        raise ValueError(f"not a UA-DETRAC stem (<seq>_img<NNNNN>): {stem!r}")
    return match[1]


# --- Bank ---

@dataclass(frozen=True, eq=False)
class _Entries:
    """The objects of one class in one group."""

    frames: torch.Tensor  # [N] dataset index
    rows  : torch.Tensor  # [N] row among the frame's boxes
    boxes : torch.Tensor  # [N, 4] XYXY, normalized by the frame size


class InPlaceBank:
    """Labeled objects of a detection dataset, indexed by camera group and class.

    Args:
        dataset: A mon dataset, or anything with ``len`` and indexing that returns sample dicts with
            ``image``, ``boxes``, ``labels``, ``meta``, and optionally ``masks``. It must not have a
            ``transform``: positions and pixels must be those of the stored images.
            A ``FolderDataset`` with YOLO labels is indexed without decoding images; any other
            dataset is read through once.
        group: Maps ``meta.stem`` to a group name; see ``fisheye8k_group``.
        indices: Use only these samples as sources (all if ``None``).

    Raises:
        ValueError: If the dataset has a transform, or no labeled object.
    """

    def __init__(self, dataset: Any, group: GroupFn, *, indices: Iterable[int] | None = None) -> None:
        if getattr(dataset, "transform", None) is not None:
            raise ValueError("the bank's dataset must have no transform (use a second instance for training)")
        self.dataset = dataset
        self.group   = group
        self._yolo   = _yolo_key(dataset)
        self._items  = dataset.items() if self._yolo is not None else None
        self._index: dict[str, int] = {}  # stem -> dataset index
        found: dict[str, dict[int, list[tuple[int, int, list[float]]]]] = {}
        for i in sorted(set(range(len(dataset)) if indices is None else indices)):
            stem, boxes, labels = self._read_labels(i)
            self._index[stem] = i
            classes = found.setdefault(group(stem), {})
            for row, (box, label) in enumerate(zip(boxes.tolist(), labels, strict=True)):
                classes.setdefault(label, []).append((i, row, box))
        self._entries: dict[str, dict[int, _Entries]] = {
            name: {
                label: _Entries(
                    torch.tensor([o[0] for o in objs]),
                    torch.tensor([o[1] for o in objs]),
                    torch.tensor([o[2] for o in objs], dtype=torch.float64),
                )
                for label, objs in sorted(classes.items())
            }
            for name, classes in found.items()
        }
        if not len(self):
            raise ValueError("no labeled object in the dataset")

    # --- Reading ---

    def _read_labels(self, index: int) -> tuple[str, torch.Tensor, list[int]]:
        """Stem, normalized ``[N, 4]`` XYXY boxes, and labels of one frame."""
        if self._items is not None and self._yolo is not None:
            stem, paths = self._items[index]
            path = paths.get(self._yolo)
            if path is None:
                return stem, torch.zeros(0, 4, dtype=torch.float64), []
            target = read_yolo(path, Size(1, 1))
            boxes, labels = target["boxes"], target["labels"]
        else:
            sample = self.dataset[index]
            stem, boxes, labels = sample["meta"].stem, sample["boxes"], sample["labels"]
        h, w = boxes.canvas_size
        xyxy = F.convert_bounding_box_format(boxes, new_format=tv_tensors.BoundingBoxFormat.XYXY)
        norm = xyxy.as_subclass(torch.Tensor).double() / torch.tensor([w, h, w, h], dtype=torch.float64)
        return stem, norm.clamp(0, 1), [int(v) for v in labels]

    def _read_pixels(self, index: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        """A frame's image, and its instance masks if it has them."""
        if self._items is not None:
            path = self._items[index][1][next(iter(self.dataset.modalities))]
            return read_image(path).as_subclass(torch.Tensor), None
        sample = self.dataset[index]
        masks  = sample.get("masks")
        return (sample["image"].as_subclass(torch.Tensor),
                None if masks is None else masks.as_subclass(torch.Tensor) != 0)

    # --- Queries ---

    @property
    def groups(self) -> list[str]:
        """Group names."""
        return sorted(self._entries)

    def counts(self, group: str | None = None) -> dict[int, int]:
        """Objects per class, in one group or overall.

        Use it to set ``n_per_class`` for imbalanced data.
        """
        out: dict[int, int] = {}
        for name in self._entries if group is None else [group]:
            for label, entries in self._entries.get(name, {}).items():
                out[label] = out.get(label, 0) + len(entries.frames)
        return dict(sorted(out.items()))

    def candidates(self, stem: str) -> dict[int, _Entries]:
        """Objects that may be pasted into frame ``stem``, by class: its group's, without its own."""
        out: dict[int, _Entries] = {}
        for label, e in self._entries.get(self.group(stem), {}).items():
            keep = e.frames != self._index.get(stem, -1)
            if bool(keep.any()):
                out[label] = _Entries(e.frames[keep], e.rows[keep], e.boxes[keep])
        return out

    def hull(self, group: str) -> torch.Tensor | None:
        """Convex hull of all labeled boxes of a group: ``[K, 2]`` normalized ``(x, y)`` corners, or ``None``."""
        entries = self._entries.get(group)
        if not entries:
            return None
        b       = torch.cat([e.boxes for e in entries.values()])
        corners = torch.cat([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]]).float().numpy()
        return torch.from_numpy(cv2.convexHull(corners).reshape(-1, 2))

    def __len__(self) -> int:
        return sum(self.counts().values())

    def __repr__(self) -> str:
        return f"{type(self).__name__}(objects={len(self)}, groups={len(self._entries)}, classes={self.counts()})"


def _yolo_key(dataset: Any) -> str | None:
    """The YOLO modality of a dataset whose labels can be read without its images, else ``None``."""
    if not isinstance(dataset, FolderDataset) or type(dataset).postprocess is not FolderDataset.postprocess:
        return None  # postprocess may remap labels, so samples must be read in full
    if next(iter(dataset.modalities.values())).kind != "image":
        return None
    return next((k for k, m in dataset.modalities.items() if m.kind == "yolo"), None)


# --- Transform ---

def _pixel_boxes(boxes: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Normalized XYXY boxes as whole pixels of an ``h × w`` image."""
    return (boxes * torch.tensor([w, h, w, h], dtype=torch.float64)).round()


def _overlaps(boxes: torch.Tensor, box: torch.Tensor, limit: float) -> torch.Tensor:
    """Which ``[N, 4]`` boxes share more than ``limit`` of the smaller box's area with ``box``."""
    lo, hi  = torch.maximum(boxes[:, :2], box[:2]), torch.minimum(boxes[:, 2:], box[2:])
    inter   = (hi - lo).clamp_min(0).prod(dim=1)
    smaller = torch.minimum((boxes[:, 2:] - boxes[:, :2]).prod(dim=1), (box[2:] - box[:2]).prod())
    return inter > limit * smaller


class InPlaceCopyPaste(torch.nn.Module):
    """Paste objects from other frames of the same camera at their original positions, without overlap.

    For a sample of group ``g``, classes take turns: each draws a random object of its class from
    ``g``'s other frames that overlaps nothing already in the image, until it has ``n_per_class``
    objects or no candidate fits. Crowded frames therefore get fewer. Samples whose group is not in
    the bank come back unchanged.

    Args:
        bank: The objects (``InPlaceBank``).
        n_per_class: Most objects to paste per class: one number for all classes, or a mapping from
            class id (classes not in it get none).
        p: Probability of augmenting a sample.
        max_overlap: Largest allowed intersection with any other box, as a share of the smaller of the
            two (``0.0``, the paper's rule, allows none).
        min_size: Skip objects narrower or shorter than this many pixels.
        blend: How patches mix with the image; ``AlphaBlend`` (the paper's plain paste) if ``None``.
        generator: RNG; ``None`` uses torch's global one.
        **copy_paste: Other ``CopyPaste`` arguments for updating annotations (``semantic_key``,
            ``masks``, the sample keys, ...).

    Raises:
        ValueError: For invalid arguments; at call time, if the image no longer has its stored size.
        TypeError: At call time, if the sample has no ``SampleMeta`` under ``meta``.

    Examples:
        The paper's 3X, then a class-balanced version that adds only rare classes::

            InPlaceCopyPaste(bank, 3)
            InPlaceCopyPaste(bank, {0: 5, 3: 10, 4: 5})     # Bus, Pedestrian, Truck

        Softer seams and matched colors::

            InPlaceCopyPaste(bank, 3, blend=HistogramMatch(GaussianBlend(1.0), strength=0.5))
    """

    def __init__(
        self,
        bank        : InPlaceBank,
        n_per_class : int | Mapping[int, int] = 3,
        *,
        p           : float = 1.0,
        max_overlap : float = 0.0,
        min_size    : int = 2,
        blend       : Blend | None = None,
        generator   : torch.Generator | None = None,
        **copy_paste: Any,
    ) -> None:
        super().__init__()
        counts = n_per_class.values() if isinstance(n_per_class, Mapping) else [n_per_class]
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in counts):
            raise ValueError(f"n_per_class must hold ints >= 0, got {n_per_class!r}")
        if not 0 <= p <= 1:
            raise ValueError(f"p must be in [0, 1], got {p}")
        if not 0 <= max_overlap <= 1:
            raise ValueError(f"max_overlap must be in [0, 1], got {max_overlap}")
        if min_size < 1:
            raise ValueError(f"min_size must be >= 1, got {min_size}")
        for banned in ("source", "placement", "n_objects", "object_transform", "max_tries", "avoid_existing"):
            if banned in copy_paste:
                raise TypeError(f"{banned!r} is set by InPlaceCopyPaste")
        self.bank        = bank
        self.n_per_class = dict(n_per_class) if isinstance(n_per_class, Mapping) else n_per_class
        self.p           = p
        self.max_overlap = max_overlap
        self.min_size    = min_size
        self.generator   = generator
        placeholder      = ObjectList([PasteObject(torch.zeros(1, 1, 1), torch.ones(1, 1))])
        self.copy_paste  = CopyPaste(  # the overlap rule is applied in _select
            placeholder, OriginalPlacement(), blend, max_tries=1, min_size=min_size, generator=generator, **copy_paste,
        )

    def forward(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        """Augment one sample dict; returns a new dict."""
        if not chance(self.p, self.generator):
            return dict(sample)
        cp   = self.copy_paste
        h, w = sample[cp.image_key].shape[-2:]
        meta = _stored_meta(sample, h, w)
        chosen = self._select(meta.stem, sample.get(cp.boxes_key), h, w)
        if not chosen:
            return dict(sample)
        return cp.paste(sample, ObjectList(self._load(chosen, h, w), replace=False), len(chosen))

    def _select(
        self, stem: str, existing: tv_tensors.BoundingBoxes | None, h: int, w: int,
    ) -> list[tuple[int, int, int, torch.Tensor, torch.Tensor]]:
        """Choose objects: ``(frame, row, label, normalized box, pixel box)`` for each."""
        pools: dict[int, tuple[_Entries, torch.Tensor, torch.Tensor]] = {}  # label -> entries, pixel boxes, usable
        for label, e in self.bank.candidates(stem).items():
            px = _pixel_boxes(e.boxes, h, w)
            pools[label] = (e, px, ((px[:, 2:] - px[:, :2]) >= self.min_size).all(dim=1))

        def occupy(box: torch.Tensor) -> None:
            for _, px, usable in pools.values():
                usable &= ~_overlaps(px, box, self.max_overlap)

        if existing is not None:
            xyxy = F.convert_bounding_box_format(existing, new_format=tv_tensors.BoundingBoxFormat.XYXY)
            for box in xyxy.as_subclass(torch.Tensor).double():
                occupy(box)

        left = {label: self.n_per_class.get(label, 0) if isinstance(self.n_per_class, dict) else self.n_per_class
                for label in pools}
        labels = list(pools)
        chosen: list[tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
        while labels:
            for k in torch.randperm(len(labels), generator=self.generator).tolist():
                label = labels[k]
                e, px, usable = pools[label]
                free = usable.nonzero().flatten()
                if left[label] < 1 or not len(free):
                    left[label] = 0
                    continue
                j = int(free[int(torch.randint(len(free), (), generator=self.generator))])
                left[label] -= 1
                usable[j] = False
                occupy(px[j])
                chosen.append((int(e.frames[j]), int(e.rows[j]), label, e.boxes[j], px[j]))
            labels = [label for label in labels if left[label] > 0]
        return chosen

    def _load(
        self, chosen: list[tuple[int, int, int, torch.Tensor, torch.Tensor]], h: int, w: int,
    ) -> list[PasteObject]:
        """Cut the chosen objects out of their frames, decoding each frame once."""
        out: list[PasteObject] = []
        by_frame: dict[int, list[tuple[int, int, torch.Tensor, torch.Tensor]]] = {}
        for frame, row, label, norm, px in chosen:
            by_frame.setdefault(frame, []).append((row, label, norm, px))
        for frame, objects in by_frame.items():
            image, masks = self.bank._read_pixels(frame)
            fh, fw = image.shape[-2:]
            for row, label, norm, px in objects:
                x1, y1, x2, y2 = (int(v) for v in _pixel_boxes(norm[None], fh, fw)[0])
                x2, y2 = max(x2, x1 + 1), max(y2, y1 + 1)  # frames smaller than the canvas
                pixels = to_unit(image[:, y1:y2, x1:x2])
                alpha  = torch.ones(pixels.shape[1:]) if masks is None else masks[row, y1:y2, x1:x2].float()
                ox1, oy1, ox2, oy2 = px.tolist()
                out.append(PasteObject(pixels, alpha, label, (ox1 / w, oy1 / h, ox2 / w, oy2 / h)))
        return out

    def extra_repr(self) -> str:
        return f"bank={self.bank!r}, n_per_class={self.n_per_class}, p={self.p}, max_overlap={self.max_overlap}"


def _stored_meta(sample: Mapping[str, Any], h: int, w: int) -> SampleMeta:
    """The sample's metadata, after checking that its image still has the stored size."""
    meta = sample.get("meta")
    if not isinstance(meta, SampleMeta):
        raise TypeError("sample['meta'] must be a SampleMeta (its stem gives the camera group)")
    if meta.orig_size is not None and tuple(meta.orig_size) != (h, w):
        raise ValueError(f"image is {h}x{w} but was stored as {meta.orig_size}: run this before geometric transforms")
    return meta


# --- Region of interest ---

class BlurOutsideROI(torch.nn.Module):
    """Blur everything outside the convex hull of all labeled boxes of the sample's camera group.

    UA-DETRAC labels only vehicles in traffic, not those parked beside the road, which a detector is
    then punished for finding. Blurring the area where the camera never has a label hides them. Most
    of the paper's gain on UA-DETRAC comes from this step, but its blurred models are scored on
    blurred validation images, so those scores don't compare with results on the original ones.

    Boxes are not changed: no labeled object of the bank's dataset lies outside its hull. Run it
    before geometric transforms. For validation, build a bank from the validation set, and note that
    this uses its labels to choose the region.

    Args:
        bank: Gives each group's hull (``InPlaceBank.hull``). Samples of other groups are unchanged.
        sigma: Gaussian standard deviation in pixels (the paper gives none).
        margin: Grow the region by this many pixels.
        image_key: Sample key of the image.
    """

    def __init__(self, bank: InPlaceBank, *, sigma: float = 10.0, margin: int = 0, image_key: str = "image") -> None:
        super().__init__()
        if not (math.isfinite(sigma) and sigma > 0):
            raise ValueError(f"sigma must be > 0, got {sigma}")
        if margin < 0:
            raise ValueError(f"margin must be >= 0, got {margin}")
        self.bank      = bank
        self.sigma     = sigma
        self.margin    = margin
        self.image_key = image_key
        self._hulls    = {group: bank.hull(group) for group in bank.groups}

    def roi(self, group: str, size: Size) -> torch.Tensor | None:
        """``[H, W]`` bool mask of a group's region, or ``None`` if it has no labeled object."""
        hull = self._hulls.get(group)
        if hull is None:
            return None
        pts  = np.round(hull.numpy() * np.array([size.width, size.height], dtype=np.float32)).astype(np.int32)
        mask = np.zeros(size.hw, dtype=np.uint8)
        cv2.fillConvexPoly(mask, pts, 1)
        if self.margin:
            k    = 2 * self.margin + 1
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.uint8)
        return torch.from_numpy(mask).bool()

    def forward(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        """Blur one sample's image; returns a new dict."""
        out   = dict(sample)
        image = sample[self.image_key]
        h, w  = image.shape[-2:]
        mask  = self.roi(self.bank.group(_stored_meta(sample, h, w).stem), Size(h, w))
        if mask is None:
            return out
        pixels  = image.as_subclass(torch.Tensor)
        blurred = cv2.GaussianBlur(pixels.permute(1, 2, 0).contiguous().numpy(), (0, 0), self.sigma)
        soft    = torch.from_numpy(blurred.reshape(h, w, -1)).permute(2, 0, 1)
        out[self.image_key] = tv_tensors.wrap(torch.where(mask, pixels, soft), like=image)
        return out

    def extra_repr(self) -> str:
        return f"groups={len(self._hulls)}, sigma={self.sigma}, margin={self.margin}"
