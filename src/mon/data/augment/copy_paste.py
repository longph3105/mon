"""Copy-paste transforms: paste objects into a sample and update its boxes, labels, and masks.

``CopyPaste`` is the main transform: it draws objects from a source (``mon.data.augment.sources``),
places them (``placement``), blends them in (``blending``), and fixes the annotations: pasted
objects are appended, and objects they cover lose those pixels, get a tighter box, or are
dropped when nothing of them stays visible. ``MultiClassCopyPaste`` runs several (one per
class, each with its own source, sizes, and counts), and ``BatchCopyPaste`` pastes between the
samples of a batch, as in the paper.

Samples follow mon's layout (``rules/data.md``, Samples). Keys that ``CopyPaste`` reads and
writes:

    ============  ====================================================================================
    Key           Meaning
    ============  ====================================================================================
    ``image``     ``tv_tensors.Image`` ``[C, H, W]`` (``C`` 1 or 3); ``uint8``, ``uint16``, or float in
                  ``[0, 1]`` (put ``Normalize`` after ``CopyPaste``). Written in its own dtype.
    ``boxes``     ``tv_tensors.BoundingBoxes`` ``[N, 4]``, any format; created when missing. Returned in
                  the input's format.
    ``labels``    ``[N]`` class ids, aligned with ``boxes``; created when missing.
    ``masks``     Optional instance masks ``tv_tensors.Mask`` ``[N, H, W]`` aligned with ``boxes``.
                  With them, occlusion is exact per pixel; without, a box only learns what share of
                  it is covered.
    semantic      Optional class-ID map (``semantic_key``, e.g. ``"mask"``): pasted pixels get
                  ``semantic_ids[label]`` (default: the label itself).
    instance      Optional instance-ID map (``instance_key``; 0 is background): each pasted object
                  gets the next free id.
    others        ``scores``, ``difficult``, ``iscrowd`` (``extra_keys``) stay aligned with ``boxes``;
                  pasted objects get ``1.0``, ``0``, and ``0``. ``meta`` and other keys pass through.
    ============  ====================================================================================

Where it goes in a pipeline: after geometric transforms that set the final size (crop, resize),
so pasted objects keep their sharpness and size, and before ``Normalize``, photometric
transforms (so pasted and original pixels get the same color jitter), and
``SanitizeBoundingBoxes``::

    v2.Compose([
        v2.RandomResizedCrop(640, scale=(0.5, 1.0)),
        v2.RandomHorizontalFlip(),
        CopyPaste(pool, PixelPlacement(height=(40, 160), y=(0.5, 1.0)), GaussianBlend(1.0)),
        ApplyTo(["image"], v2.ColorJitter(0.2, 0.2)),
        v2.SanitizeBoundingBoxes(),
    ])

Examples:
    Paste three white squares into a black image:

    >>> pool = ObjectList([PasteObject(torch.ones(3, 8, 8), torch.ones(8, 8), label=1)])
    >>> cp = CopyPaste(pool, PixelPlacement(), n_objects=3, max_overlap=0.0, generator=torch.Generator().manual_seed(0))
    >>> out = cp({"image": tv_tensors.Image(torch.zeros(3, 64, 64, dtype=torch.uint8))})
    >>> out["labels"].tolist(), out["boxes"].shape, int(out["image"].max())
    ([1, 1, 1], torch.Size([3, 4]), 255)

References:
    - Ghiasi et al., "Simple Copy-Paste is a Strong Data Augmentation Method for Instance
      Segmentation", CVPR 2021. https://arxiv.org/abs/2012.07177
    - Dwibedi et al., "Cut, Paste and Learn: Surprisingly Easy Synthesis for Instance Detection",
      ICCV 2017. https://arxiv.org/abs/1708.01642
    - Dvornik et al., "Modeling Visual Context is Key to Augmenting Object Detection Datasets",
      ECCV 2018 (context-aware placement). https://arxiv.org/abs/1807.07428
"""

__all__ = [
    "BatchCopyPaste",
    "CopyPaste",
    "MultiClassCopyPaste",
]

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F

from mon.core.size import Size
from mon.data.augment._common import (
    Box, RangeLike, as_range, chance, from_unit, mask_bbox, masks_to_boxes, overlap_fraction, randint, to_unit,
)
from mon.data.augment.blending import AlphaBlend, Blend
from mon.data.augment.placement import OriginalPlacement, PixelPlacement, Placement
from mon.data.augment.sources import ObjectList, ObjectTransform, PasteObject, PasteSource, extract_objects
from mon.data.loader import collate

_XYXY = tv_tensors.BoundingBoxFormat.XYXY

_DEFAULT_EXTRA: dict[str, float] = {"scores": 1.0, "difficult": 0, "iscrowd": 0}


@dataclass
class _Pasted:
    mask : torch.Tensor  # [H, W] bool, visible labeled pixels (shrinks as later objects cover it)
    label: int
    area : int           # labeled pixels before clipping and occlusion


def _as_count(value: int | Sequence[int], name: str) -> tuple[int, int]:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an int or a (low, high) pair of ints")
    pair = (value, value) if isinstance(value, int) else tuple(value)
    if len(pair) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in pair):
        raise TypeError(f"{name} must be an int or a (low, high) pair of ints, got {value!r}")
    lo, hi = pair
    if lo < 0 or lo > hi:
        raise ValueError(f"{name} must satisfy 0 <= low <= high, got {value!r}")
    return lo, hi


class CopyPaste(torch.nn.Module):
    """Paste objects into a sample's image and update its annotations.

    Each call (with probability ``p``) draws a count from ``n_objects`` and, for each object, up to
    ``max_tries`` times: draws an object from ``source``, applies ``object_transform``, asks
    ``placement`` for a box, and checks ``min_size`` and ``max_overlap``. An accepted object is
    resized to the box, clipped to the image, blended in, and labeled where its alpha is
    ``>= mask_threshold``. Later objects cover earlier ones, and pasted ones cover the original
    objects.

    Annotations afterwards:

    - **Pasted objects** are appended (after the original ones) with tight boxes around their
      visible pixels.
    - **Original objects with masks** lose the covered pixels; their box shrinks to what is left.
    - **Original objects without masks** keep their box; the covered share of the box is used for
      ``min_visible``.
    - An object is **dropped** when fewer than ``min_area`` of its pixels, or less than
      ``min_visible`` of its area, stays visible. With the defaults (``1`` and ``0.0``), only fully
      covered objects go, as in the paper. A higher ``min_visible`` also drops partly visible
      objects, whose pixels then stay in the image unlabeled.

    Args:
        source: Where objects come from: ``CutoutPool``, ``DatasetSource``, ``ObjectList``, or any
            object with ``draw(generator)``.
        placement: Box for each object: ``PixelPlacement`` (default: own size, anywhere),
            ``BEVPlacement``, ``OriginalPlacement``, or any callable with that signature.
        blend: How pixels mix: ``AlphaBlend`` (default), ``GaussianBlend``, ``PoissonBlend``,
            ``HistogramMatch``.
        n_objects: Objects per call, an int or an inclusive ``(low, high)`` range.
        p: Probability of augmenting a sample at all.
        object_transform: A v2 transform on ``{"image": Image, "alpha": Mask}`` applied to each
            drawn object before placement, e.g. ``v2.Compose([v2.RandomHorizontalFlip(),
            v2.RandomRotation(10)])`` (see ``PasteObject.transformed``).
        max_tries: Attempts per object before giving up on it (placement can reject draws, e.g. a
            ``BEVPlacement`` point outside the view).
        max_overlap: Largest share of a new box that may lie under any one earlier pasted box
            (``1.0`` allows anything; ``0.0`` forbids touching boxes).
        avoid_existing: Apply ``max_overlap`` to the original boxes too, so pasted objects don't
            hide the real ones.
        min_size: Reject boxes shorter or narrower than this many pixels.
        mask_threshold: Alpha at or above which a pixel belongs to the object.
        min_visible: Drop objects with less than this share of their pixels visible (``[0, 1]``).
        min_area: Drop objects with fewer visible pixels.
        masks: Write instance masks: ``None`` (only if the sample has them), ``True`` (always;
            original objects without masks get their visible box as a mask), or ``False``.
        semantic_key: Key of a class-ID map to update, or ``None``.
        semantic_ids: Label to semantic-map value; labels not in it are written as they are.
        instance_key: Key of an instance-ID map to update (0 is background), or ``None``.
        image_key, boxes_key, labels_key, masks_key: Sample keys.
        extra_keys: Per-object keys to keep aligned with ``boxes``, with the value pasted objects
            get (default ``scores`` 1.0, ``difficult`` 0, ``iscrowd`` 0).
        generator: RNG for every draw. ``None`` uses torch's global RNG, which ``seed_everything``
            and ``create_dataloader`` seed per worker; pass a ``torch.Generator`` only for
            stand-alone reproducible calls.

    Raises:
        TypeError: At call time, if the image is not a ``tv_tensors.Image`` or the boxes are not
            ``tv_tensors.BoundingBoxes``.
        ValueError: For invalid arguments, or annotations that don't line up.

    Examples:
        Pedestrians from a cutout pool, 2–6 per image, 60–200 px tall, feathered edges::

            pool = CutoutPool.from_folder("cutouts", classes=["person"])
            cp   = CopyPaste(pool, PixelPlacement(height=(60, 200), y=(0.45, 1.0), relative=False),
                             GaussianBlend(sigma=(0.5, 1.5)), n_objects=(2, 6), max_overlap=0.3)

        The paper's method across images of a dataset with instance masks::

            cp = CopyPaste(DatasetSource(train_set), PixelPlacement(scale=(0.5, 1.5)), n_objects=(1, 10))
    """

    def __init__(
        self,
        source          : PasteSource,
        placement       : Placement | None = None,
        blend           : Blend | None = None,
        *,
        n_objects       : int | Sequence[int] = (1, 3),
        p               : float = 1.0,
        object_transform: ObjectTransform | None = None,
        max_tries       : int = 10,
        max_overlap     : float = 1.0,
        avoid_existing  : bool = False,
        min_size        : int = 2,
        mask_threshold  : float = 0.5,
        min_visible     : float = 0.0,
        min_area        : int = 1,
        masks           : bool | None = None,
        semantic_key    : str | None = None,
        semantic_ids    : Mapping[int, int] | None = None,
        instance_key    : str | None = None,
        image_key       : str = "image",
        boxes_key       : str = "boxes",
        labels_key      : str = "labels",
        masks_key       : str = "masks",
        extra_keys      : Mapping[str, float] | None = None,
        generator       : torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if not callable(getattr(source, "draw", None)):
            raise TypeError(f"source must have a draw(generator) method, got {type(source).__name__}")
        if not 0 <= p <= 1:
            raise ValueError(f"p must be in [0, 1], got {p}")
        if max_tries < 1:
            raise ValueError(f"max_tries must be >= 1, got {max_tries}")
        if not 0 <= max_overlap <= 1:
            raise ValueError(f"max_overlap must be in [0, 1], got {max_overlap}")
        if not 0 < mask_threshold <= 1:
            raise ValueError(f"mask_threshold must be in (0, 1], got {mask_threshold}")
        if not 0 <= min_visible <= 1:
            raise ValueError(f"min_visible must be in [0, 1], got {min_visible}")
        if min_size < 1 or min_area < 0:
            raise ValueError("min_size must be >= 1 and min_area >= 0")
        self.source           = source
        self.placement        = placement if placement is not None else PixelPlacement()
        self.blend            = blend if blend is not None else AlphaBlend()
        self.n_objects        = _as_count(n_objects, "n_objects")
        self.p                = p
        self.object_transform = object_transform
        self.max_tries        = max_tries
        self.max_overlap      = max_overlap
        self.avoid_existing   = avoid_existing
        self.min_size         = min_size
        self.mask_threshold   = mask_threshold
        self.min_visible      = min_visible
        self.min_area         = min_area
        self.masks            = masks
        self.semantic_key     = semantic_key
        self.semantic_ids     = dict(semantic_ids or {})
        self.instance_key     = instance_key
        self.image_key        = image_key
        self.boxes_key        = boxes_key
        self.labels_key       = labels_key
        self.masks_key        = masks_key
        self.extra_keys       = dict(_DEFAULT_EXTRA if extra_keys is None else extra_keys)
        self.generator        = generator

    # --- Entry points ---

    def forward(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        """Augment one sample dict; returns a new dict (the input is not changed)."""
        if not isinstance(sample, Mapping):
            raise TypeError(f"CopyPaste expects a dict sample, got {type(sample).__name__}")
        if not chance(self.p, self.generator):
            return dict(sample)
        return self.paste(sample, self.source, randint(*self.n_objects, self.generator))

    def paste(self, sample: Mapping[str, Any], source: PasteSource, n: int) -> dict[str, Any]:
        """Paste up to ``n`` objects from ``source`` (ignoring ``p``, ``n_objects``, and ``self.source``).

        The lower-level entry point: ``BatchCopyPaste`` uses it to paste a chosen set of objects.
        """
        image = sample.get(self.image_key)
        if not isinstance(image, tv_tensors.Image) or image.ndim != 3:
            raise TypeError(f"sample[{self.image_key!r}] must be a [C, H, W] tv_tensors.Image, got "
                            f"{type(image).__name__}")
        C, H, W = image.shape
        canvas  = to_unit(image.as_subclass(torch.Tensor))
        size    = Size(H, W)

        # Original annotations
        boxes_in = sample.get(self.boxes_key)
        if boxes_in is not None and not isinstance(boxes_in, tv_tensors.BoundingBoxes):
            raise TypeError(f"sample[{self.boxes_key!r}] must be tv_tensors.BoundingBoxes")
        fmt   = boxes_in.format if boxes_in is not None else _XYXY
        boxes = (F.convert_bounding_box_format(boxes_in, new_format=_XYXY).as_subclass(torch.Tensor).float()
                 if boxes_in is not None else torch.zeros(0, 4))
        N = boxes.shape[0]
        if self.labels_key in sample:
            labels = torch.as_tensor(sample[self.labels_key]).reshape(-1)
            if labels.shape[0] != N:
                raise ValueError(f"{self.labels_key!r} has {labels.shape[0]} entries for {N} boxes")
        elif N:
            raise ValueError(f"sample has {N} boxes but no {self.labels_key!r}")
        else:
            labels = torch.zeros(0, dtype=torch.int64)
        masks_in = sample.get(self.masks_key)
        masks: torch.Tensor | None = None
        if masks_in is not None:
            masks = masks_in.as_subclass(torch.Tensor) != 0
            if masks.ndim != 3 or masks.shape[0] != N or masks.shape[1:] != (H, W):
                raise ValueError(f"{self.masks_key!r} must be [N={N}, {H}, {W}], got {tuple(masks.shape)}")
            masks = masks.clone()
        masks_before = None if masks is None else masks.sum(dim=(1, 2))
        semantic = self._map(sample, self.semantic_key, H, W)
        instance = self._map(sample, self.instance_key, H, W)
        next_id  = int(instance.max()) + 1 if instance is not None and instance.numel() else 1

        # Paste
        coverage = torch.zeros(H, W, dtype=torch.bool)
        pasted: list[_Pasted] = []
        pasted_boxes: list[Box] = []
        existing: list[Box] = [(b[0], b[1], b[2], b[3]) for b in boxes.tolist()] if self.avoid_existing else []
        for _ in range(n):
            result = self._paste_one(canvas, size, source, pasted_boxes + existing)
            if result is None:
                continue
            obj_mask, label, area, placed = result
            pasted_boxes.append(placed)
            coverage |= obj_mask
            if masks is not None:
                masks &= ~obj_mask
            for p in pasted:
                p.mask &= ~obj_mask
            pasted.append(_Pasted(obj_mask, label, area))
            if semantic is not None:
                semantic[:, obj_mask] = self.semantic_ids.get(label, label)
            if instance is not None:
                instance[:, obj_mask] = next_id
                next_id += 1
        if not pasted:
            return dict(sample)

        # Original objects: drop the covered ones, shrink masked boxes
        keep: list[int] = []
        kept_boxes: list[torch.Tensor] = []
        for i in range(N):
            if masks is not None and masks_before is not None and int(masks_before[i]) > 0:
                after = int(masks[i].sum())
                if after < self.min_area or after / int(masks_before[i]) < self.min_visible:
                    continue
                kept = boxes[i] if after == int(masks_before[i]) else masks_to_boxes(masks[i][None])[0]
            else:
                visible, area = self._box_visibility(boxes[i], coverage)
                if area > 0 and (visible * area < max(self.min_area, 1e-9) or visible < self.min_visible):
                    continue
                kept = boxes[i]
            keep.append(i)
            kept_boxes.append(kept)

        # Pasted objects
        new_boxes: list[torch.Tensor] = []
        new_labels: list[int] = []
        new_masks: list[torch.Tensor] = []
        for p in pasted:
            after = int(p.mask.sum())
            if after < max(self.min_area, 1) or after / max(p.area, 1) < self.min_visible:
                continue
            bbox = mask_bbox(p.mask)
            assert bbox is not None
            new_boxes.append(torch.tensor(bbox, dtype=torch.float32))
            new_labels.append(p.label)
            new_masks.append(p.mask)

        out = dict(sample)
        out[self.image_key] = tv_tensors.Image(from_unit(canvas, image.dtype))
        all_boxes = torch.stack(kept_boxes + new_boxes) if kept_boxes or new_boxes else torch.zeros(0, 4)
        xyxy = tv_tensors.BoundingBoxes(all_boxes, format=_XYXY, canvas_size=(H, W))
        out[self.boxes_key] = F.convert_bounding_box_format(xyxy, new_format=fmt) if fmt != _XYXY else xyxy
        keep_t = torch.tensor(keep, dtype=torch.long)
        out[self.labels_key] = torch.cat([labels[keep_t], torch.tensor(new_labels, dtype=labels.dtype)])
        write_masks = self.masks if self.masks is not None else masks_in is not None
        if write_masks:
            if masks is not None:
                old = masks[keep_t]
            else:
                old = torch.zeros(len(keep), H, W, dtype=torch.bool)
                for row, i in enumerate(keep):
                    x1, y1, x2, y2 = self._int_box(boxes[i], H, W)
                    old[row, y1:y2, x1:x2] = True
                old &= ~coverage
            stacked = torch.cat([old, torch.stack(new_masks) if new_masks else old[:0]])
            dtype   = masks_in.dtype if masks_in is not None else torch.bool
            out[self.masks_key] = tv_tensors.Mask(stacked.to(dtype))
        for key, fill in self.extra_keys.items():
            if key in sample:
                out[key] = self._extend(sample[key], key, N, keep_t, len(new_labels), fill)
        for map_key, value in ((self.semantic_key, semantic), (self.instance_key, instance)):
            if map_key is not None and value is not None:
                orig = sample[map_key]
                data = value.reshape(orig.shape).to(orig.dtype)
                out[map_key] = tv_tensors.wrap(data, like=orig) if isinstance(orig, tv_tensors.TVTensor) else data
        return out

    # --- Steps ---

    def _paste_one(
        self,
        canvas: torch.Tensor,
        size  : Size,
        source: PasteSource,
        avoid : list[Box],
    ) -> tuple[torch.Tensor, int, int, Box] | None:
        """Draw, place, and blend one object; return its labeled mask, label, full area, and box."""
        C, H, W = canvas.shape
        g = self.generator
        for _ in range(self.max_tries):
            obj = source.draw(g)
            if self.object_transform is not None:
                try:
                    obj = obj.transformed(self.object_transform)
                except ValueError:  # transform left nothing visible
                    continue
            box = self.placement(obj, size, g)
            if box is None:
                continue
            x0, y0 = round(box[0]), round(box[1])
            w, h   = round(box[2]) - x0, round(box[3]) - y0
            if w < self.min_size or h < self.min_size:
                continue
            ibox: Box = (float(x0), float(y0), float(x0 + w), float(y0 + h))
            if avoid and self.max_overlap < 1 and overlap_fraction(ibox, avoid) > self.max_overlap:
                continue
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            patch = F.resize(obj.image, [h, w], antialias=True).clamp_(0, 1)
            alpha = F.resize(obj.alpha[None], [h, w], antialias=True)[0].clamp_(0, 1)
            area  = int((alpha >= self.mask_threshold).sum())
            patch = patch[:, cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
            alpha = alpha[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
            label_mask = alpha >= self.mask_threshold
            if not bool(label_mask.any()):
                continue
            patch = _match_channels(patch, C)
            self.blend(canvas, patch, alpha, cy0, cx0, g)
            full = torch.zeros(H, W, dtype=torch.bool)
            full[cy0:cy1, cx0:cx1] = label_mask
            return full, obj.label, area, ibox
        return None

    @staticmethod
    def _int_box(box: torch.Tensor, H: int, W: int) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = box.tolist()
        return max(0, round(x1)), max(0, round(y1)), min(W, round(x2)), min(H, round(y2))

    def _box_visibility(self, box: torch.Tensor, coverage: torch.Tensor) -> tuple[float, int]:
        """Share of a box's pixels not covered by pasted objects, and the box's pixel area."""
        x1, y1, x2, y2 = self._int_box(box, *coverage.shape)
        if x2 <= x1 or y2 <= y1:
            return 1.0, 0
        region = coverage[y1:y2, x1:x2]
        return 1.0 - float(region.float().mean()), int(region.numel())

    @staticmethod
    def _map(sample: Mapping[str, Any], key: str | None, H: int, W: int) -> torch.Tensor | None:
        """A ``[K, H, W]`` working copy of a semantic or instance map, or ``None``."""
        if key is None or key not in sample:
            return None
        value = torch.as_tensor(sample[key].as_subclass(torch.Tensor) if isinstance(sample[key], torch.Tensor)
                                else sample[key])
        if value.shape[-2:] != (H, W) or value.ndim not in (2, 3):
            raise ValueError(f"sample[{key!r}] must be [H, W] or [K, H, W] with H, W = {H}, {W}; "
                             f"got {tuple(value.shape)}")
        out: torch.Tensor = value.reshape(-1, H, W).to(torch.int64).clone()
        return out

    @staticmethod
    def _extend(value: Any, key: str, n: int, keep: torch.Tensor, added: int, fill: float) -> Any:
        if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == n:
            pad = torch.full((added, *value.shape[1:]), fill, dtype=value.dtype)
            return torch.cat([value.as_subclass(torch.Tensor)[keep], pad])
        if isinstance(value, list) and len(value) == n:
            return [value[i] for i in keep.tolist()] + [type(value[0])(fill) if value else fill] * added
        raise ValueError(f"sample[{key!r}] must have one entry per box ({n})")

    def extra_repr(self) -> str:
        return (f"source={self.source!r}, placement={self.placement!r}, blend={self.blend!r}, "
                f"n_objects={self.n_objects}, p={self.p}, max_overlap={self.max_overlap}, "
                f"min_visible={self.min_visible}")


def _match_channels(patch: torch.Tensor, channels: int) -> torch.Tensor:
    """Convert a 1- or 3-channel patch to the canvas's channel count (gray by BT.601 luma)."""
    if patch.shape[0] == channels:
        return patch
    if channels == 1 and patch.shape[0] == 3:
        gray: torch.Tensor = F.rgb_to_grayscale(patch)
        return gray
    if channels == 3 and patch.shape[0] == 1:
        return patch.expand(3, -1, -1)
    raise ValueError(f"cannot paste a {patch.shape[0]}-channel object into a {channels}-channel image")


class MultiClassCopyPaste(torch.nn.Module):
    """Run several ``CopyPaste`` transforms on one sample, e.g. one per class with its own settings.

    Each class keeps its own source, sizes (people 1.5–1.9 m, cars 1.4–1.8 m), counts, and
    blend; objects pasted by a later transform cover earlier ones, so ``shuffle`` mixes the
    occlusion order.

    Args:
        transforms: The ``CopyPaste`` transforms, or a mapping from a name (e.g. a class name, for
            readability and ``repr``) to each.
        shuffle: Run them in a random order on each call.
        p: Probability of augmenting a sample at all (each transform also has its own ``p``).
        generator: RNG for ``p`` and the order; the transforms use their own.

    Examples:
        Cars and people through the same camera::

            cam = Camera.from_pose(1000, 1000, 960, 540, height=1.5, pitch=2)
            mc  = MultiClassCopyPaste({
                "person": CopyPaste(people, BEVPlacement(cam, x=(-8, 8), y=(5, 40), height=(1.5, 1.9))),
                "car"   : CopyPaste(cars, BEVPlacement(cam, x=(-8, 8), y=(8, 60), height=(1.4, 1.8)),
                                    n_objects=(0, 2)),
            })
    """

    def __init__(
        self,
        transforms: Sequence[CopyPaste] | Mapping[str, CopyPaste],
        *,
        shuffle   : bool = True,
        p         : float = 1.0,
        generator : torch.Generator | None = None,
    ) -> None:
        super().__init__()
        items = dict(transforms) if isinstance(transforms, Mapping) else {str(i): t for i, t in enumerate(transforms)}
        if not items:
            raise ValueError("transforms must not be empty")
        bad = [k for k, t in items.items() if not isinstance(t, CopyPaste)]
        if bad:
            raise TypeError(f"every transform must be a CopyPaste; not {bad}")
        if not 0 <= p <= 1:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.transforms = torch.nn.ModuleDict(items)
        self.shuffle    = shuffle
        self.p          = p
        self.generator  = generator

    def forward(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(sample)
        if not chance(self.p, self.generator):
            return out
        ts = list(self.transforms.values())
        order = torch.randperm(len(ts), generator=self.generator).tolist() if self.shuffle else range(len(ts))
        for i in order:
            out = ts[i](out)
        return out

    def extra_repr(self) -> str:
        return f"shuffle={self.shuffle}, p={self.p}"


class BatchCopyPaste:
    """Copy-paste between the samples of a batch, then collate: the paper's training setup.

    For each sample (with probability ``p``), picks another sample of the batch, takes a random
    subset of its objects (1 to ``max_objects``, from instance ``masks``, or boxes as rectangles
    with ``use_boxes=True``), and pastes them at their original positions
    (``OriginalPlacement``), so it works best on same-size samples, e.g. after a random
    resize and crop to a fixed size (the paper's large-scale jitter). Sources are the batch as
    loaded: an object pasted into one sample is not pasted on.

    Use it as the loader's ``collate_fn`` (it is picklable for workers)::

        loader = create_dataloader(train_set, batch_size=8, collate_fn=BatchCopyPaste(max_objects=10))

    Args:
        p: Probability that a sample receives objects.
        max_objects: Most objects to take from the other sample (``None``: all of them).
        labels: Paste only these class ids.
        min_area: Skip source objects smaller than this many pixels.
        use_boxes: Use boxes as rectangular masks when samples have no ``masks``.
        scale_jitter: Factor on each pasted object's size around its position.
        blend: ``AlphaBlend`` by default (the paper found plain pasting enough).
        collate_fn: Collates the augmented list (mon's ``collate``); ``None`` returns the list.
        generator: RNG for the choices and pasting; ``None`` uses torch's global RNG.
        **copy_paste: Other ``CopyPaste`` arguments (``min_visible``, ``mask_threshold``,
            ``masks``, ``semantic_key``, the sample keys, ...).

    Examples:
        >>> m = torch.zeros(1, 16, 16, dtype=torch.uint8)
        >>> m[0, 2:8, 2:8] = 1
        >>> def sample(value, masks, boxes):
        ...     return {"image" : tv_tensors.Image(torch.full((3, 16, 16), value, dtype=torch.uint8)),
        ...             "masks" : tv_tensors.Mask(masks), "labels": torch.ones(len(masks), dtype=torch.int64),
        ...             "boxes" : tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=(16, 16))}
        >>> a = sample(200, m, [[2.0, 2.0, 8.0, 8.0]])
        >>> b = sample(0, m[:0], torch.zeros(0, 4))
        >>> out = BatchCopyPaste(collate_fn=None)([a, b])
        >>> out[1]["labels"].tolist(), out[1]["boxes"].tolist(), int(out[1]["image"][0, 4, 4])
        ([1], [[2.0, 2.0, 8.0, 8.0]], 200)
    """

    def __init__(
        self,
        *,
        p           : float = 1.0,
        max_objects : int | None = None,
        labels      : Collection[int] | None = None,
        min_area    : int = 1,
        use_boxes   : bool = False,
        scale_jitter: RangeLike = 1.0,
        blend       : Blend | None = None,
        collate_fn  : Callable[[list[dict[str, Any]]], Any] | None = collate,
        generator   : torch.Generator | None = None,
        **copy_paste: Any,
    ) -> None:
        if not 0 <= p <= 1:
            raise ValueError(f"p must be in [0, 1], got {p}")
        if max_objects is not None and max_objects < 1:
            raise ValueError(f"max_objects must be >= 1, got {max_objects}")
        for banned in ("source", "placement", "n_objects", "p", "generator", "max_tries"):
            if banned in copy_paste:
                raise TypeError(f"{banned!r} is set by BatchCopyPaste")
        as_range(scale_jitter, "scale_jitter", low=0)
        self.p           = p
        self.max_objects = max_objects
        self.labels      = None if labels is None else frozenset(labels)
        self.min_area    = min_area
        self.use_boxes   = use_boxes
        self.collate_fn  = collate_fn
        self.generator   = generator
        placeholder      = ObjectList([PasteObject(torch.zeros(1, 1, 1), torch.ones(1, 1))])
        self.copy_paste  = CopyPaste(
            placeholder, OriginalPlacement(scale_jitter=scale_jitter), blend, max_tries=1, generator=generator,
            **copy_paste,
        )

    def __call__(self, samples: Sequence[Mapping[str, Any]]) -> Any:
        cp   = self.copy_paste
        keys = {"image_key": cp.image_key, "boxes_key": cp.boxes_key, "labels_key": cp.labels_key,
                "masks_key": cp.masks_key}
        out: list[dict[str, Any]] = []
        n = len(samples)
        for i, sample in enumerate(samples):
            if n < 2 or not chance(self.p, self.generator):
                out.append(dict(sample))
                continue
            j = randint(0, n - 2, self.generator)
            j += j >= i
            objects = extract_objects(
                samples[j], labels=self.labels, min_area=self.min_area, use_boxes=self.use_boxes, **keys,
            )
            if not objects:
                out.append(dict(sample))
                continue
            k = randint(1, len(objects) if self.max_objects is None else min(len(objects), self.max_objects),
                        self.generator)
            chosen = [objects[t] for t in torch.randperm(len(objects), generator=self.generator)[:k].tolist()]
            out.append(cp.paste(sample, ObjectList(chosen, replace=False), k))
        return self.collate_fn(out) if self.collate_fn is not None else out

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(p={self.p}, max_objects={self.max_objects}, "
                f"blend={self.copy_paste.blend!r}, min_visible={self.copy_paste.min_visible})")
