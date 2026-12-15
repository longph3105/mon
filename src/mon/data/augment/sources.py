"""Objects to paste and where they come from: RGBA cutouts, other samples' masks, fixed lists.

A ``PasteObject`` is one object: its pixels (``[C, h, w]`` float in ``[0, 1]``), an alpha matte
(``[h, w]`` float in ``[0, 1]``), a class label, and optionally where it sat in its source image
(``origin``, used by ``OriginalPlacement``). A *source* is anything with a
``draw(generator) -> PasteObject`` method (the ``PasteSource`` protocol); three ship here:

    ===============  ===============================================================================
    Source           Draws from
    ===============  ===============================================================================
    CutoutPool       RGBA PNG files (``tools/extract_cutouts.py`` makes them from COCO or Cityscapes).
                     Fast, and the pool can come from any dataset. The CapAug way.
    DatasetSource    Instances in another dataset's samples (``masks`` + ``labels``, or ``boxes`` as
                     rectangles with ``use_boxes=True``). The paper's way; loads a sample per draw.
    ObjectList       A fixed list of ``PasteObject``; ``BatchCopyPaste`` uses it for in-batch pasting.
    ===============  ===============================================================================

Write your own source by giving any class a ``draw`` method; ``CopyPaste`` only calls ``draw``.

Examples:
    Make an object from a full image and an instance mask; it is cropped to the mask:

    >>> image = torch.zeros(3, 8, 8)
    >>> mask  = torch.zeros(8, 8, dtype=torch.bool)
    >>> mask[2:6, 3:5] = True
    >>> obj = PasteObject.from_mask(image, mask, label=1)
    >>> obj.size, obj.label, obj.origin
    (Size(height=4, width=2), 1, (0.375, 0.25, 0.625, 0.75))

References:
    - Ghiasi et al., "Simple Copy-Paste is a Strong Data Augmentation Method for Instance
      Segmentation", CVPR 2021. https://arxiv.org/abs/2012.07177
    - Dwibedi et al., "Cut, Paste and Learn: Surprisingly Easy Synthesis for Instance Detection",
      ICCV 2017. https://arxiv.org/abs/1708.01642
"""

__all__ = [
    "CutoutPool",
    "DatasetSource",
    "ObjectList",
    "PasteObject",
    "PasteSource",
    "extract_objects",
]

import os
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Self, runtime_checkable

import torch
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F

from mon.core.path import Path
from mon.core.size import Size
from mon.data.augment._common import Box, mask_bbox, randint, to_unit
from mon.data.io import read_image
from mon.data.structures import ClassList

type ObjectTransform = Callable[[dict[str, Any]], dict[str, Any]]
"""A v2 transform on ``{"image": Image, "alpha": Mask}``; see ``CopyPaste`` (``object_transform``)."""


# --- Paste objects ---

@dataclass(frozen=True, eq=False)
class PasteObject:
    """One object to paste: pixels, alpha matte, label, and optional origin.

    Build one with ``from_rgba`` (a cutout with an alpha channel) or ``from_mask`` (an image
    plus an instance mask) rather than directly: both scale integer pixels to ``[0, 1]`` and
    crop to the object.

    Attributes:
        image: ``[C, h, w]`` float32 pixels in ``[0, 1]`` (``C`` is 1 or 3).
        alpha: ``[h, w]`` float32 opacity in ``[0, 1]``. ``CopyPaste`` blends with it and labels
            the pixels where it is ``>= mask_threshold``.
        label: Class id written to ``labels`` (and to a semantic map, if any).
        origin: Where the object sat in its source image, as a normalized ``(x1, y1, x2, y2)``
            box in ``[0, 1]``, or ``None``. Only ``OriginalPlacement`` reads it.

    Raises:
        ValueError: If shapes or dtypes don't match the above.
    """

    image : torch.Tensor
    alpha : torch.Tensor
    label : int = 0
    origin: Box | None = None

    def __post_init__(self) -> None:
        if self.image.ndim != 3 or self.image.shape[0] not in (1, 3) or not self.image.is_floating_point():
            raise ValueError(f"image must be a float [C, h, w] tensor with C in (1, 3), got "
                             f"{self.image.dtype} {tuple(self.image.shape)}")
        if self.alpha.ndim != 2 or self.alpha.shape != self.image.shape[1:] or not self.alpha.is_floating_point():
            raise ValueError(f"alpha must be a float [h, w] tensor matching image {tuple(self.image.shape[1:])}, "
                             f"got {self.alpha.dtype} {tuple(self.alpha.shape)}")
        if isinstance(self.label, bool) or not isinstance(self.label, int) or self.label < 0:
            raise ValueError(f"label must be an int >= 0, got {self.label!r}")

    @property
    def size(self) -> Size:
        """``(height, width)`` in pixels."""
        return Size(int(self.image.shape[1]), int(self.image.shape[2]))

    @property
    def aspect(self) -> float:
        """Width over height."""
        return self.image.shape[2] / self.image.shape[1]

    @classmethod
    def from_rgba(
        cls,
        rgba  : torch.Tensor,
        label : int = 0,
        *,
        origin: Box | None = None,
        crop  : bool = True,
    ) -> "PasteObject":
        """An object from a ``[C, h, w]`` image whose last channel is alpha (``C`` is 2 or 4).

        Args:
            rgba: Gray+alpha or RGB+alpha; ``uint8``, ``uint16``, or float in ``[0, 1]``.
            label: Class id.
            origin: Normalized source box (see the class docstring).
            crop: Crop to the pixels with nonzero alpha (keeps the box tight).

        Raises:
            ValueError: If there is no alpha channel or the alpha is all zero.

        Examples:
            >>> rgba = torch.zeros(4, 6, 6, dtype=torch.uint8)
            >>> rgba[:, 1:3, 2:5] = 255
            >>> PasteObject.from_rgba(rgba).size
            Size(height=2, width=3)
        """
        if rgba.ndim != 3 or rgba.shape[0] not in (2, 4):
            raise ValueError(f"expected a [2 or 4, h, w] image with an alpha channel, got {tuple(rgba.shape)}")
        x   = to_unit(rgba)
        obj = cls(x[:-1].contiguous(), x[-1].contiguous(), label, origin)
        return obj.cropped() if crop else obj

    @classmethod
    def from_mask(
        cls,
        image: torch.Tensor,
        mask : torch.Tensor,
        label: int = 0,
        *,
        crop : bool = True,
    ) -> "PasteObject":
        """An object from a full ``[C, H, W]`` image and its ``[H, W]`` instance mask; records ``origin``.

        Args:
            image: Source image; ``uint8``, ``uint16``, or float in ``[0, 1]``.
            mask: Instance mask: bool, integer (nonzero is the object), or float alpha in ``[0, 1]``.
            label: Class id.
            crop: Crop to the mask (``origin`` is then the mask's box).

        Raises:
            ValueError: If the mask is empty or its size differs from the image's.
        """
        if mask.shape != image.shape[-2:]:
            raise ValueError(f"mask {tuple(mask.shape)} does not match image {tuple(image.shape[-2:])}")
        h, w  = mask.shape
        alpha = mask.float() if mask.is_floating_point() else (mask != 0).float()
        box   = mask_bbox(alpha > 0) if crop else (0, 0, w, h)
        if box is None:
            raise ValueError("mask is empty")
        x1, y1, x2, y2 = box
        pixels = image.as_subclass(torch.Tensor)[:, y1:y2, x1:x2]  # crop first: to_unit copies
        return cls(
            to_unit(pixels).contiguous(),
            alpha[y1:y2, x1:x2].contiguous(),
            label,
            (x1 / w, y1 / h, x2 / w, y2 / h),
        )

    def cropped(self) -> "PasteObject":
        """This object cropped to its nonzero alpha (``origin`` follows the crop).

        Raises:
            ValueError: If the alpha is all zero.
        """
        box = mask_bbox(self.alpha > 0)
        if box is None:
            raise ValueError("object has an all-zero alpha")
        x1, y1, x2, y2 = box
        h, w = self.alpha.shape
        if (x1, y1, x2, y2) == (0, 0, w, h):
            return self
        origin = None
        if self.origin is not None:
            ox1, oy1, ox2, oy2 = self.origin
            sx, sy = (ox2 - ox1) / w, (oy2 - oy1) / h
            origin = (ox1 + x1 * sx, oy1 + y1 * sy, ox1 + x2 * sx, oy1 + y2 * sy)
        return PasteObject(
            self.image[:, y1:y2, x1:x2].contiguous(),
            self.alpha[y1:y2, x1:x2].contiguous(),
            self.label,
            origin,
        )

    def transformed(self, transform: ObjectTransform) -> "PasteObject":
        """Run a v2 transform on ``{"image": Image, "alpha": Mask}`` and re-crop to the alpha.

        Geometric ops (flip, rotate, affine, perspective) move pixels and alpha together;
        photometric ops (``ColorJitter``, ``GaussianBlur``) change only the ``Image``, because v2
        leaves ``Mask`` alone. ``Mask`` uses nearest interpolation, so rotations give a jagged
        alpha edge; ``GaussianBlend`` smooths it again.

        Raises:
            ValueError: If the transform leaves no visible pixel.
        """
        out   = transform({"image": tv_tensors.Image(self.image), "alpha": tv_tensors.Mask(self.alpha[None])})
        image = out["image"].as_subclass(torch.Tensor).float()
        alpha = out["alpha"].as_subclass(torch.Tensor).float()[0]
        return PasteObject(image, alpha.clamp(0, 1), self.label, self.origin).cropped()


# --- Sources ---

@runtime_checkable
class PasteSource(Protocol):
    """Anything ``CopyPaste`` can draw objects from: a ``draw(generator) -> PasteObject`` method.

    ``generator`` is ``None`` (use torch's global RNG, so ``seed_everything`` and ``DataLoader``
    worker seeding make draws reproducible) or a ``torch.Generator``.
    """

    def draw(self, generator: torch.Generator | None = None) -> PasteObject: ...


class CutoutPool:
    """Draw objects from RGBA cutout files (PNG with an alpha channel; any format OpenCV reads).

    Each file holds one object; transparent margins are cropped away on load. Make cutouts
    with ``tools/extract_cutouts.py`` (COCO JSON or Cityscapes-style instance-ID maps), which
    writes ``<out>/<class>/<name>.png`` for ``from_folder``.

    Args:
        paths: Cutout files.
        labels: One class id for all files, or one per file.
        weights: Relative draw probability per file (e.g. to balance classes); uniform if ``None``.
        opaque_ok: Accept files without alpha as fully opaque rectangles instead of raising.
        cache: Keep decoded cutouts in memory (per ``DataLoader`` worker). Turn off for pools
            too large for RAM.

    Raises:
        ValueError: If ``paths`` is empty, or ``labels``/``weights`` don't match it.

    Examples:
        Typical use, from a folder of per-class cutouts::

            pool = CutoutPool.from_folder("cutouts", classes=["person", "car"])
            obj  = pool.draw()          # a PasteObject with label 0 (person) or 1 (car)
    """

    def __init__(
        self,
        paths    : Sequence[str | os.PathLike[str]],
        labels   : int | Sequence[int] = 0,
        *,
        weights  : Sequence[float] | None = None,
        opaque_ok: bool = False,
        cache    : bool = True,
    ) -> None:
        if not paths:
            raise ValueError("paths must not be empty")
        self.paths = [Path(p) for p in paths]
        if isinstance(labels, int):
            labels = [labels] * len(self.paths)
        if len(labels) != len(self.paths):
            raise ValueError(f"got {len(labels)} labels for {len(self.paths)} paths")
        if any(isinstance(lbl, bool) or not isinstance(lbl, int) or lbl < 0 for lbl in labels):
            raise ValueError("labels must be ints >= 0")
        self.labels = list(labels)
        self.weights: torch.Tensor | None = None
        if weights is not None:
            if len(weights) != len(self.paths):
                raise ValueError(f"got {len(weights)} weights for {len(self.paths)} paths")
            w = torch.as_tensor(weights, dtype=torch.float64)
            if (w < 0).any() or not w.sum() > 0:
                raise ValueError("weights must be >= 0 with a positive sum")
            self.weights = w
        self.opaque_ok = opaque_ok
        self.cache     = cache
        self._cache: dict[int, PasteObject] = {}

    @classmethod
    def from_folder(
        cls,
        root   : str | os.PathLike[str],
        classes: Sequence[str] | ClassList | None = None,
        *,
        suffixes: Collection[str] = (".png", ".webp", ".tif", ".tiff"),
        balance: bool = False,
        **kwargs: Any,
    ) -> Self:
        """A pool from a folder: ``<root>/<class>/*.png`` with ``classes``, else every file under ``root``.

        Args:
            root: Folder of cutouts.
            classes: Class names (label = position) or a ``ClassList`` (label = its ``id``);
                each class's files are read from ``<root>/<name>/`` (subfolders included).
                ``None`` reads every file under ``root`` with label 0.
            suffixes: File suffixes to include (lowercase). Hidden files are skipped.
            balance: Weight files so every class is drawn equally often, however many cutouts it has.
            **kwargs: Passed to ``CutoutPool`` (``opaque_ok``, ``cache``).

        Raises:
            FileNotFoundError: If a folder is missing or holds no cutouts.
        """
        root = Path(root).expanduser()

        def files(folder: Path) -> list[Path]:
            if not folder.is_dir():
                raise FileNotFoundError(f"no cutout folder {folder}")
            found = sorted(
                p for p in folder.rglob("*")
                if p.is_file() and p.suffix.lower() in suffixes and not p.name.startswith(".")
            )
            if not found:
                raise FileNotFoundError(f"no cutouts ({', '.join(sorted(suffixes))}) in {folder}")
            return found

        if classes is None:
            paths = files(root)
            return cls(paths, 0, **kwargs)
        pairs = ([(c.name, c.id) for c in classes] if isinstance(classes, ClassList)
                 else [(name, i) for i, name in enumerate(classes)])
        paths, labels, weights = [], [], []
        for name, label in pairs:
            found = files(root / name)
            paths  += found
            labels += [label] * len(found)
            weights += [1.0 / len(found)] * len(found)
        return cls(paths, labels, weights=weights if balance else None, **kwargs)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> PasteObject:
        """Load cutout ``index`` (from the cache when enabled)."""
        if index in self._cache:
            return self._cache[index]
        path  = self.paths[index]
        image = read_image(path, mode="unchanged").as_subclass(torch.Tensor)
        if image.shape[0] in (2, 4):
            try:
                obj = PasteObject.from_rgba(image, self.labels[index])
            except ValueError as e:
                raise ValueError(f"{path}: {e}") from None
        elif self.opaque_ok:
            obj = PasteObject(to_unit(image), torch.ones(image.shape[1:]), self.labels[index])
        else:
            raise ValueError(f"{path} has no alpha channel (pass opaque_ok=True to paste it as a rectangle)")
        if self.cache:
            self._cache[index] = obj
        return obj

    def draw(self, generator: torch.Generator | None = None) -> PasteObject:
        """A random cutout (by ``weights``, else uniform)."""
        if self.weights is None:
            index = randint(0, len(self.paths) - 1, generator)
        else:
            index = int(torch.multinomial(self.weights, 1, generator=generator))
        return self[index]

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n={len(self)}, classes={sorted(set(self.labels))}, cache={self.cache})"


class ObjectList:
    """Draw from a fixed list of ``PasteObject``.

    Args:
        objects: The objects (at least one).
        replace: Draw with replacement. With ``False``, every object is drawn once (in random
            order) before any repeats: ``BatchCopyPaste`` uses this so each chosen object is
            pasted exactly once.

    Examples:
        >>> objs = [PasteObject(torch.ones(3, 2, 2), torch.ones(2, 2), label=i) for i in range(3)]
        >>> source = ObjectList(objs, replace=False)
        >>> sorted(source.draw().label for _ in range(3))
        [0, 1, 2]
    """

    def __init__(self, objects: Sequence[PasteObject], *, replace: bool = True) -> None:
        if not objects:
            raise ValueError("objects must not be empty")
        self.objects = list(objects)
        self.replace = replace
        self._order: list[int] = []

    def __len__(self) -> int:
        return len(self.objects)

    def draw(self, generator: torch.Generator | None = None) -> PasteObject:
        if self.replace:
            return self.objects[randint(0, len(self.objects) - 1, generator)]
        if not self._order:
            self._order = torch.randperm(len(self.objects), generator=generator).tolist()
        return self.objects[self._order.pop()]

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n={len(self)}, replace={self.replace})"


def extract_objects(
    sample    : Mapping[str, Any],
    *,
    labels    : Collection[int] | None = None,
    min_area  : int = 1,
    use_boxes : bool = False,
    image_key : str = "image",
    boxes_key : str = "boxes",
    labels_key: str = "labels",
    masks_key : str = "masks",
) -> list[PasteObject]:
    """Every object in a sample, as ``PasteObject`` with ``origin`` set.

    Reads instance masks (``sample[masks_key]``, ``[N, H, W]``) with their ``labels``; without
    masks and with ``use_boxes=True``, cuts each box as an opaque rectangle (background
    included, so prefer masks).

    Args:
        sample: A sample dict with an image and masks or boxes.
        labels: Keep only these class ids (``None`` keeps all).
        min_area: Skip objects with fewer pixels (mask pixels, or box area).
        use_boxes: Fall back to boxes when the sample has no masks.
        image_key, boxes_key, labels_key, masks_key: Sample keys.

    Returns:
        The objects, possibly empty.

    Raises:
        KeyError: If the sample has no masks and ``use_boxes`` is off (or it has no boxes either).

    Examples:
        >>> masks = torch.zeros(2, 8, 8, dtype=torch.bool)
        >>> masks[0, :2, :2] = masks[1, 4:, 4:] = True
        >>> sample = {"image": torch.rand(3, 8, 8), "masks": masks, "labels": torch.tensor([3, 5])}
        >>> [o.label for o in extract_objects(sample, labels={5})]
        [5]
    """
    image = sample[image_key].as_subclass(torch.Tensor)
    if masks_key in sample:
        masks = sample[masks_key].as_subclass(torch.Tensor)
        ids   = _labels(sample, labels_key, masks.shape[0])
        out   = []
        for mask, label in zip(masks, ids, strict=True):
            if (labels is not None and label not in labels) or int((mask != 0).sum()) < min_area:
                continue
            out.append(PasteObject.from_mask(image, mask, label))
        return out
    if not use_boxes:
        raise KeyError(f"sample has no {masks_key!r}; pass use_boxes=True to cut boxes as rectangles")
    if boxes_key not in sample:
        raise KeyError(f"sample has neither {masks_key!r} nor {boxes_key!r}")
    boxes = F.convert_bounding_box_format(sample[boxes_key], new_format=tv_tensors.BoundingBoxFormat.XYXY)
    boxes = boxes.as_subclass(torch.Tensor)
    ids   = _labels(sample, labels_key, boxes.shape[0])
    h, w  = image.shape[-2:]
    out   = []
    for box, label in zip(boxes.tolist(), ids, strict=True):
        x1, y1 = max(0, round(box[0])), max(0, round(box[1]))
        x2, y2 = min(w, round(box[2])), min(h, round(box[3]))
        if (labels is not None and label not in labels) or (x2 - x1) * (y2 - y1) < max(min_area, 1):
            continue
        mask = torch.zeros(h, w, dtype=torch.bool)
        mask[y1:y2, x1:x2] = True
        out.append(PasteObject.from_mask(image, mask, label))
    return out


def _labels(sample: Mapping[str, Any], key: str, n: int) -> list[int]:
    if key not in sample:
        raise KeyError(f"sample has objects but no {key!r}")
    ids = [int(v) for v in torch.as_tensor(sample[key]).reshape(-1).tolist()]
    if len(ids) != n:
        raise ValueError(f"{key!r} has {len(ids)} entries for {n} objects")
    return ids


class DatasetSource:
    """Draw objects from another dataset's samples (the paper's setup, across images).

    Each draw loads a random sample and picks one of its objects (see ``extract_objects``), so it
    costs one image decode per object; for many objects per image, a ``CutoutPool`` made once
    with ``tools/extract_cutouts.py`` is much faster.

    Args:
        dataset: Anything with ``len`` and integer indexing returning sample dicts (a mon dataset).
            Its own transforms run first, so an LSJ-style random resize there also jitters scale.
        labels: Keep only these class ids.
        min_area: Skip objects smaller than this many pixels.
        use_boxes: Use boxes as rectangular masks when samples have no ``masks``.
        max_tries: Samples to try before giving up on finding an object.
        **keys: ``image_key``, ``boxes_key``, ``labels_key``, ``masks_key`` for ``extract_objects``.

    Raises:
        ValueError: If the dataset is empty.
    """

    def __init__(
        self,
        dataset  : Any,
        *,
        labels   : Collection[int] | None = None,
        min_area : int = 64,
        use_boxes: bool = False,
        max_tries: int = 20,
        **keys   : str,
    ) -> None:
        if len(dataset) == 0:
            raise ValueError("dataset is empty")
        unknown = set(keys) - {"image_key", "boxes_key", "labels_key", "masks_key"}
        if unknown:
            raise TypeError(f"unknown keyword(s) {sorted(unknown)}")
        self.dataset   = dataset
        self.labels    = None if labels is None else frozenset(labels)
        self.min_area  = min_area
        self.use_boxes = use_boxes
        self.max_tries = max_tries
        self.keys      = keys

    def draw(self, generator: torch.Generator | None = None) -> PasteObject:
        """An object from a random sample.

        Raises:
            RuntimeError: If ``max_tries`` samples in a row have no usable object.
        """
        for _ in range(self.max_tries):
            sample  = self.dataset[randint(0, len(self.dataset) - 1, generator)]
            objects = extract_objects(
                sample, labels=self.labels, min_area=self.min_area, use_boxes=self.use_boxes, **self.keys,
            )
            if objects:
                return objects[randint(0, len(objects) - 1, generator)]
        raise RuntimeError(
            f"no usable object in {self.max_tries} random samples (labels={self.labels}, min_area={self.min_area})",
        )

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(dataset={type(self.dataset).__name__}, n={len(self.dataset)}, "
                f"labels={None if self.labels is None else sorted(self.labels)}, use_boxes={self.use_boxes})")
