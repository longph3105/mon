"""Cityscapes: semantic segmentation of street scenes, its foggy and rainy versions, and the shared label definitions.

``CITYSCAPES_CLASSES`` lists the 19 evaluated classes (``id`` = train id 0–18, ``source_id`` =
``labelId``, Cityscapes colors); ``cityscapes_train_ids`` maps a ``labelId`` map to train ids, every
other id becoming ``IGNORE_INDEX`` (255). Other datasets with Cityscapes labels use both (NightCity).

Cityscapes is stored in ``cityscapes/`` in the segmentation layout (workspace ``data/rules/datasets.md``):
``<split>/images/<stem>.png`` (2048×1024) and ``<split>/labels/<stem>.png`` (``labelId``s; ``mask`` holds train ids).
``labels/`` are the fine labels in ``train`` and ``val``. Upstream's ``train_extra`` split, with coarse labels only, is
the separate id ``cityscapes_extra``. ``test`` has no public labels. The folder also keeps instance maps, polygons,
the coarse labels of train and val, right images, disparity, camera and vehicle data, CityPersons boxes, 3D boxes, and
automatic labels of ``train_extra``; they are not read here.

``foggy_cityscapes``, ``foggy_cityscapes_dbf``, and ``raincityscapes`` add synthetic fog or rain to the same frames.
They store only the degraded images, several per frame (``<stem>_foggy_beta_0.02``, ``<stem>_rain_alpha_…``), and read
the clear image (``target``) and the labels from ``cityscapes``, which must be extracted next to them.

Warning:
    All of these are the same frames in the same splits: never count them as separate data, and never train on one
    set's ``val`` and test on another's. Coarse labels leave most boundaries and much of the image unlabelled
    (``IGNORE_INDEX``).

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> {"cityscapes", "cityscapes_extra"} <= set(DATASETS.names(tasks=Task.SEGMENT))
    True
    >>> {"foggy_cityscapes", "foggy_cityscapes_dbf"} <= set(DATASETS.names(tasks=Task.DEHAZE))
    True
    >>> FoggyCityscapes.pair_key("mask", "ulm_000000_000019_foggy_beta_0.02")
    'ulm_000000_000019'

References:
    - Cordts et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding", CVPR 2016.
      https://www.cityscapes-dataset.com, https://github.com/mcordts/cityscapesScripts (``helpers/labels.py``)
    - Foggy Cityscapes: Sakaridis et al., "Semantic Foggy Scene Understanding with Synthetic Data", IJCV 2018.
    - Foggy Cityscapes-DBF: Sakaridis et al., "Model Adaptation with Synthetic and Real Data for Semantic Dense Foggy
      Scene Understanding", ECCV 2018.
    - RainCityscapes: Hu et al., "Depth-Attentional Features for Single-Image Rain Removal", CVPR 2019.
    - Built by ``make_<dataset>.sh`` inside each dataset folder.
"""

__all__ = [
    "CITYSCAPES_CLASSES",
    "IGNORE_INDEX",
    "Cityscapes",
    "CityscapesExtra",
    "FoggyCityscapes",
    "FoggyCityscapesDBF",
    "FoggyCityscapesExtra",
    "RainCityscapes",
    "cityscapes_train_ids",
]

import re

import torch
from torchvision import tv_tensors

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, register_dataset
from mon.data.structures import ClassDef, ClassList, Sample

IGNORE_INDEX = 255
"""Mask value for pixels outside the evaluated classes (Cityscapes convention)."""

CITYSCAPES_CLASSES = ClassList(
    ClassDef(name=name, id=i, color=color, source_id=label_id)
    for i, (name, label_id, color) in enumerate([
        ("road",          7,  (128, 64, 128)),
        ("sidewalk",      8,  (244, 35, 232)),
        ("building",      11, (70, 70, 70)),
        ("wall",          12, (102, 102, 156)),
        ("fence",         13, (190, 153, 153)),
        ("pole",          17, (153, 153, 153)),
        ("traffic_light", 19, (250, 170, 30)),
        ("traffic_sign",  20, (220, 220, 0)),
        ("vegetation",    21, (107, 142, 35)),
        ("terrain",       22, (152, 251, 152)),
        ("sky",           23, (70, 130, 180)),
        ("person",        24, (220, 20, 60)),
        ("rider",         25, (255, 0, 0)),
        ("car",           26, (0, 0, 142)),
        ("truck",         27, (0, 0, 70)),
        ("bus",           28, (0, 60, 100)),
        ("train",         31, (0, 80, 100)),
        ("motorcycle",    32, (0, 0, 230)),
        ("bicycle",       33, (119, 11, 32)),
    ])
)
"""The 19 evaluated Cityscapes classes: ``id`` = train id, ``source_id`` = ``labelId``, Cityscapes colors."""

_LUT = torch.full((256,), IGNORE_INDEX, dtype=torch.uint8)
for _c in CITYSCAPES_CLASSES:
    _LUT[_c.source_id] = _c.id


def cityscapes_train_ids(label_ids: torch.Tensor) -> torch.Tensor:
    """Map a Cityscapes ``labelId`` map (uint8) to train ids; other ids → ``IGNORE_INDEX``.

    Examples:
        >>> cityscapes_train_ids(torch.tensor([[7, 0, 33, 255]], dtype=torch.uint8)).tolist()
        [[0, 255, 18, 255]]
    """
    return _LUT[label_ids.long()]


# --- Datasets ---

class _LabelIdDataset(FolderDataset):
    """Base: ``mask`` is stored as ``labelId``s and returned as train ids."""

    classes = CITYSCAPES_CLASSES

    def postprocess(self, sample: Sample) -> Sample:
        if "mask" in sample:
            sample["mask"] = tv_tensors.Mask(cityscapes_train_ids(sample["mask"]))
        return sample


@register_dataset("cityscapes", tasks={Task.SEGMENT})
class Cityscapes(_LabelIdDataset):
    """Cityscapes: 2,975 train / 500 val images with fine labels, 1,525 test images without labels, 19 classes."""

    folder = "cityscapes"
    layout = {
        Split.TRAIN: {"image": Modality("train/images"), "mask": Modality("train/labels", kind="mask")},
        Split.VAL  : {"image": Modality("val/images"), "mask": Modality("val/labels", kind="mask")},
        Split.TEST : {"image": Modality("test/images")},
    }


@register_dataset("cityscapes_extra", tasks={Task.SEGMENT})
class CityscapesExtra(_LabelIdDataset):
    """Cityscapes train_extra: 19,997 more training images with coarse labels."""

    folder = "cityscapes"
    layout = {
        Split.TRAIN: {"image": Modality("train_extra/images"), "mask": Modality("train_extra/labels", kind="mask")},
    }


def _degraded(folder: str, *, labelled: bool = True) -> dict[str, Modality]:
    """Degraded images of one split folder, with the clear images and labels in ``cityscapes`` next to the dataset."""
    layout = {"image": Modality(f"{folder}/images"), "target": Modality(f"../cityscapes/{folder}/images")}
    if labelled:
        layout["mask"] = Modality(f"../cityscapes/{folder}/labels", kind="mask")
    return layout


class _Degraded(_LabelIdDataset):
    """Base: several degraded images ``<stem>_<effect>_…`` share the clear image and labels of ``<stem>``."""

    @classmethod
    def pair_key(cls, modality: str, key: str) -> str:
        return re.sub(r"_(foggy_beta|rain_alpha)_.*$", "", key)


@register_dataset("foggy_cityscapes", tasks={Task.DEHAZE, Task.SEGMENT})
class FoggyCityscapes(_Degraded):
    """Foggy Cityscapes: ``cityscapes`` at three fog densities (beta 0.005, 0.01, 0.02), 8,925 / 1,500 / 4,575 images.

    Samples are ``{"image", "target", "mask", "meta"}``; ``test`` has no ``mask``.
    """

    folder = "foggy_cityscapes"
    layout = {
        Split.TRAIN: _degraded("train"),
        Split.VAL  : _degraded("val"),
        Split.TEST : _degraded("test", labelled=False),
    }


@register_dataset("foggy_cityscapes_extra", tasks={Task.DEHAZE, Task.SEGMENT})
class FoggyCityscapesExtra(_Degraded):
    """Foggy Cityscapes train_extra: the 19,997 images of ``cityscapes_extra`` with fog (beta 0.01), coarse labels."""

    folder = "foggy_cityscapes"
    layout = {Split.TRAIN: _degraded("train_extra")}


@register_dataset("foggy_cityscapes_dbf", tasks={Task.DEHAZE, Task.SEGMENT})
class FoggyCityscapesDBF(_Degraded):
    """Foggy Cityscapes-DBF: the successor, with fog that follows object boundaries better; 8,925 / 1,500 images."""

    folder = "foggy_cityscapes_dbf"
    layout = {Split.TRAIN: _degraded("train"), Split.VAL: _degraded("val")}


@register_dataset("raincityscapes", tasks={Task.DERAIN, Task.SEGMENT})
class RainCityscapes(_Degraded):
    """RainCityscapes: 262 / 33 ``cityscapes`` train / val frames with 36 rain and fog settings (9,432 / 1,188 images).

    Samples also have ``depth``, the upstream 8-bit map ``exp(-0.1 * depth)``. The paper tests on ``val``.
    """

    folder = "raincityscapes"
    layout = {
        Split.TRAIN: {**_degraded("train"), "depth": Modality("train/depth", kind="depth")},
        Split.VAL  : {**_degraded("val"), "depth": Modality("val/depth", kind="depth")},
    }
