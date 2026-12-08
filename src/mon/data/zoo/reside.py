"""RESIDE: the REalistic Single Image DEhazing benchmark (ITS, SOTS, HSTS, RTTS).

Stored in one folder, ``reside/``, with one subfolder per part (workspace ``data/rules/datasets.md``):

- ``its/train``: Indoor Training Set, 10,000 clear images, each with 10 synthetic hazy versions (100,000).
  This is the release on the authors' Box share, not the 1,399 / 13,990 "ITS v2" most papers train on.
- ``sots_indoor/test`` and ``sots_outdoor/test``: Synthetic Objective Testing Set; indoor 50 clear / 500 hazy,
  outdoor 492 clear / 500 hazy (8 clear images have two hazy versions).
- ``hsts/test``: Hybrid Subjective Testing Set, 10 synthetic outdoor pairs; ``hsts/real/images`` holds its 10
  real hazy photos, which have no reference.
- ``rtts/test``: Real-world Task-driven Testing Set, 4,322 real hazy photos with boxes for 5 classes, in the
  detection layout (``mon.data.dataset.detection_layout``); ``annotations.json`` keeps VOC's ``difficult`` flag.

Hazy images sit in ``images/<id>/`` under their upstream names (``<id>_<k>_<beta>.png`` for ITS), so many hazy
images pair with one ``targets/<id>.<ext>``. Every part is used whole as one split.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> ResideITS.pair_key("target", "0001/0001_01_0.9027")
    '0001'
    >>> DATASETS.entry("reside_rtts").meta["tasks"] == {Task.DETECT, Task.DEHAZE}
    True
    >>> ResideSOTSIndoor.splits() == {Split.TEST}
    True

References:
    - Li et al., "Benchmarking Single-Image Dehazing and Beyond", IEEE TIP 2019.
      https://sites.google.com/view/reside-dehaze-datasets
    - Built by ``make_reside.sh`` inside the dataset folder (from the authors' Box downloads).
"""

__all__ = [
    "ResideHSTS",
    "ResideHSTSReal",
    "ResideITS",
    "ResideRTTS",
    "ResideSOTSIndoor",
    "ResideSOTSOutdoor",
]

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, detection_layout, paired_layout, register_dataset
from mon.data.structures import ClassList


class _GroupedHaze(FolderDataset):
    """Hazy images in ``images/<id>/``, each paired with ``targets/<id>``."""

    @classmethod
    def pair_key(cls, modality: str, key: str) -> str:
        """Hazy ``"<id>/<name>"`` → target ``"<id>"``."""
        return key.split("/", 1)[0] if modality == "target" else key


@register_dataset("reside_its", tasks={Task.DEHAZE})
class ResideITS(_GroupedHaze):
    """RESIDE ITS: 100,000 hazy indoor images from 10,000 clear ones (train only)."""

    folder = "reside/its"
    layout = paired_layout("train")


@register_dataset("reside_sots_indoor", tasks={Task.DEHAZE})
class ResideSOTSIndoor(_GroupedHaze):
    """RESIDE SOTS indoor: 500 hazy images from 50 clear ones (test only)."""

    folder = "reside/sots_indoor"
    layout = paired_layout("test")


@register_dataset("reside_sots_outdoor", tasks={Task.DEHAZE})
class ResideSOTSOutdoor(_GroupedHaze):
    """RESIDE SOTS outdoor: 500 hazy images from 492 clear ones (test only)."""

    folder = "reside/sots_outdoor"
    layout = paired_layout("test")


@register_dataset("reside_hsts", tasks={Task.DEHAZE})
class ResideHSTS(FolderDataset):
    """RESIDE HSTS synthetic: 10 hazy / clear outdoor pairs (test only)."""

    folder = "reside/hsts"
    layout = paired_layout("test")


@register_dataset("reside_hsts_real", tasks={Task.DEHAZE})
class ResideHSTSReal(FolderDataset):
    """RESIDE HSTS real-world: 10 real hazy photos, no reference (test only)."""

    folder = "reside/hsts"
    layout = {Split.TEST: {"image": Modality("real/images")}}


@register_dataset("reside_rtts", tasks={Task.DETECT, Task.DEHAZE})
class ResideRTTS(FolderDataset):
    """RESIDE RTTS: 4,322 real hazy photos, 41,201 boxes, 5 classes (test only)."""

    folder  = "reside/rtts"
    layout  = detection_layout("test")
    classes = ClassList.from_names(["bicycle", "bus", "car", "motorbike", "person"])
