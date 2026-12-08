"""Rain13K: the composite synthetic deraining training set of MPRNet / Restormer, and its five test sets.

Built by ``make_rain13k.sh`` in ``rain13k/`` (workspace ``data/rules/datasets.md``), from an unofficial Hugging Face
mirror (the official links are gone). Each folder holds ``images/<name>`` (rainy) and ``targets/<name>`` (clean),
matched by name:

- ``rain13k``: ``train/``, 13,711 pairs (JPEG) from Rain14000, Rain1800, Rain800, Rain100H/L and Rain12.
- ``rain13k_rain100h`` / ``rain13k_rain100l``: ``rain100h/``, ``rain100l/``, 100 pairs each (heavy / light rain).
- ``rain13k_test100``: ``test100/``, 98 pairs (Rain800 test).
- ``rain13k_test1200``: ``test1200/``, 1,200 pairs at 512×512 (DID-MDN test).
- ``rain13k_test2800``: ``test2800/``, 2,800 pairs (JPEG; Rain14000 test).

Warning:
    No image file is in both train and a test set, but train holds the training parts of the same source datasets.
    Many train targets repeat (one clean image behind several rainy ones), and 54 rainy images repeat upstream.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("rain13k").meta["tasks"] == {Task.DERAIN}
    True
    >>> Rain13K.splits() == {Split.TRAIN} and Rain13KTest1200.splits() == {Split.TEST}
    True

References:
    - Zamir et al., "Multi-Stage Progressive Image Restoration" (MPRNet), CVPR 2021: the Rain13K bundle.
    - Yang et al., "Deep Joint Rain Detection and Removal from a Single Image" (Rain100H/L), CVPR 2017.
    - Fu et al., "Removing Rain from Single Images via a Deep Detail Network" (Rain14000), CVPR 2017.
    - Zhang et al., "Image De-raining Using a Conditional Generative Adversarial Network" (Rain800), TCSVT 2019.
    - Zhang and Patel, "Density-aware Single Image De-raining using a Multi-stream Dense Network" (Rain1200), CVPR 2018.
    - https://huggingface.co/datasets/dronefreak/Rain13K (unofficial mirror; no license stated).
"""

__all__ = [
    "Rain13K",
    "Rain13KRain100H",
    "Rain13KRain100L",
    "Rain13KTest100",
    "Rain13KTest1200",
    "Rain13KTest2800",
]

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, paired_layout, register_dataset


def _test(folder: str) -> dict[Split, dict[str, Modality]]:
    """``<folder>/images`` → ``image``, ``<folder>/targets`` → ``target`` as the test split."""
    return {Split.TEST: {"image": Modality(f"{folder}/images"), "target": Modality(f"{folder}/targets")}}


@register_dataset("rain13k", tasks={Task.DERAIN})
class Rain13K(FolderDataset):
    """Rain13K training set: 13,711 rainy / clean pairs (train only)."""

    folder = "rain13k"
    layout = paired_layout("train")


@register_dataset("rain13k_rain100h", tasks={Task.DERAIN})
class Rain13KRain100H(FolderDataset):
    """Rain100H test set: 100 heavy-rain pairs (test only)."""

    folder = "rain13k"
    layout = _test("rain100h")


@register_dataset("rain13k_rain100l", tasks={Task.DERAIN})
class Rain13KRain100L(FolderDataset):
    """Rain100L test set: 100 light-rain pairs (test only)."""

    folder = "rain13k"
    layout = _test("rain100l")


@register_dataset("rain13k_test100", tasks={Task.DERAIN})
class Rain13KTest100(FolderDataset):
    """Test100 (Rain800 test): 98 pairs (test only)."""

    folder = "rain13k"
    layout = _test("test100")


@register_dataset("rain13k_test1200", tasks={Task.DERAIN})
class Rain13KTest1200(FolderDataset):
    """Test1200 (DID-MDN test): 1,200 pairs at 512×512 (test only)."""

    folder = "rain13k"
    layout = _test("test1200")


@register_dataset("rain13k_test2800", tasks={Task.DERAIN})
class Rain13KTest2800(FolderDataset):
    """Test2800 (Rain14000 test): 2,800 pairs (test only)."""

    folder = "rain13k"
    layout = _test("test2800")
