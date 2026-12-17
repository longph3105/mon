"""ImageNet (ILSVRC 2012): 1,000-class image classification, by Deng et al. and Russakovsky et al.

Built by ``make_imagenet.sh`` in ``imagenet/`` from the Kaggle localization release, as class folders
(``<split>/<wnid>/<stem>.jpg`` + ``classes.txt``; workspace ``data/rules/datasets.md``). Classes are WordNet ids
(``n01440764``) because some names repeat (``crane``, ``maillot``); ``synsets.txt`` gives the names. Label ids follow
the sorted wnids, the order torchvision's pretrained ImageNet weights use.

Warning:
    The 100,000 test images have no public labels; they are in ``test_unlabeled/images/`` and not read here, so papers
    report ``val`` as the test result. Object boxes (``boxes/``, Pascal VOC XML: all of val, 544,546 train images) are
    not read either. 799 val images are byte-identical to train images of another class (``duplicates.txt``).

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("imagenet").meta["tasks"] == {Task.CLASSIFY}
    True
    >>> ImageNet.layout == {Split.TRAIN: "train", Split.VAL: "val"}
    True

References:
    - Russakovsky et al., "ImageNet Large Scale Visual Recognition Challenge", IJCV 2015.
      https://www.image-net.org/challenges/LSVRC/2012/ (non-commercial research and education only)
    - https://www.kaggle.com/c/imagenet-object-localization-challenge
"""

__all__ = [
    "ImageNet",
]

from mon.core.enums import Task
from mon.data.dataset import ClassFolderDataset, classification_layout, register_dataset


@register_dataset("imagenet", tasks={Task.CLASSIFY})
class ImageNet(ClassFolderDataset):
    """ImageNet (ILSVRC 2012): 1,281,167 train / 50,000 val images, 1,000 classes."""

    folder = "imagenet"
    layout = classification_layout("train", "val")
