"""Data handling: files on disk → samples → batches.

Covers image/video/label I/O, sample structures (``tv_tensors``), datasets, transforms,
and data loaders. Image-processing algorithms live in ``mon.ops``, drawing in
``mon.plot``, metrics in ``mon.metrics``. Names are re-exported lazily (see ``mon.core``).

Submodules (kept in sync with the code by ``tests/test_namespaces.py``):

    ==========  =======================================================  ==========================================
    Module      Purpose                                                  Key names
    ==========  =======================================================  ==========================================
    augment     Copy-paste augmentation: paste objects into samples for  CopyPaste, CutoutPool, PixelPlacement,
                detection and segmentation.                              BEVPlacement, BatchCopyPaste
    dataset     Folder-based datasets declared by their on-disk layout.  FolderDataset, ImageFolder, DATASETS
    io          Read and write images and videos.                        read_image, write_image, VideoWriter
    labels      Read and write YOLO, VOC, and COCO box labels, and       read_yolo, read_voc, read_coco,
                read point labels.                                       read_points, write_yolo
    loader      Batching for dict samples and reproducible DataLoader    collate, create_dataloader
                construction.
    structures  Class definitions and per-sample metadata.               ClassList, ClassDef, SampleMeta
    transforms  Sample transforms missing from torchvision v2.           ApplyTo, PadToMultiple, ResizeToMultiple
    ==========  =======================================================  ==========================================
"""

from typing import TYPE_CHECKING

from mon.core._lazy import make_lazy

_SUBMODULES: tuple[str, ...] = ("augment", "dataset", "io", "labels", "loader", "structures", "transforms")

# Public name -> submodule. Keep in sync with each submodule's ``__all__``.
_EXPORTS: dict[str, str] = {
    # augment
    "AlphaBlend"           : "augment",
    "Anchor"               : "augment",
    "BEVPlacement"         : "augment",
    "BatchCopyPaste"       : "augment",
    "Blend"                : "augment",
    "Camera"               : "augment",
    "CopyPaste"            : "augment",
    "CutoutPool"           : "augment",
    "DatasetSource"        : "augment",
    "GaussianBlend"        : "augment",
    "HistogramMatch"       : "augment",
    "MultiClassCopyPaste"  : "augment",
    "ObjectList"           : "augment",
    "OriginalPlacement"    : "augment",
    "PasteObject"          : "augment",
    "PasteSource"          : "augment",
    "PixelPlacement"       : "augment",
    "Placement"            : "augment",
    "PoissonBlend"         : "augment",
    "extract_objects"      : "augment",
    "match_histograms"     : "augment",
    "BlurOutsideROI"       : "augment",
    "GroupFn"              : "augment",
    "InPlaceBank"          : "augment",
    "InPlaceCopyPaste"     : "augment",
    "fisheye8k_group"      : "augment",
    "ua_detrac_group"      : "augment",
    # dataset
    "DATASETS"             : "dataset",
    "ClassFolderDataset"   : "dataset",
    "FolderDataset"        : "dataset",
    "ImageFolder"          : "dataset",
    "Modality"             : "dataset",
    "ModalityKind"         : "dataset",
    "SharedImageDataset"   : "dataset",
    "SingleObjectDataset"  : "dataset",
    "classification_layout": "dataset",
    "counting_layout"      : "dataset",
    "detection_layout"     : "dataset",
    "paired_layout"        : "dataset",
    "register_dataset"     : "dataset",
    "shared_image_layout"  : "dataset",
    "single_object_layout" : "dataset",
    "unpaired_layout"      : "dataset",
    # io
    "VideoInfo"            : "io",
    "VideoWriter"          : "io",
    "iter_video_frames"    : "io",
    "read_image"           : "io",
    "to_numpy_hwc"         : "io",
    "video_info"           : "io",
    "write_image"          : "io",
    # labels
    "CocoAnnotations"      : "labels",
    "read_coco"            : "labels",
    "read_points"          : "labels",
    "read_voc"             : "labels",
    "read_yolo"            : "labels",
    "write_yolo"           : "labels",
    # loader
    "LIST_KEYS"            : "loader",
    "collate"              : "loader",
    "create_dataloader"    : "loader",
    # structures
    "ClassDef"             : "structures",
    "ClassList"            : "structures",
    "Sample"               : "structures",
    "SampleMeta"           : "structures",
    # transforms
    "ApplyTo"              : "transforms",
    "ClampPixels"          : "transforms",
    "MinMaxNormalize"      : "transforms",
    "PadToMultiple"        : "transforms",
    "ResizeToMultiple"     : "transforms",
    "crop_to"              : "transforms",
    "pad_to_multiple"      : "transforms",
}

# Literal list so static tools (mypy, pyright) see the re-exports; must equal sorted(_EXPORTS).
__all__ = [
    "AlphaBlend",
    "Anchor",
    "ApplyTo",
    "BEVPlacement",
    "BatchCopyPaste",
    "Blend",
    "BlurOutsideROI",
    "Camera",
    "ClampPixels",
    "ClassDef",
    "ClassFolderDataset",
    "ClassList",
    "CocoAnnotations",
    "CopyPaste",
    "CutoutPool",
    "DATASETS",
    "DatasetSource",
    "FolderDataset",
    "GaussianBlend",
    "GroupFn",
    "HistogramMatch",
    "ImageFolder",
    "InPlaceBank",
    "InPlaceCopyPaste",
    "LIST_KEYS",
    "MinMaxNormalize",
    "Modality",
    "ModalityKind",
    "MultiClassCopyPaste",
    "ObjectList",
    "OriginalPlacement",
    "PadToMultiple",
    "PasteObject",
    "PasteSource",
    "PixelPlacement",
    "Placement",
    "PoissonBlend",
    "ResizeToMultiple",
    "Sample",
    "SampleMeta",
    "SharedImageDataset",
    "SingleObjectDataset",
    "VideoInfo",
    "VideoWriter",
    "classification_layout",
    "collate",
    "counting_layout",
    "create_dataloader",
    "crop_to",
    "detection_layout",
    "extract_objects",
    "fisheye8k_group",
    "iter_video_frames",
    "match_histograms",
    "pad_to_multiple",
    "paired_layout",
    "read_coco",
    "read_image",
    "read_points",
    "read_voc",
    "read_yolo",
    "register_dataset",
    "shared_image_layout",
    "single_object_layout",
    "to_numpy_hwc",
    "ua_detrac_group",
    "unpaired_layout",
    "video_info",
    "write_image",
    "write_yolo",
]

__getattr__, __dir__ = make_lazy(__name__, _EXPORTS, _SUBMODULES, globals())


if TYPE_CHECKING:  # Real imports for type checkers and IDEs; never executed.
    from mon.data.augment.blending import (
        AlphaBlend, Blend, GaussianBlend, HistogramMatch, PoissonBlend, match_histograms,
    )
    from mon.data.augment.camera import Camera
    from mon.data.augment.copy_paste import BatchCopyPaste, CopyPaste, MultiClassCopyPaste
    from mon.data.augment.in_place import (
        BlurOutsideROI, GroupFn, InPlaceBank, InPlaceCopyPaste, fisheye8k_group, ua_detrac_group,
    )
    from mon.data.augment.placement import Anchor, BEVPlacement, OriginalPlacement, PixelPlacement, Placement
    from mon.data.augment.sources import (
        CutoutPool, DatasetSource, ObjectList, PasteObject, PasteSource, extract_objects,
    )
    from mon.data.dataset import (
        DATASETS, ClassFolderDataset, FolderDataset, ImageFolder, Modality, ModalityKind, SharedImageDataset,
        SingleObjectDataset, classification_layout, counting_layout, detection_layout, paired_layout,
        register_dataset, shared_image_layout, single_object_layout, unpaired_layout,
    )
    from mon.data.io import (
        VideoInfo, VideoWriter, iter_video_frames, read_image, to_numpy_hwc, video_info, write_image,
    )
    from mon.data.labels import CocoAnnotations, read_coco, read_points, read_voc, read_yolo, write_yolo
    from mon.data.loader import LIST_KEYS, collate, create_dataloader
    from mon.data.structures import ClassDef, ClassList, Sample, SampleMeta
    from mon.data.transforms import (
        ApplyTo, ClampPixels, MinMaxNormalize, PadToMultiple, ResizeToMultiple, crop_to, pad_to_multiple,
    )
