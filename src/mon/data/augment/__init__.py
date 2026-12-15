"""Copy-paste augmentation: paste objects into samples for detection and segmentation.

Copy-paste ("cut and paste") cuts objects out of some images and pastes them into others,
updating boxes, labels, and masks. It adds instances where data is thin (rare classes, small or
distant objects, crowds, objects at unusual positions or under unusual light) without labeling
anything new. Ghiasi et al. found that random placement with no context modeling is enough
when training at scale: +0.6 to +1.5 box AP on COCO over strong baselines, and the largest gains
on rare LVIS classes. This package covers that method and the CapAug-style extensions:

- objects from RGBA cutout files or from other samples' instance masks;
- placement by pixel ranges, at original positions, or in meters through a calibrated camera
  (bird's-eye view), so pasted objects get perspective-correct sizes;
- several classes, each with its own settings;
- alpha, Gaussian-feathered, Poisson, and histogram-matched blending;
- exact updates of occluded annotations;
- in-batch pasting as a ``collate_fn``;
- in-place pasting between frames of the same stationary camera.

Names are re-exported lazily (see ``mon.core``). Submodules (kept in sync with the code by
``tests/test_namespaces.py``):

    ==========  ===========================================================  ==========================================
    Module      Purpose                                                      Key names
    ==========  ===========================================================  ==========================================
    blending    How pasted pixels mix with the image: alpha,                 AlphaBlend, GaussianBlend, PoissonBlend,
                Gaussian-feathered alpha, Poisson, and histogram matching.   HistogramMatch
    camera      Pinhole camera over a flat ground plane, for placing         Camera
                objects in meters (bird's-eye view).
    copy_paste  Copy-paste transforms: paste objects into a sample and       CopyPaste, MultiClassCopyPaste,
                update its boxes, labels, and masks.                         BatchCopyPaste
    in_place    In-place copy-paste for stationary cameras: paste objects    InPlaceCopyPaste, InPlaceBank,
                from other frames where the same camera saw them.            BlurOutsideROI
    placement   Where pasted objects go and how big they are: pixel ranges,  PixelPlacement, BEVPlacement,
                original positions, or meters on the ground.                 OriginalPlacement
    sources     Objects to paste and where they come from: RGBA cutouts,     PasteObject, CutoutPool, DatasetSource,
                other samples' masks, fixed lists.                           ObjectList
    ==========  ===========================================================  ==========================================

How it fits together
--------------------

``CopyPaste(source, placement, blend)`` is a transform on mon's sample dicts. On each call it
pastes ``n_objects`` objects:

1. **Source:** draw a ``PasteObject`` (pixels, alpha matte, label) from a ``CutoutPool``
   (RGBA files), a ``DatasetSource`` (instances in another dataset), or an ``ObjectList``.
2. **Object transform:** optionally flip, rotate, or color-jitter the object (any v2 transform,
   ``object_transform=``).
3. **Placement:** pick its box (``PixelPlacement``, ``BEVPlacement``, ``OriginalPlacement``).
   Rejected draws (outside the view, too small, overlapping too much) are retried.
4. **Blend:** resize the object to the box and mix it in (``AlphaBlend``, ``GaussianBlend``,
   ``PoissonBlend``, ``HistogramMatch``).
5. **Annotations:** append the new objects, take covered pixels away from the objects
   underneath, and drop the ones that disappear.

Every part is a small class with one call signature (``PasteSource``, ``Placement``,
``Blend``), so you can swap in your own.

Quick start
-----------

1. Make cutouts once (RGBA PNGs, one folder per class)::

       uv run python tools/extract_cutouts.py coco --images $DATASETS_DIR/coco/train2017 \\
           --annotations instances_train2017.json --classes person car --out $DATA_DIR/cutouts/coco

2. Paste them in a training pipeline::

       from torchvision.transforms import v2
       from mon.data import ApplyTo
       from mon.data.augment import CopyPaste, CutoutPool, GaussianBlend, PixelPlacement

       pool = CutoutPool.from_folder("$DATA_DIR/cutouts/coco", classes=["person", "car"], balance=True)
       train_tf = v2.Compose([
           v2.RandomResizedCrop(640, scale=(0.5, 1.0)),
           v2.RandomHorizontalFlip(),
           CopyPaste(pool, PixelPlacement(height=(0.05, 0.4), relative=True), GaussianBlend((0.5, 1.5)),
                     n_objects=(1, 6), max_overlap=0.5, p=0.8),
           ApplyTo(["image"], v2.ColorJitter(0.2, 0.2)),
           v2.SanitizeBoundingBoxes(),
       ])

   The labels in ``pool`` must use the target dataset's class ids. ``classes=`` sets them by
   position, or pass the dataset's ``ClassList``.

Recipes
-------

**Pixel coordinates** (fixed camera, known object sizes): people 80–120 px tall, feet between
rows 600 and 1000, columns 500–1500, in 1920×1080 frames::

    CopyPaste(pool, PixelPlacement(height=(80, 120), x=(500, 1500), y=(600, 1000)), n_objects=(10, 20))

Use ``relative=True`` with fractions to make one setting fit every resolution, and
``keep_inside=False`` to allow objects cut by the image border.

**Meters (bird's-eye view)**: with a calibrated camera, sizes follow from distance. Here,
pedestrians 1.5–1.9 m tall stand 5–30 m ahead and up to 6 m to either side::

    cam = Camera.from_pose(fx=1000, fy=1000, cx=960, cy=540, height=1.5, pitch=2, image_size=(1080, 1920))
    CopyPaste(pool, BEVPlacement(cam, x=(-6, 6), y=(5, 30), height=(1.5, 1.9)), n_objects=(3, 8))

Resize-type transforms that run before ``CopyPaste`` change the intrinsics: pass
``cam.resized(new_size)``. Random crops and resizes break the calibration, so for BEV keep the
geometric transforms after ``CopyPaste``, or use a fixed resize. Find the visible ground with
``cam.image_to_ground`` on the bottom image corners, and the horizon with ``cam.horizon_row()``.

**Several classes**, each with its own sizes and counts::

    MultiClassCopyPaste({
        "person": CopyPaste(people, BEVPlacement(cam, x=(-6, 6), y=(5, 30), height=(1.5, 1.9))),
        "car"   : CopyPaste(cars,   BEVPlacement(cam, x=(-8, 8), y=(8, 50), height=(1.4, 1.8)), n_objects=(0, 2)),
    })

**The paper's method**: same-size crops, then objects from another image of the batch at their
original positions::

    train_tf = v2.Compose([v2.RandomResizedCrop(1024, scale=(0.1, 2.0)), v2.SanitizeBoundingBoxes()])
    loader   = create_dataloader(train_set, batch_size=8, collate_fn=BatchCopyPaste())

Or across the dataset as a per-sample transform: ``CopyPaste(DatasetSource(train_set),
PixelPlacement(scale=(0.5, 1.5)), n_objects=(1, 10))``.

**Stationary cameras** (traffic surveillance, fisheye): paste objects from other frames of the same
camera where they were seen, so place, size, and distortion are right without calibration
(``help(mon.data.augment.in_place)``)::

    bank = InPlaceBank(FishEye8K("train"), fisheye8k_group)
    FishEye8K("train", transform=v2.Compose([InPlaceCopyPaste(bank, n_per_class=3), ...]))

**Lighting mismatch** (daytime cutouts into night or low-light images): wrap the blend in
``HistogramMatch``, which maps each object's colors to its surroundings, for example
``HistogramMatch(GaussianBlend(1.0), strength=(0.5, 1.0))``. Or follow ``CopyPaste`` with the
same low-light synthesis you apply to the image, so pasted and original pixels degrade
together.

Tuning and pitfalls
-------------------

- **Count:** start around 1–5 objects per image with ``p`` of 0.5–1.0. Crowding every image
  shifts the class priors and the object-count statistics the detector learns.
- **Scale:** match the sizes the detector must find. Pasting very large objects into small
  images mostly teaches it to find cutout edges.
- **Edges:** polygon masks give jagged cut lines that a network can learn as a shortcut;
  ``GaussianBlend`` (σ about 0.5–2 px) or ``object_transform`` with a small blur hides them.
- **Order:** apply ``CopyPaste`` after geometric transforms that fix the final size (sharper
  objects, exact sizes) and before ``Normalize`` and photometric transforms (shared color
  statistics). Follow it with ``SanitizeBoundingBoxes`` when later crops can cut boxes.
- **Occlusion:** ``min_visible=0`` (default) drops only fully covered objects, as in the
  paper. Raising it drops heavily covered ones too, but their visible pixels then stay
  unlabeled. Use ``max_overlap`` and ``avoid_existing`` to keep pastes off the real objects.
- **Evaluation:** use copy-paste for training only, never on validation or test data.
- **Leakage:** cut objects for training from training images only, or test objects leak into
  training.
- **Paired restoration data:** paste the same objects into the input and the target, or not at
  all. This package changes only ``image_key``, so it is meant for detection and segmentation
  samples.
- **Reproducibility:** with ``generator=None`` every draw uses torch's global RNG, which
  ``seed_everything`` and ``create_dataloader`` seed per worker.

References:
    - Ghiasi et al., "Simple Copy-Paste is a Strong Data Augmentation Method for Instance
      Segmentation", CVPR 2021. https://arxiv.org/abs/2012.07177
    - Dwibedi et al., "Cut, Paste and Learn: Surprisingly Easy Synthesis for Instance Detection",
      ICCV 2017. https://arxiv.org/abs/1708.01642
    - Otgonbold et al., "Simple In-place Data Augmentation for Surveillance Object Detection", CVPRW 2024.
      https://doi.org/10.1109/CVPRW63382.2024.00716
    - Dvornik et al., "Modeling Visual Context is Key to Augmenting Object Detection Datasets",
      ECCV 2018. https://arxiv.org/abs/1807.07428
    - Pérez et al., "Poisson Image Editing", SIGGRAPH 2003. https://doi.org/10.1145/1201775.882269
"""

from typing import TYPE_CHECKING

from mon.core._lazy import make_lazy

_SUBMODULES: tuple[str, ...] = ("blending", "camera", "copy_paste", "in_place", "placement", "sources")

# Public name -> submodule. Keep in sync with each submodule's ``__all__``.
_EXPORTS: dict[str, str] = {
    # blending
    "AlphaBlend"         : "blending",
    "Blend"              : "blending",
    "GaussianBlend"      : "blending",
    "HistogramMatch"     : "blending",
    "PoissonBlend"       : "blending",
    "match_histograms"   : "blending",
    # camera
    "Camera"             : "camera",
    # copy_paste
    "BatchCopyPaste"     : "copy_paste",
    "CopyPaste"          : "copy_paste",
    "MultiClassCopyPaste": "copy_paste",
    # in_place
    "BlurOutsideROI"       : "in_place",
    "GroupFn"              : "in_place",
    "InPlaceBank"          : "in_place",
    "InPlaceCopyPaste"     : "in_place",
    "fisheye8k_group"      : "in_place",
    "ua_detrac_group"      : "in_place",
    # placement
    "Anchor"             : "placement",
    "BEVPlacement"       : "placement",
    "OriginalPlacement"  : "placement",
    "PixelPlacement"     : "placement",
    "Placement"          : "placement",
    # sources
    "CutoutPool"         : "sources",
    "DatasetSource"      : "sources",
    "ObjectList"         : "sources",
    "PasteObject"        : "sources",
    "PasteSource"        : "sources",
    "extract_objects"    : "sources",
}

# Literal list so static tools (mypy, pyright) see the re-exports; must equal sorted(_EXPORTS).
__all__ = [
    "AlphaBlend",
    "Anchor",
    "BEVPlacement",
    "BatchCopyPaste",
    "Blend",
    "BlurOutsideROI",
    "Camera",
    "CopyPaste",
    "CutoutPool",
    "DatasetSource",
    "GaussianBlend",
    "GroupFn",
    "HistogramMatch",
    "InPlaceBank",
    "InPlaceCopyPaste",
    "MultiClassCopyPaste",
    "ObjectList",
    "OriginalPlacement",
    "PasteObject",
    "PasteSource",
    "PixelPlacement",
    "Placement",
    "PoissonBlend",
    "extract_objects",
    "fisheye8k_group",
    "match_histograms",
    "ua_detrac_group",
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
