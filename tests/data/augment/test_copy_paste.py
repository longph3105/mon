"""Tests for ``mon.data.augment.copy_paste`` (synthetic samples)."""

import pickle

import pytest
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

from mon.core.size import Size
from mon.data.augment.blending import GaussianBlend
from mon.data.augment.copy_paste import BatchCopyPaste, CopyPaste, MultiClassCopyPaste
from mon.data.augment.placement import PixelPlacement
from mon.data.augment.sources import ObjectList, PasteObject
from mon.data.loader import collate
from mon.data.structures import SampleMeta


def _square(label: int = 1, size: int = 8, value: float = 1.0) -> PasteObject:
    return PasteObject(torch.full((3, size, size), value), torch.ones(size, size), label=label)


def _fixed(x: float, y: float, h: float = 8) -> PixelPlacement:
    return PixelPlacement(height=h, x=x, y=y, anchor="top_left")


def _sample(h: int = 32, w: int = 32, masks: bool = True, dtype: torch.dtype = torch.uint8) -> dict:
    """One 10×10 object at (4, 4) with label 7."""
    m = torch.zeros(1, h, w, dtype=torch.bool)
    m[0, 4:14, 4:14] = True
    s = {
        "image" : tv_tensors.Image(torch.zeros(3, h, w, dtype=dtype)),
        "boxes" : tv_tensors.BoundingBoxes([[4.0, 4.0, 14.0, 14.0]], format="XYXY", canvas_size=(h, w)),
        "labels": torch.tensor([7]),
        "meta"  : SampleMeta(index=0, stem="x", orig_size=Size(h, w)),
    }
    if masks:
        s["masks"] = tv_tensors.Mask(m)
    return s


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# --- Basics ---

def test_pastes_pixels_and_appends_annotations():
    cp  = CopyPaste(ObjectList([_square()]), _fixed(20, 20), n_objects=1)
    s   = _sample()
    out = cp(s)
    assert out["labels"].tolist() == [7, 1]
    assert out["boxes"].tolist() == [[4.0, 4.0, 14.0, 14.0], [20.0, 20.0, 28.0, 28.0]]
    assert out["masks"].shape == (2, 32, 32) and int(out["masks"][1].sum()) == 64
    assert out["image"].dtype == torch.uint8 and int(out["image"][0, 24, 24]) == 255
    assert int(out["image"][0, 0, 0]) == 0 and out["meta"] is s["meta"]
    assert int(s["image"].max()) == 0 and s["labels"].tolist() == [7]  # input untouched


def test_creates_boxes_and_labels_for_unlabeled_images():
    out = CopyPaste(ObjectList([_square(3)]), _fixed(0, 0), n_objects=2)(
        {"image": tv_tensors.Image(torch.zeros(3, 16, 16))})
    assert out["labels"].tolist() == [3]  # the second paste covers the first entirely
    assert isinstance(out["boxes"], tv_tensors.BoundingBoxes) and out["boxes"].canvas_size == (16, 16)
    assert "masks" not in out


def test_p_and_zero_objects_leave_the_sample_alone():
    s = _sample()
    for cp in (CopyPaste(ObjectList([_square()]), p=0.0), CopyPaste(ObjectList([_square()]), n_objects=0)):
        out = cp(s)
        assert out is not s and torch.equal(out["image"], s["image"]) and out["labels"].tolist() == [7]


def test_seeded_generator_is_reproducible():
    def run(seed):
        cp = CopyPaste(ObjectList([_square(size=6)]), PixelPlacement(scale=(0.5, 2.0)), n_objects=(1, 4),
                       generator=_gen(seed))
        return cp(_sample())
    a, b = run(5), run(5)
    assert torch.equal(a["image"], b["image"]) and torch.equal(a["boxes"], b["boxes"])


# --- Occlusion ---

def test_occluded_mask_object_shrinks_and_fully_covered_is_dropped():
    partial = CopyPaste(ObjectList([_square(size=10)]), _fixed(4, 4, h=10), n_objects=1)
    s = _sample()
    s["boxes"] = tv_tensors.BoundingBoxes([[4.0, 4.0, 14.0, 14.0]], format="XYXY", canvas_size=(32, 32))
    out = partial(s)
    assert out["labels"].tolist() == [1]  # original fully covered: dropped

    half = CopyPaste(ObjectList([PasteObject(torch.ones(3, 10, 5), torch.ones(10, 5), label=1)]),
                     _fixed(4, 4, h=10), n_objects=1)
    out = half(_sample())
    assert out["labels"].tolist() == [7, 1]
    assert out["boxes"][0].tolist() == [9.0, 4.0, 14.0, 14.0]  # shrunk to the visible half
    assert int(out["masks"][0].sum()) == 50


def test_min_visible_drops_partly_covered():
    obj = PasteObject(torch.ones(3, 10, 7), torch.ones(10, 7), label=1)
    out = CopyPaste(ObjectList([obj]), _fixed(4, 4, h=10), n_objects=1, min_visible=0.5)(_sample())
    assert out["labels"].tolist() == [1]


def test_box_only_objects_use_coverage():
    s   = _sample(masks=False)
    out = CopyPaste(ObjectList([_square(size=10)]), _fixed(4, 4, h=10), n_objects=1)(s)
    assert out["labels"].tolist() == [1]
    obj = PasteObject(torch.ones(3, 10, 5), torch.ones(10, 5), label=1)
    out = CopyPaste(ObjectList([obj]), _fixed(4, 4, h=10), n_objects=1)(_sample(masks=False))
    assert out["boxes"][0].tolist() == [4.0, 4.0, 14.0, 14.0]  # box kept as it was
    out = CopyPaste(ObjectList([obj]), _fixed(4, 4, h=10), n_objects=1, masks=True)(_sample(masks=False))
    assert int(out["masks"][0].sum()) == 50  # rectangle minus the covered half


class _InOrder:
    """A source that returns its objects in order (deterministic occlusion order)."""

    def __init__(self, *objects: PasteObject) -> None:
        self.objects, self.i = objects, 0

    def draw(self, generator=None) -> PasteObject:
        obj, self.i = self.objects[self.i % len(self.objects)], self.i + 1
        return obj


def test_later_pastes_cover_earlier_ones():
    big   = _square(label=1, size=8)
    small = PasteObject(torch.zeros(3, 8, 4), torch.ones(8, 4), label=2)
    out   = CopyPaste(_InOrder(big, small), _fixed(20, 20), n_objects=2)(_sample())
    assert out["labels"].tolist() == [7, 1, 2]
    assert out["boxes"][1:].tolist() == [[24.0, 20.0, 28.0, 28.0], [20.0, 20.0, 24.0, 28.0]]
    assert int(out["masks"][1].sum()) == 32


def test_alpha_threshold_defines_the_label_mask():
    alpha = torch.zeros(8, 8)
    alpha[:, :4] = 0.9
    alpha[:, 4:] = 0.3
    obj = PasteObject(torch.ones(3, 8, 8), alpha, label=1)
    out = CopyPaste(ObjectList([obj]), _fixed(20, 20), n_objects=1)(_sample())
    assert out["boxes"][1].tolist() == [20.0, 20.0, 24.0, 28.0]
    assert int(out["image"][0, 22, 26]) == round(0.3 * 255)


# --- Placement handling ---

def test_clips_objects_at_the_border():
    place = PixelPlacement(height=8, x=28, y=-2, anchor="top_left", keep_inside=False)
    out = CopyPaste(ObjectList([_square()]), place, n_objects=1)(_sample())
    assert out["boxes"][1].tolist() == [28.0, 0.0, 32.0, 6.0]


def test_max_overlap_and_avoid_existing():
    cp = CopyPaste(ObjectList([_square()]), PixelPlacement(), n_objects=6, max_overlap=0.0, max_tries=50,
                   avoid_existing=True, generator=_gen(2))
    out = cp(_sample())
    boxes = out["boxes"].tolist()
    assert out["labels"].tolist()[0] == 7 and len(boxes) >= 3
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            assert min(a[2], b[2]) <= max(a[0], b[0]) or min(a[3], b[3]) <= max(a[1], b[1])


def test_rejecting_placement_pastes_nothing():
    out = CopyPaste(ObjectList([_square()]), lambda obj, canvas, g=None: None, n_objects=3)(_sample())
    assert out["labels"].tolist() == [7]


# --- Formats and keys ---

def test_keeps_box_format_and_dtypes():
    s = _sample()
    s["boxes"] = v2.ConvertBoundingBoxFormat("XYWH")(s["boxes"])
    s["masks"] = tv_tensors.Mask(s["masks"].to(torch.uint8))
    out = CopyPaste(ObjectList([_square()]), _fixed(20, 20), n_objects=1)(s)
    assert out["boxes"].format == tv_tensors.BoundingBoxFormat.XYWH
    assert out["boxes"].tolist() == [[4.0, 4.0, 10.0, 10.0], [20.0, 20.0, 8.0, 8.0]]
    assert out["masks"].dtype == torch.uint8


@pytest.mark.parametrize(("dtype", "top"), [(torch.uint8, 255), (torch.uint16, 65535), (torch.float32, 1.0)])
def test_image_dtypes(dtype, top):
    out = CopyPaste(ObjectList([_square()]), _fixed(20, 20), n_objects=1)(_sample(dtype=dtype))
    assert out["image"].dtype == dtype and out["image"][0, 24, 24].item() == top


def test_gray_image_and_gray_object():
    s = _sample()
    s["image"] = tv_tensors.Image(torch.zeros(1, 32, 32, dtype=torch.uint8))
    out = CopyPaste(ObjectList([_square()]), _fixed(20, 20), n_objects=1)(s)
    assert out["image"].shape == (1, 32, 32) and int(out["image"][0, 24, 24]) == 255
    gray = PasteObject(torch.ones(1, 8, 8), torch.ones(8, 8))
    out = CopyPaste(ObjectList([gray]), _fixed(20, 20), n_objects=1)(_sample())
    assert out["image"][:, 24, 24].tolist() == [255, 255, 255]


def test_semantic_and_instance_maps():
    s = _sample()
    sem = torch.zeros(1, 32, 32, dtype=torch.uint8)
    sem[0, 4:14, 4:14] = 7
    s["mask"], s["instances"] = tv_tensors.Mask(sem), tv_tensors.Mask(sem.clone().clamp(max=1).to(torch.int32))
    cp = CopyPaste(ObjectList([_square(label=1)]), _fixed(10, 10), n_objects=1, semantic_key="mask",
                   semantic_ids={1: 24}, instance_key="instances")
    out = cp(s)
    assert isinstance(out["mask"], tv_tensors.Mask) and out["mask"].dtype == torch.uint8
    assert int(out["mask"][0, 12, 12]) == 24 and int(out["mask"][0, 5, 5]) == 7
    assert int(out["instances"][0, 12, 12]) == 2 and out["instances"].dtype == torch.int32


def test_extra_keys_stay_aligned():
    s = _sample()
    s["iscrowd"], s["scores"] = torch.tensor([0]), torch.tensor([0.4])
    out = CopyPaste(ObjectList([_square()]), _fixed(20, 20), n_objects=1)(s)
    assert out["iscrowd"].tolist() == [0, 0] and out["scores"].tolist() == pytest.approx([0.4, 1.0])
    s["scores"] = torch.tensor([0.4, 0.5])
    with pytest.raises(ValueError, match="one entry per box"):
        CopyPaste(ObjectList([_square()]), _fixed(20, 20), n_objects=1)(s)


def test_object_transform_runs_per_object():
    obj = PasteObject(torch.ones(3, 8, 4), torch.ones(8, 4), label=1)
    cp  = CopyPaste(ObjectList([obj]), PixelPlacement(scale=1.0, x=20, y=20, anchor="top_left"), n_objects=1,
                    object_transform=v2.RandomRotation((90, 90), expand=True))
    out = cp(_sample())
    x1, y1, x2, y2 = out["boxes"][1].tolist()
    assert (x2 - x1, y2 - y1) == (8.0, 4.0)


def test_works_in_a_v2_pipeline_with_sanitize():
    pipe = v2.Compose([
        v2.RandomHorizontalFlip(p=1.0),
        CopyPaste(ObjectList([_square()]), _fixed(20, 20), GaussianBlend(1.0), n_objects=1),
        v2.SanitizeBoundingBoxes(labels_getter=lambda s: (s["labels"], s["masks"])),
    ])
    out = pipe(_sample())
    assert out["labels"].tolist() == [7, 1] and out["masks"].shape[0] == 2


def test_input_errors():
    cp = CopyPaste(ObjectList([_square()]))
    with pytest.raises(TypeError, match="dict"):
        cp(torch.zeros(3, 4, 4))
    with pytest.raises(TypeError, match="tv_tensors.Image"):
        cp({"image": torch.zeros(3, 4, 4)})
    s = _sample()
    del s["labels"]
    with pytest.raises(ValueError, match="no 'labels'"):
        cp(s)
    s = _sample()
    s["masks"] = tv_tensors.Mask(torch.zeros(2, 32, 32, dtype=torch.bool))
    with pytest.raises(ValueError, match="masks"):
        cp(s)


def test_argument_errors():
    src = ObjectList([_square()])
    with pytest.raises(TypeError, match="draw"):
        CopyPaste(object())  # type: ignore[arg-type]
    for kwargs in ({"p": 2}, {"max_tries": 0}, {"max_overlap": -1}, {"mask_threshold": 0},
                   {"min_visible": 2}, {"n_objects": (3, 1)}):
        with pytest.raises(ValueError):
            CopyPaste(src, **kwargs)


def test_picklable_for_workers():
    cp = CopyPaste(ObjectList([_square()]), _fixed(20, 20), n_objects=1)
    out = pickle.loads(pickle.dumps(cp))(_sample())
    assert out["labels"].tolist() == [7, 1]


# --- MultiClassCopyPaste ---

def test_multiclass_runs_every_transform():
    mc = MultiClassCopyPaste({
        "a": CopyPaste(ObjectList([_square(label=1)]), _fixed(0, 20), n_objects=1),
        "b": CopyPaste(ObjectList([_square(label=2)]), _fixed(20, 20), n_objects=1),
    }, generator=_gen(0))
    out = mc(_sample())
    assert sorted(out["labels"].tolist()) == [1, 2, 7]
    assert MultiClassCopyPaste([CopyPaste(ObjectList([_square()]))], p=0.0)(_sample())["labels"].tolist() == [7]
    with pytest.raises(TypeError, match="CopyPaste"):
        MultiClassCopyPaste([v2.Identity()])  # type: ignore[list-item]


# --- BatchCopyPaste ---

def test_batch_copy_paste_moves_objects_between_samples_and_collates():
    a, b = _sample(), _sample()
    a["image"] = tv_tensors.Image(torch.full((3, 32, 32), 100, dtype=torch.uint8))
    b["masks"] = tv_tensors.Mask(torch.zeros(0, 32, 32, dtype=torch.bool))
    b["boxes"] = tv_tensors.BoundingBoxes(torch.zeros(0, 4), format="XYXY", canvas_size=(32, 32))
    b["labels"] = torch.zeros(0, dtype=torch.int64)
    batch = BatchCopyPaste(generator=_gen(0))([a, b])
    assert batch["image"].shape == (2, 3, 32, 32)
    assert batch["labels"][1].tolist() == [7] and batch["boxes"][1].tolist() == [[4.0, 4.0, 14.0, 14.0]]
    assert int(batch["image"][1, 0, 8, 8]) == 100 and int(batch["image"][1, 0, 20, 20]) == 0
    assert batch["labels"][0].tolist() == [7]  # b had nothing to give


def test_batch_copy_paste_options():
    samples = [_sample(), _sample()]
    assert BatchCopyPaste(collate_fn=None)(samples[:1])[0]["labels"].tolist() == [7]
    out = BatchCopyPaste(p=0.0, collate_fn=None)(samples)
    assert [s["labels"].tolist() for s in out] == [[7], [7]]
    out = BatchCopyPaste(labels={3}, collate_fn=None)(samples)
    assert [s["labels"].tolist() for s in out] == [[7], [7]]
    with pytest.raises(TypeError, match="set by BatchCopyPaste"):
        BatchCopyPaste(n_objects=2)
    assert pickle.loads(pickle.dumps(BatchCopyPaste()))([_sample(), _sample()])["labels"][0].tolist() == [7]


def test_batch_copy_paste_collates_ragged_masks():
    a, b = _sample(), _sample()
    a["masks"] = tv_tensors.Mask(torch.cat([a["masks"], torch.zeros(1, 32, 32, dtype=torch.bool)]))
    a["masks"][1, 20:30, 20:30] = True
    a["boxes"] = tv_tensors.BoundingBoxes([[4.0, 4.0, 14.0, 14.0], [20.0, 20.0, 30.0, 30.0]], format="XYXY",
                                          canvas_size=(32, 32))
    a["labels"] = torch.tensor([7, 8])
    batch = BatchCopyPaste(p=0.0)([a, b])
    assert BatchCopyPaste().collate_fn is collate
    assert [m.shape[0] for m in batch["masks"]] == [2, 1]
