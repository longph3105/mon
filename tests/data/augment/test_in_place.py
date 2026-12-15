"""Tests for ``mon.data.augment.in_place`` (a tiny synthetic FishEye8K in ``tmp_path``)."""

import pickle

import pytest
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

from mon.core.size import Size
from mon.data.augment.in_place import (
    BlurOutsideROI, InPlaceBank, InPlaceCopyPaste, fisheye8k_group, ua_detrac_group,
)
from mon.data.dataset import FolderDataset, detection_layout
from mon.data.io import write_image
from mon.data.structures import SampleMeta

H, W = 40, 80

# stem -> (gray level, [(class, x1, y1, x2, y2)])
FRAMES = {
    "camera3_A_0": (10, [(2, 0, 0, 8, 8)]),
    "camera3_A_1": (60, [(2, 4, 4, 12, 12), (2, 20, 0, 30, 10), (1, 40, 20, 48, 28)]),
    "camera3_M_2": (90, [(2, 60, 20, 72, 36), (1, 42, 22, 50, 30)]),
    "camera3_N_3": (200, [(2, 30, 30, 38, 38)]),
    "camera5_A_4": (250, [(0, 10, 10, 30, 30)]),
}


class _Det(FolderDataset):
    layout = detection_layout("train")


@pytest.fixture
def root(tmp_path):
    for stem, (level, boxes) in FRAMES.items():
        write_image(torch.full((3, H, W), level, dtype=torch.uint8), tmp_path / "train" / "images" / f"{stem}.png")
        rows = [f"{c} {(x1 + x2) / 2 / W} {(y1 + y2) / 2 / H} {(x2 - x1) / W} {(y2 - y1) / H}"
                for c, x1, y1, x2, y2 in boxes]
        label = tmp_path / "train" / "labels" / f"{stem}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("\n".join(rows) + "\n")
    return tmp_path


@pytest.fixture
def ds(root):
    return _Det("train", root=root)


def _added(out) -> list[tuple[int, ...]]:
    """Boxes after the first (original) one, as ``(class, x1, y1, x2, y2)``."""
    return sorted((int(c), *map(int, b)) for c, b in zip(out["labels"][1:], out["boxes"][1:].tolist(), strict=True))


# --- Groups ---

def test_groups():
    assert fisheye8k_group("camera12_E_5") == "camera12_day" != fisheye8k_group("camera12_N_5")
    for fn in (fisheye8k_group, ua_detrac_group):
        with pytest.raises(ValueError, match="stem"):
            fn("photo")


# --- Bank ---

def test_bank_indexes_labels_without_reading_images(ds, monkeypatch):
    monkeypatch.setattr("mon.data.dataset.read_image", lambda *a, **k: pytest.fail("decoded an image"))
    bank = InPlaceBank(ds, fisheye8k_group)
    assert bank.groups == ["camera3_day", "camera3_night", "camera5_day"] and len(bank) == 8
    assert bank.counts() == {0: 1, 1: 2, 2: 5} and bank.counts("camera3_night") == {2: 1}
    own = bank.candidates("camera3_A_1")
    assert {k: len(v.frames) for k, v in own.items()} == {1: 1, 2: 2}  # without the frame's own objects


def test_bank_indices_limit_the_sources(ds):
    assert InPlaceBank(ds, fisheye8k_group, indices=[0]).counts() == {2: 1}


def test_bank_rejects_transforms_and_empty_data(ds, root):
    with pytest.raises(ValueError, match="no transform"):
        InPlaceBank(_Det("train", root=root, transform=v2.Identity()), fisheye8k_group)
    with pytest.raises(ValueError, match="no labeled"):
        InPlaceBank(ds, fisheye8k_group, indices=[])


# --- InPlaceCopyPaste ---

def test_pastes_at_the_original_place_from_the_same_camera_and_time(ds):
    out = InPlaceCopyPaste(InPlaceBank(ds, fisheye8k_group), n_per_class=10)(ds[0])
    added = _added(out)
    # (2, 4, 4, 12, 12) overlaps the original box; the two bikes overlap each other, so one is taken.
    assert (2, 4, 4, 12, 12) not in added and (2, 30, 30, 38, 38) not in added  # night stays out
    assert [a for a in added if a[0] == 2] == [(2, 20, 0, 30, 10), (2, 60, 20, 72, 36)]
    assert sum(a[0] == 1 for a in added) == 1 and not any(a[0] == 0 for a in added)  # no bus from camera 5
    image = out["image"]
    assert int(image[0, 5, 25]) == 60 and int(image[0, 30, 65]) == 90  # pixels of the source frames
    assert int(image[0, 39, 0]) == 10 and out["boxes"][0].tolist() == [0.0, 0.0, 8.0, 8.0]


def test_counts_per_class(ds):
    bank = InPlaceBank(ds, fisheye8k_group)
    assert len(_added(InPlaceCopyPaste(bank, 1)(ds[0]))) == 2  # one per class
    only = _added(InPlaceCopyPaste(bank, {2: 1})(ds[0]))
    assert len(only) == 1 and only[0][0] == 2
    assert _added(InPlaceCopyPaste(bank, 0)(ds[0])) == [] == _added(InPlaceCopyPaste(bank, 3, p=0.0)(ds[0]))


def test_max_overlap_allows_more(ds):
    out = InPlaceCopyPaste(InPlaceBank(ds, fisheye8k_group), {2: 10}, max_overlap=0.5)(ds[0])
    assert (2, 4, 4, 12, 12) in _added(out)  # shares 25% with the original


def test_never_overlaps_and_is_reproducible():
    g = torch.Generator().manual_seed(0)
    samples = []
    for i in range(6):
        xy    = torch.rand(30, 2, generator=g) * torch.tensor([80.0, 80.0])
        boxes = torch.cat([xy, xy + 4 + 16 * torch.rand(30, 2, generator=g)], dim=1)
        samples.append({
            "image" : tv_tensors.Image(torch.full((3, 100, 100), i, dtype=torch.uint8)),
            "boxes" : tv_tensors.BoundingBoxes(boxes if i else boxes[:1], format="XYXY", canvas_size=(100, 100)),
            "labels": torch.randint(0, 3, (30 if i else 1,), generator=g),
            "meta"  : SampleMeta(index=i, stem=f"s_img{i}", orig_size=Size(100, 100)),
        })
    bank = InPlaceBank(samples, ua_detrac_group)

    def run():
        return InPlaceCopyPaste(bank, 10, generator=torch.Generator().manual_seed(1))(samples[0])

    out = run()
    b   = out["boxes"].as_subclass(torch.Tensor)
    lo  = torch.maximum(b[:, None, :2], b[None, :, :2])
    hi  = torch.minimum(b[:, None, 2:], b[None, :, 2:])
    inter = (hi - lo).clamp_min(0).prod(-1).fill_diagonal_(0)
    assert len(b) > 5 and float(inter.max()) == 0
    assert torch.equal(run()["boxes"], out["boxes"]) and torch.equal(run()["image"], out["image"])


def test_masks_paste_only_the_object():
    def sample(i, value, box):
        mask = torch.zeros(1, 20, 20, dtype=torch.bool)
        x1, y1, x2, y2 = box
        mask[0, y1:y2, x1:(x1 + x2) // 2] = True  # left half of the box
        return {
            "image" : tv_tensors.Image(torch.full((3, 20, 20), value, dtype=torch.uint8)),
            "boxes" : tv_tensors.BoundingBoxes([list(map(float, box))], format="XYXY", canvas_size=(20, 20)),
            "labels": torch.tensor([0]), "masks": tv_tensors.Mask(mask),
            "meta"  : SampleMeta(index=i, stem=f"s_img{i}"),
        }
    samples = [sample(0, 0, (0, 0, 4, 4)), sample(1, 100, (10, 10, 18, 18))]
    out = InPlaceCopyPaste(InPlaceBank(samples, ua_detrac_group), 1)(samples[0])
    assert int(out["image"][0, 12, 11]) == 100 and int(out["image"][0, 12, 16]) == 0
    assert out["boxes"][1].tolist() == [10.0, 10.0, 14.0, 18.0] and int(out["masks"][1].sum()) == 32


def test_unknown_camera_is_unchanged_and_resized_input_raises(ds):
    cp = InPlaceCopyPaste(InPlaceBank(ds, fisheye8k_group, indices=[4]), 3)
    assert _added(cp(ds[0])) == []
    with pytest.raises(ValueError, match="before geometric"):
        cp(v2.Resize((20, 40))(ds[0]))


def test_argument_errors(ds):
    bank = InPlaceBank(ds, fisheye8k_group)
    for kwargs in ({"n_per_class": -1}, {"p": 2}, {"max_overlap": 2}, {"min_size": 0}):
        with pytest.raises(ValueError):
            InPlaceCopyPaste(bank, **kwargs)
    with pytest.raises(TypeError, match="set by"):
        InPlaceCopyPaste(bank, placement=None)


def test_works_as_dataset_transform_and_pickles(root, ds):
    tf  = v2.Compose([InPlaceCopyPaste(InPlaceBank(ds, fisheye8k_group), 3), v2.Resize((20, 40))])
    out = pickle.loads(pickle.dumps(_Det("train", root=root, transform=tf)))[0]
    assert out["image"].shape == (3, 20, 40) and len(out["labels"]) == 4


# --- BlurOutsideROI ---

def test_blur_keeps_the_region_and_changes_the_rest():
    torch.manual_seed(0)
    s = {
        "image" : tv_tensors.Image(torch.randint(0, 256, (3, 40, 40), dtype=torch.uint8)),
        "boxes" : tv_tensors.BoundingBoxes([[10.0, 10.0, 20.0, 20.0], [20.0, 20.0, 30.0, 30.0]], format="XYXY",
                                           canvas_size=(40, 40)),
        "labels": torch.tensor([0, 0]),
        "meta"  : SampleMeta(index=0, stem="s_img0"),
    }
    bank = InPlaceBank([s], ua_detrac_group)
    blur = BlurOutsideROI(bank, sigma=3)
    out  = blur(s)["image"]
    assert isinstance(out, tv_tensors.Image) and out.dtype == torch.uint8
    for y, x in ((10, 10), (15, 15), (25, 25)):
        assert torch.equal(out[:, y, x], s["image"][:, y, x])
    roi = blur.roi("s", Size(40, 40))
    assert not bool(roi[12, 28])  # hull, not bounding rectangle
    assert float(out[:, ~roi].float().std()) < 0.5 * float(s["image"][:, ~roi].float().std())
    assert int(BlurOutsideROI(bank, margin=3).roi("s", Size(40, 40)).sum()) > int(roi.sum())
    with pytest.raises(ValueError, match="sigma"):
        BlurOutsideROI(bank, sigma=0)
