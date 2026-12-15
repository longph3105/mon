"""Tests for ``mon.data.augment.sources`` (synthetic tensors and tiny files in ``tmp_path``)."""

import pickle

import pytest
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

from mon.data.augment.sources import CutoutPool, DatasetSource, ObjectList, PasteObject, extract_objects
from mon.data.io import write_image
from mon.data.structures import ClassDef, ClassList


def _rgba(h: int = 10, w: int = 8, box: tuple[int, int, int, int] = (2, 1, 6, 9)) -> torch.Tensor:
    x1, y1, x2, y2 = box
    out = torch.zeros(4, h, w, dtype=torch.uint8)
    out[:3, y1:y2, x1:x2] = 180
    out[3, y1:y2, x1:x2] = 255
    return out


# --- PasteObject ---

def test_from_rgba_scales_and_crops():
    obj = PasteObject.from_rgba(_rgba(), label=2)
    assert obj.size.hw == (8, 4) and obj.label == 2
    assert obj.image.dtype == torch.float32 and torch.allclose(obj.image, torch.full_like(obj.image, 180 / 255))
    assert torch.equal(obj.alpha, torch.ones(8, 4))


def test_from_rgba_gray_alpha_and_uint16():
    x = torch.zeros(2, 4, 4, dtype=torch.uint16)
    x[0], x[1, 1:3, 1:3] = 65535, 65535
    obj = PasteObject.from_rgba(x)
    assert obj.image.shape == (1, 2, 2) and float(obj.image.max()) == 1.0


def test_from_rgba_rejects_missing_or_empty_alpha():
    with pytest.raises(ValueError, match="alpha channel"):
        PasteObject.from_rgba(torch.zeros(3, 4, 4))
    with pytest.raises(ValueError, match="all-zero"):
        PasteObject.from_rgba(torch.zeros(4, 4, 4))


def test_from_mask_records_origin():
    image = torch.arange(3 * 10 * 20, dtype=torch.float32).reshape(3, 10, 20) / 600
    mask  = torch.zeros(10, 20, dtype=torch.bool)
    mask[5:10, 10:15] = True
    obj = PasteObject.from_mask(image, mask, label=4)
    assert obj.origin == (0.5, 0.5, 0.75, 1.0)
    assert torch.equal(obj.image, image[:, 5:10, 10:15])


def test_from_mask_errors():
    with pytest.raises(ValueError, match="empty"):
        PasteObject.from_mask(torch.rand(3, 4, 4), torch.zeros(4, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="does not match"):
        PasteObject.from_mask(torch.rand(3, 4, 4), torch.ones(5, 4, dtype=torch.bool))


def test_validation():
    with pytest.raises(ValueError, match="image"):
        PasteObject(torch.ones(2, 3, 3), torch.ones(3, 3))
    with pytest.raises(ValueError, match="alpha"):
        PasteObject(torch.ones(3, 3, 3), torch.ones(2, 3))
    with pytest.raises(ValueError, match="label"):
        PasteObject(torch.ones(3, 3, 3), torch.ones(3, 3), label=-1)


def test_cropped_updates_origin():
    alpha = torch.zeros(4, 4)
    alpha[2:, 2:] = 1
    obj = PasteObject(torch.ones(3, 4, 4), alpha, origin=(0.0, 0.0, 0.5, 0.5)).cropped()
    assert obj.size.hw == (2, 2) and obj.origin == (0.25, 0.25, 0.5, 0.5)


def test_transformed_moves_alpha_and_skips_mask_for_photometric():
    alpha = torch.zeros(4, 6)
    alpha[:, :2] = 1
    obj = PasteObject(torch.rand(3, 4, 6), alpha)
    flipped = obj.transformed(v2.RandomHorizontalFlip(p=1.0))
    assert flipped.size.hw == (4, 2)  # re-cropped after the flip
    dark = obj.transformed(v2.ColorJitter(brightness=(0.0, 0.0)))
    assert float(dark.image.max()) == 0.0 and torch.equal(dark.alpha, torch.ones(4, 2))


# --- CutoutPool ---

def test_cutout_pool_loads_caches_and_draws(tmp_path):
    paths = [write_image(_rgba(), tmp_path / f"{i}.png") for i in range(3)]
    pool  = CutoutPool(paths, labels=[0, 1, 2])
    g     = torch.Generator().manual_seed(0)
    labels = {pool.draw(g).label for _ in range(30)}
    assert labels == {0, 1, 2} and len(pool._cache) == 3
    assert pool[1] is pool[1]
    assert pickle.loads(pickle.dumps(pool)).paths == pool.paths


def test_cutout_pool_weights(tmp_path):
    paths = [write_image(_rgba(), tmp_path / f"{i}.png") for i in range(2)]
    pool  = CutoutPool(paths, labels=[0, 1], weights=[0.0, 1.0])
    assert {pool.draw().label for _ in range(10)} == {1}


def test_cutout_pool_opaque(tmp_path):
    path = write_image(torch.full((3, 5, 7), 9, dtype=torch.uint8), tmp_path / "rgb.png")
    with pytest.raises(ValueError, match="no alpha"):
        CutoutPool([path])[0]
    assert CutoutPool([path], opaque_ok=True)[0].size.hw == (5, 7)


def test_cutout_pool_from_folder(tmp_path):
    for name, n in (("person", 3), ("car", 1)):
        for i in range(n):
            write_image(_rgba(), tmp_path / name / f"{i}.png")
    (tmp_path / "person" / ".hidden.png").write_bytes(b"")
    pool = CutoutPool.from_folder(tmp_path, classes=["person", "car"], balance=True)
    assert len(pool) == 4 and pool.labels == [0, 0, 0, 1]
    assert pool.weights is not None and torch.allclose(pool.weights[:3].sum(), pool.weights[3:].sum())
    classes = ClassList([ClassDef("car", 5), ClassDef("person", 2)])
    assert sorted(set(CutoutPool.from_folder(tmp_path, classes).labels)) == [2, 5]
    assert len(CutoutPool.from_folder(tmp_path)) == 4
    with pytest.raises(FileNotFoundError):
        CutoutPool.from_folder(tmp_path, classes=["bus"])


def test_cutout_pool_argument_errors(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        CutoutPool([])
    with pytest.raises(ValueError, match="labels"):
        CutoutPool(["a.png", "b.png"], labels=[0])
    with pytest.raises(ValueError, match="weights"):
        CutoutPool(["a.png"], weights=[0.0])


# --- ObjectList ---

def test_object_list_without_replacement_cycles():
    objs   = [PasteObject(torch.ones(3, 1, 1), torch.ones(1, 1), label=i) for i in range(4)]
    source = ObjectList(objs, replace=False)
    g      = torch.Generator().manual_seed(3)
    first, second = [source.draw(g).label for _ in range(4)], [source.draw(g).label for _ in range(4)]
    assert sorted(first) == sorted(second) == [0, 1, 2, 3]


# --- extract_objects and DatasetSource ---

def _det_sample(with_masks: bool = True) -> dict:
    masks = torch.zeros(3, 12, 12, dtype=torch.uint8)
    masks[0, 0:4, 0:4] = 1
    masks[1, 6:12, 6:12] = 1
    masks[2, 5, 5] = 1  # one pixel
    sample = {
        "image" : tv_tensors.Image(torch.randint(0, 255, (3, 12, 12), dtype=torch.uint8)),
        "boxes" : tv_tensors.BoundingBoxes([[0, 0, 4, 4], [6, 6, 12, 12], [5, 5, 6, 6]], format="XYXY",
                                           canvas_size=(12, 12)),
        "labels": torch.tensor([1, 2, 1]),
    }
    if with_masks:
        sample["masks"] = tv_tensors.Mask(masks)
    return sample


def test_extract_objects_from_masks():
    objs = extract_objects(_det_sample(), min_area=2)
    assert [o.label for o in objs] == [1, 2] and objs[1].origin == (0.5, 0.5, 1.0, 1.0)
    assert [o.label for o in extract_objects(_det_sample(), labels={1})] == [1, 1]


def test_extract_objects_from_boxes():
    sample = _det_sample(with_masks=False)
    with pytest.raises(KeyError, match="use_boxes"):
        extract_objects(sample)
    sample["boxes"] = v2.ConvertBoundingBoxFormat("CXCYWH")(sample["boxes"])
    objs = extract_objects(sample, use_boxes=True)
    assert [o.size.hw for o in objs] == [(4, 4), (6, 6), (1, 1)]


def test_extract_objects_label_count_mismatch():
    sample = _det_sample()
    sample["labels"] = torch.tensor([1])
    with pytest.raises(ValueError, match="entries"):
        extract_objects(sample)


def test_dataset_source_draws_and_gives_up():
    source = DatasetSource([_det_sample()], labels={2}, min_area=1)
    assert source.draw().label == 2
    with pytest.raises(RuntimeError, match="no usable"):
        DatasetSource([_det_sample()], labels={9}, max_tries=2).draw()
    with pytest.raises(TypeError, match="unknown"):
        DatasetSource([_det_sample()], image="img")
