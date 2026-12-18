# Data

Part of the `code/mon/` rules ([`AGENTS.md`](../AGENTS.md), Routing), in addition to [`rules/general.md`](general.md). API details live in the docstrings (`help(mon.data)`); dataset IDs and layouts live in [`data/rules/datasets.md`](../../../data/rules/datasets.md), and the catalog in [`data/docs/datasets.md`](../../../data/docs/datasets.md).

## Paths

`mon` never hardcodes data paths; it reads environment variables (print them with `uv run python -m mon.core.path`):

| Variable       | Meaning                               | Default              |
| -------------- | ------------------------------------- | -------------------- |
| `DATA_DIR`     | Data root                             | none (required)      |
| `DATASETS_DIR` | Extracted datasets, one folder per ID | `$DATA_DIR/datasets` |
| `ZOO_DIR`      | Pretrained weights                    | `$DATA_DIR/zoo`      |
| `RUNS_DIR`     | Run outputs (created when needed)     | `$DATA_DIR/runs`     |

## Datasets

- **ID:** Each dataset has one ID (e.g., `lol_v1`), used for both its folder (`$DATASETS_DIR/lol_v1/`) and its registry name.
- **Registry:** `DATASETS` maps IDs to dataset classes; the first lookup imports `mon.data.zoo`, which registers them all. `DATASETS.build("lol_v1", "test")` equals `LOLv1("test")`; `DATASETS.names(tasks=Task.LLE)` lists IDs by task.
- **Layouts (one per task family):**
  - Paired image restoration (low-light, denoising, …): inputs in `<split>/images/`, ground truth in `<split>/targets/`, paired by filename.
  - Multi-exposure sequences (`sice`): one folder of exposures per scene and one target per scene; `FolderDataset.pair_key` maps each input to its target's name.
  - Unpaired test sets (`unpaired_layout`: `<split>/images/` only): grouped under one folder ID, `unpaired_lol/<set>/`, and registered per set (`dicm`, `fusion`, `lime`, `mef`, `npe`, `vv`), because papers report them separately.
  - Image classification (`cifar10`, `cifar100`, `mnist`, `fashion_mnist`): `<split>/<class>/<index>.png` plus `classes.txt` listing class names in label-ID order; classes subclass `ClassFolderDataset` with `classification_layout(...)`.
  - Shared images (`lvis`, `visdrone2019_vid`): no images of their own; `<split>/images.txt` names them in another dataset, which must be extracted next to this one. Classes subclass `SharedImageDataset` with `shared_image_layout(...)` and set `image_source`.
  - Single-object tracking (`visdrone2019_sot`, `uavdt_sot`): `<split>/seq/<seq>/img/` plus `groundtruth.txt`. Classes subclass `SingleObjectDataset` with `single_object_layout(...)`; set `fully_labelled = False` when only the first frame's box is published.
  - Crowd counting (`dronecrowd`, `dronergbt`, `visdrone2020_cc`): `<split>/images/` and `<split>/points/` (`x y` per person, in pixels), with `counting_layout(...)`.
  - Other layouts: `layout` built from `Modality(dir, kind)`, where `kind` is `image`, `mask`, `depth`, `yolo`, `voc`, or `points`.
- **Options:** `root=` loads a copy outside `DATASETS_DIR`; `on_missing="skip"` drops samples with a missing file instead of raising.

## Samples

- A sample is a plain dict: `{"image", "target", "meta"}` for paired sets, `{"image", "label", "meta"}` for classification, and `{"image", "points", "meta"}` for crowd counting.
- Image-like values are `torchvision.tv_tensors` (`Image`, `Mask`), kept as stored on disk: 8-bit files load as `uint8`, 16-bit as `uint16`, and nothing is scaled.
- `meta` is a `SampleMeta`: index, stem, split, source paths, and `orig_size` (the size before transforms).
- **Points:** `points` is a `KeyPoints` `[N, 2]` in pixels, one per person, so the count is `len(sample["points"])`.
- **Single-object tracking:** Samples are frames with the target's box (label 0); `sequences()` groups sample indices by sequence, and `target_boxes(seq)` returns a sequence's boxes.
- **Classification:** `label` is a scalar `int64`; `meta.stem` is `"<class>/<index>"` (`<index>`: position in the upstream split). MNIST and Fashion-MNIST load as single-channel grayscale (`image_mode = "gray"`), CIFAR as RGB. CIFAR-100 contains 26 groups of byte-identical images, some with conflicting labels (`mon.data.zoo.cifar`).

## Transforms

- Transforms are `torchvision.transforms.v2` and act on the whole sample dict.
- A v2 photometric transform (color jitter, noise) changes *every* `Image` in the sample, the target included.
- Helpers in `mon.data.transforms`: `ApplyTo(keys, t)` (apply `t` to some keys only), `ResizeToMultiple(n)` (resize to multiples of a stride, for training), `PadToMultiple(n)` (pad bottom and right, for inference), `MinMaxNormalize()` (scale each image to `[0, 1]` by its own range, for depth, RAW, or HDR).
- Copy-paste augmentation lives in `mon.data.augment` (`help(mon.data.augment)`): `CopyPaste` is a transform on the whole sample dict that changes only `image` (not `target`), so it is for detection and segmentation samples, not paired restoration. Put it after the geometric transforms that fix the final size and before `Normalize`, photometric transforms, and `SanitizeBoundingBoxes`. Instance masks, when present, are `masks` (`Mask` `[N, H, W]`, aligned with `boxes`).
- `InPlaceCopyPaste` and `BlurOutsideROI` (stationary cameras) are the exception to that order: they need the stored pixel positions, so put them before every geometric transform.

## Loaders

- `create_dataloader` wraps `torch.utils.data.DataLoader` with `mon`'s `collate` and a seeded generator.
- `collate` stacks same-shape tensors into `[B, …]`; `meta`, boxes, labels, `points`, and instance `masks` stay per-sample lists, and classification `label` stacks into a `[B]` tensor.
- With `seed=None` (default) the loader draws its seed from torch's global RNG, so `seed_everything(seed)` alone makes the shuffle order and worker RNGs reproducible; `seed=` fixes them independently.
- `ImageFolder` loads images outside the registry (a folder, a file, or a list of files): it searches subfolders, skips hidden files (such as macOS `._*`), and stores each path relative to the folder in `meta.stem`.

## Inference

- `pad_to_multiple(x, n)` reflect-pads to a stride multiple and returns the original size; `crop_to(pred, size)` crops back. With `PadToMultiple` in the transform, crop with `meta.orig_size`.
- `mon predict` pads inputs to the model's `input_multiple`, fits zero-shot models per image, saves outputs clamped to `[0, 1]` with the resolved configuration, and writes to `$RUNS_DIR/predict/<model>/<weights>/<data>/` (`<weights>` is `zero_shot` for a per-image fit; `run_dir=` overrides). `PredictConfig` lists every key.
- `mon evaluate` pairs predictions with targets by stem and writes `metrics.csv` and `metrics.yaml` to the matching `runs/eval/<model>/<weights>/<data>/` (or into the prediction folder when it lies outside `runs/predict/`; `output_dir=` overrides). `gt_mean=true` adds the GT-mean protocol. Run folders follow the run layout ([`data/rules/runs.md`](../../../data/rules/runs.md), Layout).

## Rules (for agents)

- **Paths:** Never hardcode a data path in code or tests; use the variables above (Paths).
- **Two-stage transforms:** Apply geometric transforms (crop, flip, resize) to the whole sample so input and target stay aligned; wrap photometric transforms in `ApplyTo(["image"], ...)` so the target is untouched.
- **Detection crops:** Follow crops with `v2.SanitizeBoundingBoxes()` so labels are dropped along with removed boxes.
- **Pad, do not resize, at inference:** Pad to the stride and crop back. Resizing in and out resamples the output twice and shifts the metrics.
- **Batching full-size images:** They stack only when they share dimensions; otherwise use crops or `batch_size=1`.
- **Add a dataset:**
  1. Place it in `$DATASETS_DIR/<dataset>/` in the standard layout and add its row to `data/docs/datasets.md` ([`data/rules/download.md`](../../../data/rules/download.md), Add a dataset).
  2. Register the class with `@register_dataset("<dataset>", tasks={...})` in its family's `mon.data.zoo` module, with `folder` and `layout` set; record the counts and any overlap with other datasets in its docstring ([`rules/conventions.md`](conventions.md), Data).
  3. Import that module in `src/mon/data/zoo/__init__.py`; otherwise the decorator never runs and the ID is missing from `DATASETS`.
  4. Add tests in `tests/data/zoo/`: synthetic-folder tests, plus `slow` checks on the real data (counts, format, no train/test overlap) that skip when the data is absent (e.g., `tests/data/zoo/test_lol.py`).
