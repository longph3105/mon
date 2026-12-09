# Conventions

Part of the `code/mon/` rules ([`AGENTS.md`](../AGENTS.md), Routing), in addition to [`rules/general.md`](general.md). Code conventions for `src/mon/` and `tests/`; every bullet is a rule.

## General

- Follow [PEP 8](https://peps.python.org/pep-0008/), with two exceptions: allow lines up to 120 characters, and preserve the owner's vertical alignment of `=` and `:`. Format wrapped brackets with a hanging indent, one item per line, and a trailing comma.
- `uv run ruff check` must pass (rules in `pyproject.toml`). Never run a formatter or import sorter (`ruff format`, `I`), as they undo the aligned `=` and `:`.
- Use Google-style docstrings. Give every module a one-line docstring, plus a `References:` section (paper or source links) when ported or adapted. Strip `mon_old`'s shebang and `# -*- coding: utf-8 -*-` lines.
- Place `__all__` at the top of every public module. Package namespaces re-export submodules lazily: add any new public name to the package's `_EXPORTS`, `__all__`, and docstring table (`tests/test_namespaces.py` checks these and the import layering in `ALLOWED_IMPORTS`). Inside `mon`, always import from submodules (`from mon.core.path import Path`), never from a package namespace. Top-level `mon` exposes only subpackages.
- Separate sections in large modules with `# --- Section Name ---`.
- Load and save configurations with OmegaConf through `mon.core.config.load_config` and `save_config`. Keep dataclass schemas next to their code, and resolve devices, weights, and run folders explicitly after loading (no property setters).
- Keep one `Registry` (`mon.core.registry`) per kind in the package that owns it. Provide an explicit name when `cls.__name__.lower()` does not match the paper's name (`register("zero_dce++", ...)`).
- Subclass `AliasStrEnum` (`mon.core.enums`) for enums. Never add a `"default"` member or `None` fallback; put defaults in function signatures (`split: Split = Split.TRAIN`).
- Seed runs with `mon.core.runtime.seed_everything()` and save the returned seed with the run.
- Use `logger = get_logger(__name__)` (`mon.core.console`). Never configure logging or print at import time; only entry points call `setup_logging()`.
- Select devices with `select_device(spec)` (`mon.core.runtime`); never fall back to CPU silently.
- Samples and datasets must remain picklable for `DataLoader` workers (Python 3.14 `forkserver`): use `mon.core.utils.ReadOnlyDict`, never `types.MappingProxyType`.

## Data

- Subclass `FolderDataset` (`ClassFolderDataset` for `<split>/<class>/`) and set:
  - `folder`: the dataset root under `datasets_dir()`, either the archive ID or a subfolder (`lsrw/huawei`); a split view shares its parent's folder (`sice_under`);
  - `layout`: the family's layout (`paired_layout(...)`, `detection_layout(...)`, `classification_layout(...)`).

  Register each dataset with `register_dataset` under the same ID in its family's `mon.data.zoo` module (named after a dataset ID, e.g., `lol` for `lol_v1` and `lol_v2_real`; never by task, since tasks are tags) and import that module in `zoo/__init__.py`. Record known train/test overlaps in the dataset docstring.
- Build loaders with `create_dataloader` (seeded). Use `mon.data.io` (OpenCV) for image and video I/O, never `torchvision.io` codecs. Convert `uint16` tensors with `.float()` or `v2.ToDtype` before arithmetic.
- Samples are dicts of `tv_tensors`. Wrap every image-like value (`Image`, `Mask`, or `Video`), because `v2` treats only the first plain tensor as an image. Use `Mask` for class-ID maps and `Image` for continuous maps (depth, targets); restore wrapper types after arithmetic with `tv_tensors.wrap`.
- Run `torchvision.transforms.v2` transforms in two stages: geometric transforms on the whole sample, then photometric transforms only on inputs through `ApplyTo` (since `v2` photometric ops change every `Image` in the sample). Follow crops with `SanitizeBoundingBoxes`.
- Handle stride multiples by resizing during training (`ResizeToMultiple`), and by padding (`PadToMultiple`, `pad_to_multiple`) and cropping back (`crop_to(pred, meta.orig_size)`) during inference. Never resize an output back for evaluation.

## Models, losses, and weights

- Models are plain `nn.Module` subclasses that take and return tensors (`forward(image) -> Tensor` or a small dict). Do not use `TensorDict`, `in_keys` or `out_keys`, or `__call__` overrides, and keep constructor arguments strictly architectural. Put one family per `mon/models/<task>/<family>.py` (weights enums, models, and paper loss).
- Register each model with one `MODELS.add_lazy(name, "module:Class", tasks=..., arch=...)` entry in `mon/models/registry.py`, never a decorator (`tests/models/test_registry.py` validates the index).
- Define weights as a `WeightsEnum` of `Weights("<task>/<model>/<file>.pt")` under `zoo_dir()` ([`data/rules/zoo.md`](../../../data/rules/zoo.md), Filename) with `sha256`. Set `url` only when the zoo file is byte-for-byte identical to the released file (downloads are verified against `sha256`). Converted files (unwrapped, merged, or pruned) omit `url` and record `source` plus the full `source_sha256` in `meta`; unreleased files (the owner's training) record only `source`. Set `weights_enum: ClassVar[type[WeightsEnum]]` on the model class and load with `mon.models.load(name, weights=...)` and `resolve_weights(spec, Enum)`. Raise on missing weights files; never skip silently.
- Handle large images with `mon.nn.tiling.tiled_forward`, never a per-model `forward_patch`. Declare stride requirements with `input_multiple: ClassVar[int]`.
- Implement classical methods as parameter-free modules. Take an explicit image axis (`[B, N, C, H, W]`) for multi-image inputs. Register zero-shot methods with `zero_shot=True` and a `fit` function that fits a fresh network per image (`zs_n2n_denoise`); keep `forward` as the network only, and never resize zero-shot inputs.
- Implement losses as separate `*Loss` modules returning per-sample values with `reduction="mean"|"sum"|"none"`. Place shared losses in `mon.nn.losses.<family>`; keep a single-model loss in its model module until a second model needs it.
- Ported code must match the official implementation. Write parity tests for losses against a reference copy of the official code, and for models against literal reference outputs generated with the released weights by a sibling script (`tests/models/lle/zero_dce_reference.py`) run on the official code (or on `mon_old`, in its `mon` conda environment, when `mon_old` is a faithful copy). Document any differences from both in the module docstring.

## Metrics

- `Metric` modules return per-image scores (`[B]` `float64`, no reduction) and declare `mode` (`"fr"` or `"nr"`) and `higher_better`, mirrored in `METRICS`. Defaults must reproduce `pyiqa` (PSNR on RGB; SSIM and NIQE on luma rounded to 8-bit levels). Always evaluate saved 8-bit outputs, not in-memory floats.

## Training and runners

- Use one training loop (`mon.runners.trainer`). Each trainable model provides a `TrainRecipe` (`mon.nn.training`: step, loss, init, official defaults; alternating optimizers through `optimizers` and `schedule`), referenced from its `MODELS` entry (`train=`). Recipe defaults must reproduce the official training script (`tests/runners/test_trainer_parity.py`), and checkpoints must resume identically.
- Runners load a dataclass configuration (`TrainConfig`, `PredictConfig`, `EvaluateConfig`) with `load_config` (YAML + dotlist), resolve runtime values (`seed_everything`, `select_device`, and run folder), and save the resolved configuration with the seed: `train` and `predict` write `config.yaml` in the run folder; `evaluate` and `benchmark` embed it in their result file (`metrics.yaml` or the `output` YAML), since evaluation may write into a prediction folder (one outside `runs/predict/`) and `output` is optional.
- Place run folders under `runs_dir() / "train"` or `"predict"`, or in an explicit `"eval"` or `"benchmark"` folder (`$RUNS_DIR`, else `$DATA_DIR/runs`; [`data/rules/runs.md`](../../../data/rules/runs.md), Layout). Evaluation of `runs/predict/<rest>` writes to `runs/eval/<rest>`, mirroring the predictions; predictions outside `runs/predict/` get their metrics in their own folder. Raise if a target folder already exists and is not empty unless `exist_ok` is set; never delete an existing folder.

## Tests

- Use synthetic data only (NumPy or PyTorch arrays and tiny files in `tmp_path`). Keep sample photos for manual work under `$DATA_DIR` and access them by path.
- Run real-data regression tests on the testkit (`mon.data.zoo.testkit`: 100 samples at 256×256 per dataset, one per task family) using the `regression_device` fixture (CUDA without TF32, else CPU); extend the testkit when a new task gets data and models. Mark whole-dataset checks as `full`.
