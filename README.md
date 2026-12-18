# 🐈 mon

A Python + PyTorch library for computer-vision research, named after my cat, Mon.

## Status

**3.0 is a ground-up rewrite in early development (pre-alpha); APIs may change.** It replaces the 2.x monorepo with a single package, ported module by module.

| Version | Where                                                                    | State                           |
| ------- | ------------------------------------------------------------------------ | ------------------------------- |
| 3.0.2   | [`3.0.2`](https://github.com/longph3105/mon/tree/3.0.2) branch (default) | In development                  |
| 3.0.1   | [`v3.0.1`](https://github.com/longph3105/mon/tree/v3.0.1) tag            | Release (2026-11-24)            |
| 3.0.0   | [`v3.0.0`](https://github.com/longph3105/mon/tree/v3.0.0) tag            | First 3.0 release (2026-11-22)  |
| 2.15.0  | [`2.15.0`](https://github.com/longph3105/mon/tree/2.15.0) branch         | Previous version (2.x monorepo) |

Current changes are in [CHANGELOG.md](CHANGELOG.md), and earlier changelogs in each release tag ([3.0.1](https://github.com/longph3105/mon/blob/v3.0.1/CHANGELOG.md), [3.0.0](https://github.com/longph3105/mon/blob/v3.0.0/CHANGELOG.md)).

## Requirements

- Python ≥ 3.13 (not 3.14.1); PyTorch ≥ 2.15 (installed automatically).
- Developed on macOS arm64 (MPS); training and GPU tests run on Linux x86_64 (CUDA) and NVIDIA Jetson (Linux aarch64, JetPack 6).

## Installation

For development, with [uv](https://docs.astral.sh/uv/):

```shell
git clone https://github.com/longph3105/mon.git   # default branch: 3.0.2
cd mon
uv sync                # core
uv sync --extra gui    # core + display (matplotlib, PySide6)
```

As a dependency:

```shell
uv add "mon @ git+https://github.com/longph3105/mon@v3.0.1"   # a release
uv add "mon @ git+https://github.com/longph3105/mon@3.0.2"    # the development branch
pip install "mon[gui] @ git+https://github.com/longph3105/mon@v3.0.1"
```

On a Jetson (Linux aarch64, JetPack 6, Python 3.14), `uv sync` installs self-built torch and torchvision wheels for CUDA 12.6 and sm_87 from the [`jetson-wheels-torch2.15`](https://github.com/longph3105/mon/releases/tag/jetson-wheels-torch2.15) pre-release (`[tool.uv.sources]` in `pyproject.toml`); PyPI's torch needs a CUDA 13 driver and sees no GPU there.

OpenCV ships as `opencv-python-headless`, so `cv2.imshow` does not work on Linux; install the `gui` extra and use matplotlib to display images.

## Configuration

Weights load from `$ZOO_DIR`, datasets from `$DATASETS_DIR`, and run outputs go to `$RUNS_DIR`. When unset, they default to `$DATA_DIR/zoo`, `$DATA_DIR/datasets`, and `$DATA_DIR/runs`:

```shell
export DATA_DIR=/path/to/data       # or set ZOO_DIR / DATASETS_DIR / RUNS_DIR
```

Set these where every process can read them, not only in interactive shells: macOS `~/.zshenv` (zsh) or `~/.bash_profile` (bash); Linux `~/.profile` or `~/.bashrc`; containers through `docker run -e DATA_DIR=/data …`; or per project in a git-ignored `.env` loaded with `uv run --env-file .env …`.

Verify the resolved paths `mon` will use (exits `1` if anything is unset or missing):

```shell
uv run python -m mon.core.path
```

## Usage

```python
import mon.core as mc

cfg  = mc.load_config("exp.yaml", overrides=["optimizer.lr=1e-3"])
dev  = mc.select_device("auto")        # cuda:0 → mps → cpu
seed = mc.seed_everything(cfg.get("seed"))
```

Exports load lazily, so `import mon.core` stays fast until PyTorch is needed.

Models load by name with their released weights (downloaded automatically if missing from the zoo):

```python
import mon.models

mon.models.MODELS.names(tasks="lle")                # ['clode', 'colie', 'dccnet', ..., 'zero_dce++', 'zero_ig']
model = mon.models.load("zero_dce", device="auto")  # weights="default" → released SICE weights
enhanced = model(image)["enhanced"]                 # image: [B, 3, H, W] float in [0, 1]
```

CLI (OmegaConf dotlist arguments; each run saves its resolved configuration in its run folder under `$RUNS_DIR`):

```shell
uv run mon train model=zero_dce device=cuda:0
uv run mon predict model=zero_dce data=sice_me split=val device=cuda:0
uv run mon evaluate pred=<run_dir> data=sice_me split=val "metrics=[psnr,ssim,lpips]"
uv run mon benchmark model=zero_dce size=[900,1200] device=cuda:0  # params, FLOPs/MACs, latency, memory
uv run mon benchmark model=zero_dce data=testkit_efficiency output=zero_dce.yaml  # per resolution, 256×256 to 8K
uv run mon benchmark model=colie data=testkit_efficiency  # zero-shot: times the per-image fit
```

Copy-paste augmentation for detection and segmentation pastes objects from RGBA cutouts or other samples, sized in pixels or in meters through a calibrated camera, and updates boxes, labels, and masks (`help(mon.data.augment)` for recipes):

```python
from mon.data.augment import CopyPaste, CutoutPool, GaussianBlend, PixelPlacement

pool = CutoutPool.from_folder("cutouts", classes=["person", "car"])  # from tools/extract_cutouts.py
cp   = CopyPaste(pool, PixelPlacement(height=(40, 160)), GaussianBlend(1.0), n_objects=(1, 5))
sample = cp(sample)                                                  # {"image", "boxes", "labels", ...}
```

Datasets, transforms, and loaders are described in [rules/data.md](rules/data.md), and how `mon benchmark` measures cost in [rules/efficiency.md](rules/efficiency.md).

## Citation

```bibtex
@misc{Pham2022,
    author       = {Pham, Long Hoang and Tran, Duong Nguyen-Ngoc and Ho, Quoc Pham-Nam},
    title        = {mon},
    howpublished = {\url{https://github.com/longph3105/mon}},
    year         = {2022},
}
```

## License

[MIT](LICENSE)

## Contact

Long H. Pham: [longpham3105@gmail.com](mailto:longpham3105@gmail.com) or [phlong@skku.edu](mailto:phlong@skku.edu)
