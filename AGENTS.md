# AGENTS.md - mon

These rules apply to AI agents working in this repo and add to the workspace `AGENTS.md` (`../../AGENTS.md`, repo [longph3105/workspace](https://github.com/longph3105/workspace)); follow both.

## Layout

| Path             | Purpose                                      |
| ---------------- | -------------------------------------------- |
| `docs/`          | Facts and rules per topic (Docs, below)      |
| `src/mon/`       | The `mon` package                            |
| `├ core/`        | Shared infrastructure                        |
| `├ data/`        | Datasets, loaders, and transforms            |
| `├ metrics/`     | Image-quality metrics                        |
| `├ nn/`          | Losses and model helpers                     |
| `├ models/`      | Models by task                               |
| `└ runners/`     | Train, predict, evaluate, benchmark, and CLI |
| `tests/`         | Tests, mirroring `src/mon/`                  |
| `tools/`         | Scripts built on top of `mon`                |
| `pyproject.toml` | Package metadata and tool settings           |
| `uv.lock`        | Locked dependencies                          |
| `CHANGELOG.md`   | User-facing changes                          |
| `README.md`      | Installation and usage                       |

When a change adds a package, folder, top-level file, or capability not covered by an existing `Purpose` (e.g., a new model kind or metric family), update this table in the same commit. Describe what a folder is for, not everything it contains.

## Docs

`docs/` holds one file per topic: facts first, then a `Rules (for agents)` section. Results and observations go to the wiki (Logs, below), usage to `README.md`, and each package's overview to its docstring (`help(mon.data)`); tutorials do not belong anywhere in `docs/`. Link to a doc rather than restating it. Before starting a task, read its doc:

- **Any change to `src/` or `tests/`:** [`docs/conventions.md`](docs/conventions.md); follow it.
- **Datasets, transforms, loaders, predict, and evaluate:** [`docs/data.md`](docs/data.md).
- **Benchmarks (the cost of a model):** [`docs/efficiency.md`](docs/efficiency.md).
- **Suite runner (planned, not built):** [`docs/benchmark.md`](docs/benchmark.md), a plan draft until the runner exists.

## Weights

Never commit weights, checkpoints, or run outputs (e.g., `*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`). Because `.gitignore` does not cover every format, review `git status` before committing. Store weights in the workspace's `data/zoo/` and run outputs in `data/runs/` (see `../../data/rules/zoo.md` and `../../data/rules/runs.md`).

## GPU

Run only one GPU job at a time. Before training, benchmarks, or GPU tests, check `nvidia-smi`; if the GPU is busy, wait or ask the owner.

## Logs

- Log work in `../../coord/logs/<machine>/YYYY-MM-DD.md` with `Scope: code/mon`, following `../../coord/AGENTS.md` and `../../coord/templates/log.md`.
- Record version changes in `CHANGELOG.md` and experimental results (metrics, parity numbers) in the wiki (`../../wiki/notes/experiments/`), referencing them in the log entry.
- Older repo logs live in git history: up to 3.0.0 at `v3.0.0`, 3.0.1 at `v3.0.1`, and 3.0.2 through 2026-11-27 at `9977c1e` (`git show 9977c1e:logs/<machine>/YYYY-MM-DD.md`).
