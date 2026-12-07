# AGENTS.md - mon

These rules apply to AI agents working in this repo and add to the workspace `AGENTS.md` (`../../AGENTS.md`, repo [longph3105/workspace](https://github.com/longph3105/workspace)); follow both.

## Layout

| Path             | Purpose                                      |
| ---------------- | -------------------------------------------- |
| `src/mon/`       | The `mon` package                            |
| `├ core/`        | Shared infrastructure                        |
| `├ data/`        | Datasets, loaders, and transforms            |
| `├ metrics/`     | Image-quality metrics                        |
| `├ nn/`          | Losses and model helpers                     |
| `├ models/`      | Models by task                               |
| `└ runners/`     | Train, predict, evaluate, benchmark, and CLI |
| `tools/`         | Scripts built on top of `mon`                |
| `tests/`         | Tests, mirroring `src/mon/`                  |
| `docs/`          | Long-form documentation                      |
| `pyproject.toml` | Package metadata and tool settings           |
| `uv.lock`        | Locked dependencies                          |
| `CHANGELOG.md`   | User-facing changes                          |
| `CONVENTIONS.md` | Code conventions for `src/` and `tests/`     |
| `README.md`      | Installation and usage                       |

- Keep each package's overview in its docstring (`help(mon.data)`). Link to `docs/` rather than restating it.
- When a change adds a package, folder, top-level file, or capability not covered by an existing `Purpose` (e.g., a new model kind or metric family), update this table in the same commit. Describe what a folder is for, not everything it contains.

## Code Conventions

Read and follow [CONVENTIONS.md](CONVENTIONS.md) before changing `src/` or `tests/`.

## Weights

- Never commit weights, checkpoints, or run outputs (e.g., `*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`). Because `.gitignore` does not cover every format, review `git status` before committing. Store weights in the workspace's `data/zoo/` and run outputs in `data/runs/` (see `../../data/docs/zoo.md` and `../../data/docs/runs.md`).

## GPU

- Run only one GPU job at a time. Before training, benchmarks, or GPU tests, check `nvidia-smi`; if the GPU is busy, wait or ask the owner.

## Logs

- Log work in `../../coord/logs/<machine>/YYYY-MM-DD.md` with `Scope: code/mon`, following `../../coord/AGENTS.md` and `../../coord/templates/log.md`.
- Record version changes in `CHANGELOG.md` and experimental results (metrics, parity numbers) in the wiki (`../../wiki/notes/experiments/`), referencing them in the log entry.
- Older repo logs live in git history: up to 3.0.0 at `v3.0.0`, 3.0.1 at `v3.0.1`, and 3.0.2 through 2026-11-27 at `9977c1e` (`git show 9977c1e:logs/<machine>/YYYY-MM-DD.md`).
