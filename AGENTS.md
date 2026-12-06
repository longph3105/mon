# AGENTS.md - mon

Rules for AI agents in this repo. They add to the workspace `AGENTS.md` (`../../AGENTS.md`, repo [longph3105/workspace](https://github.com/longph3105/workspace)); follow both.

## Layout

| Path             | Purpose                                  |
|------------------|------------------------------------------|
| `src/mon/`       | The `mon` package                        |
| `├ core/`        | Shared infrastructure                    |
| `├ data/`        | Datasets, loaders, transforms            |
| `├ metrics/`     | Image-quality metrics                    |
| `├ nn/`          | Losses and model helpers                 |
| `├ models/`      | Models by task                           |
| `└ runners/`     | Train, predict, evaluate, benchmark; CLI |
| `tools/`         | Scripts on top of `mon`                  |
| `tests/`         | Tests, mirroring `src/mon/`              |
| `docs/`          | Long-form docs                           |
| `pyproject.toml` | Package metadata and tool settings       |
| `uv.lock`        | Locked dependencies                      |
| `CHANGELOG.md`   | User-facing changes                      |
| `CONVENTIONS.md` | Code conventions for `src/` and `tests/` |
| `README.md`      | Install and usage                        |

- A package's overview is its docstring (`help(mon.data)`). Link to `docs/`; don't restate.
- When a change adds a package, folder, top-level file, or functionality no Purpose covers (e.g. a new model kind or metric family), update this table in the same commit. A Purpose says what the folder is for, not what it holds.

## Code Conventions

Read and follow [CONVENTIONS.md](CONVENTIONS.md) before changing `src/` or `tests/`.

## Weights

- Never commit weights, checkpoints or run output (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, ...); `.gitignore` doesn't cover every format, so check `git status`. Weights go in the workspace's `data/zoo/`, run output in `data/runs/` (`../../data/docs/zoo.md`, `../../data/docs/runs.md`).

## GPU

- One GPU job at a time. Before training, benchmarks or GPU tests, check `nvidia-smi`; if the GPU is busy, wait or ask the owner.

## Logs

- Log work in `../../coord/logs/<machine>/YYYY-MM-DD.md` with `Scope: code/mon`, as `../../coord/AGENTS.md` (Logs) says.
- Version changes go in `CHANGELOG.md`; results (metrics, parity numbers) in the wiki (`wiki/notes/experiments/`), named in the log entry.
- Old repo logs are in git history: up to 3.0.0 at `v3.0.0`, 3.0.1 at `v3.0.1`, 3.0.2 to 2026-11-27 at `9977c1e` (`git show 9977c1e:logs/<machine>/YYYY-MM-DD.md`).
