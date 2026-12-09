# code/mon/AGENTS.md

AI agents working in `code/mon/` follow the workspace [`AGENTS.md`](../../AGENTS.md) and the `rules/` files below; all `code/mon/` rules live in `rules/`, not here.

## Layout

| Path             | Purpose                                                         |
| ---------------- | --------------------------------------------------------------- |
| `docs/`          | Plans not yet built (Routing, below)                            |
| `rules/`         | Facts and rules for agents, one file per topic (Routing, below) |
| `src/mon/`       | The `mon` package                                               |
| `├ core/`        | Shared infrastructure                                           |
| `├ data/`        | Datasets, loaders, and transforms                               |
| `├ metrics/`     | Image-quality metrics                                           |
| `├ nn/`          | Losses and model helpers                                        |
| `├ models/`      | Models by task                                                  |
| `└ runners/`     | Train, predict, evaluate, benchmark, and CLI                    |
| `tests/`         | Tests, mirroring `src/mon/`                                     |
| `tools/`         | Scripts built on top of `mon`                                   |
| `pyproject.toml` | Package metadata and tool settings                              |
| `uv.lock`        | Locked dependencies                                             |
| `CHANGELOG.md`   | User-facing changes                                             |
| `README.md`      | Installation and usage                                          |
| `AGENTS.md`      | Layout and routing                                              |
| `CLAUDE.md`      | Imports `AGENTS.md` only                                        |

## Routing

Read `rules/general.md` before any task, then the files listed for the task. Each `rules/` file gives facts first, then `Rules (for agents)`, when it has both.

- **Any task:** [`rules/general.md`](rules/general.md), for docs, rules, and layout; weights; GPU; and Logs.
- **Any change to `src/` or `tests/`:** [`rules/conventions.md`](rules/conventions.md), for the code, data, model, metric, runner, and test conventions.
- **Datasets, transforms, loaders, predict, and evaluate:** [`rules/data.md`](rules/data.md), for paths, dataset IDs and layouts, samples, transforms, loaders, and inference.
- **Benchmarks (the cost of a model):** [`rules/efficiency.md`](rules/efficiency.md), for how `mon benchmark` measures, its known effects, and running benchmarks.
- **Suite runner (planned, not built):** [`docs/benchmark.md`](docs/benchmark.md), a plan draft until the runner exists.
