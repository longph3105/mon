# code/mon/AGENTS.md

AI agents working in `code/mon/` follow the workspace [`AGENTS.md`](../../AGENTS.md) and the `rules/` files below; all `code/mon/` rules live in `rules/`, not here.

## Layout

| Path                       | Agent access           | Purpose                                                         |
| -------------------------- | ---------------------- | --------------------------------------------------------------- |
| `.markdownlint-cli2.jsonc` | Read/write             | Markdown lint settings                                          |
| `docs/`                    | Read/write             | Plans not yet built (Routing, below)                            |
| `rules/`                   | Read; write on request | Facts and rules for agents, one file per topic (Routing, below) |
| `src/mon/`                 | Read/write             | The `mon` package                                               |
| `├ core/`                  | Read/write             | Shared infrastructure                                           |
| `├ data/`                  | Read/write             | Datasets, loaders, and transforms                               |
| `├ metrics/`               | Read/write             | Image-quality metrics                                           |
| `├ models/`                | Read/write             | Models by task                                                  |
| `├ nn/`                    | Read/write             | Losses and model helpers                                        |
| `└ runners/`               | Read/write             | Train, predict, evaluate, benchmark, and CLI                    |
| `tests/`                   | Read/write             | Tests, mirroring `src/mon/`                                     |
| `tools/`                   | Read/write             | Scripts built on top of `mon`                                   |
| `CHANGELOG.md`             | Read/write             | User-facing changes                                             |
| `LICENSE`                  | Read only              | License                                                         |
| `pyproject.toml`           | Read/write             | Package metadata and tool settings                              |
| `README.md`                | Read/write             | Installation and usage                                          |
| `uv.lock`                  | Read/write             | Locked dependencies                                             |
| `AGENTS.md`                | Read; add Layout rows  | Layout and routing                                              |
| `CLAUDE.md`                | Read only              | Imports `AGENTS.md` only                                        |

## Routing

Read [`rules/general.md`](rules/general.md) before any task, for Docs, rules, and layout; Weights and outputs; GPU; and Logs. Each `rules/` file gives facts first, then `Rules (for agents)`, when it has both. Then read the files listed for the task:

- **Change `src/` or `tests/`:** [`rules/conventions.md`](rules/conventions.md), for General; Data; Models, losses, and weights; Metrics; Training and runners; and Tests.
- **Work on datasets, transforms, loaders, predict, or evaluate:** [`rules/data.md`](rules/data.md), for Paths, Datasets (IDs and layouts), Samples, Transforms, Loaders, Inference, and adding a dataset.
- **Measure a model's cost (benchmarks):** [`rules/efficiency.md`](rules/efficiency.md), for Measurements, Known effects, and running benchmarks.
- **Plan the suite runner (not built yet):** [`docs/benchmark.md`](docs/benchmark.md), for the plan draft (until the runner exists).
