# General

Part of the `code/mon/` rules ([`AGENTS.md`](../AGENTS.md), Routing). These rules apply to all work in this repo, in addition to the workspace [`AGENTS.md`](../../../AGENTS.md) (repo [longph3105/workspace](https://github.com/longph3105/workspace)). Workspace paths (`coord/...`, `data/...`, `wiki/...`, `projects/...`) are relative to the workspace root.

## Rules (for agents)

### Docs, rules, and layout

- `rules/` holds one file per topic: facts first, then `Rules (for agents)`. `docs/` holds only plans ([`docs/benchmark.md`](../docs/benchmark.md)), never instructions; when a plan is built, its facts and rules move to `rules/`. `AGENTS.md` holds only the Layout table and Routing. Never put rules in `docs/`.
- Results and observations go to the log entry or the run's folder, and to the wiki only when the owner asks (Logs, below); usage to `README.md`, and each package's overview to its docstring (`help(mon.data)`); tutorials do not belong anywhere in `docs/` or `rules/`. Link to a doc or rule rather than restating it.
- When you add a package or module, folder, top-level file, or capability not covered by an existing `Purpose` (e.g., a new model kind or metric family), add its row to the Layout table in `AGENTS.md` in the same commit; if a `Purpose` goes stale, tell the owner. Describe what a file or folder is for, not everything it contains.

### Weights and outputs

- Never commit weights, checkpoints, or run outputs (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, …). Because `.gitignore` does not cover every format, review `git status` before committing. Store weights in the workspace's `data/zoo/` and run outputs in `data/runs/` ([`data/rules/zoo.md`](../../../data/rules/zoo.md), [`data/rules/runs.md`](../../../data/rules/runs.md)).

### GPU

- Run only one GPU job at a time. Before training, benchmarks, GPU tests, or any long run, check that no other job is using the GPU (e.g., `nvidia-smi`); if it is busy, wait or ask the owner.

### Logs

- Log work in `coord/logs/<machine>/YYYY-MM-DD.md` with `Scope: code/mon`, following [`coord/AGENTS.md`](../../../coord/AGENTS.md).
- Record version changes in `CHANGELOG.md`. Put experimental results (metrics, parity numbers) in the log entry or the run's folder ([`data/rules/runs.md`](../../../data/rules/runs.md)); write them up in the wiki or copy them to `wiki/raw/experiments/` only when the owner asks ([`wiki/rules/general.md`](../../../wiki/rules/general.md), Operations), and offer it instead.
- Older logs (through 2026-11-27) live only in git history: up to 3.0.0 at `v3.0.0`, 3.0.1 at `v3.0.1`, and 3.0.2 through 2026-11-27 at `9977c1e` (`git show 9977c1e:logs/<machine>/YYYY-MM-DD.md`).
