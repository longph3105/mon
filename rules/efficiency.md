# Efficiency

Part of the `code/mon/` rules ([`AGENTS.md`](../AGENTS.md), Routing), in addition to [`rules/general.md`](general.md). This file covers how `mon benchmark` measures a model's cost. Results live in the wiki (`wiki/notes/experiments/`, e.g., `curve_lle_rtx_3090`, `curve_lle_agx_orin`), raw files in `$RUNS_DIR/benchmark/` ([`data/rules/runs.md`](../../../data/rules/runs.md), Layout). The planned multi-model suite runner is in [`docs/benchmark.md`](../docs/benchmark.md).

## Measurements

`mon.runners.benchmarker.benchmark` (`mon benchmark`) measures one model per call; `BenchmarkConfig` lists every key.

| Metric      | How it is measured                                                                                                                                                                          |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Parameters  | All parameters of the loaded model, shared ones counted once                                                                                                                                |
| MACs        | `FlopCounterMode` FLOPs / 2 (`mon.nn.complexity`). Counts matrix multiplications and convolutions only; element-wise operations (curve iterations, Retinex divisions, softmax) are excluded |
| Latency     | Mean, median, and standard deviation of the timed passes, each under `torch.inference_mode` and bracketed by a device synchronize                                                           |
| Peak memory | Maximum `torch.cuda.max_memory_allocated` over the passes (stats reset before each), excluding the CUDA context (about 300 MiB) and the allocator cache; CUDA only                          |

- **Inputs:** A random input at `size` (`[H, W]`, default 512², rounded up to the model's `input_multiple`), or real images grouped by resolution with `data=` (e.g., `testkit_efficiency`: 5 SICE scenes per resolution, 256² to 8K; `sizes=` picks resolutions). MEF models get a stack of `stack` images (`[B, N, 3, H, W]`).
- **Passes:** `warmup` untimed passes (default 5; with `data`, per resolution, on its first image), then `runs` timed passes (default 20; with `data`, per image).
- **Zero-shot models (CoLIE, Zero-IG):** `mon benchmark` times the per-image `fit` by default (warmup 0, runs 1; `fit_args.<name>=` sets its arguments); `zero_shot=false` times the forward pass of released weights instead.
- **Failures:** An OOM or other error is recorded for that size, and the next size runs.
- **Output:** `{model, params, rows, config}` plus the CUDA device name; `output=<file>.yaml` writes it (with `data`, also `<file>.csv`), otherwise it is only printed.
- **Defaults:** Float32 precision, eager mode (no `torch.compile`, no AMP), batch size 1.

## Known effects

- Below 512², latency of small networks is launch-bound and varies between runs (e.g., FLOL at 256²: 7.8 and 12.8 ms on an RTX 3090); from 720p up, reruns agree within about 2%.
- MACs exclude element-wise work, so curve and Retinex models run slower than their MACs suggest; parameter count predicts cost poorly for the same reason.
- At `scale_factor=12`, Zero-DCE++ and SGZ estimate the curve on a 12× downsampled input (their official test setting); at the default `scale_factor=1` they run at full resolution.
- 600×400 (LOL) understates cost: 1080p has 8.6× its pixels.

## Rules (for agents)

- Check `nvidia-smi` first and run one GPU job at a time ([`rules/general.md`](general.md), GPU).
- Write results to `$RUNS_DIR/benchmark/<device>/<model>/<variant>_YYYY-MM-DD.yaml` ([`data/rules/runs.md`](../../../data/rules/runs.md), Benchmark), and extract the device's archive before a run ([`data/rules/runs.md`](../../../data/rules/runs.md), Run folders).
- The result records only the configuration and device name, so log the rest of what affects timing in the run's `coord/` entry: driver, CUDA, PyTorch, and `mon` commit. Name non-default settings in `<variant>` (e.g., `s12_fp32`; defaults use `default_fp32`).
- Compare latencies only within one device and one settings set; below 512², compare only across repeated runs.
- Put results in the log entry or the run's folder, and in the wiki only when the owner asks ([`rules/general.md`](general.md), Logs); never in `docs/` or `rules/`.
