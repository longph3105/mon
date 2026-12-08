# Benchmark: complexity of many models across resolutions (plan draft)

Status: **plan draft**, last updated 2026-12-07. The suite runner described here is not built yet. Once it is, this file becomes the facts and rules of `mon benchmark` suites, like the other docs; until then, today's single-model method is in `docs/efficiency.md`. The plan started as a playground idea for a curve-method efficiency study; because the tool is general, it belongs in mon, and that study becomes its first suite (section 6). An interim run of that study, made with a script around today's single-model `benchmark()`, is described in section 6.1.

## 1. Goal

A single command that benchmarks a set of models (selected by name, task, architecture, or tag) across a set of resolutions and writes:

- parameters, MACs, latency, and peak memory per model and size;
- the largest size that fits on the device;
- scaling numbers (how latency and memory grow with pixel count);
- one summary table across all models.

It must work for every kind of model mon has or will have, not only low-light enhancement: denoising, MEF, zero-shot fitting, and later detection, segmentation, depth, and classification.

## 2. What exists

`mon.runners.benchmarker.benchmark` (`mon benchmark`) already handles one model at a time:

- parameters, MACs (`FlopCounterMode`, counting matrix multiplications and convolutions only), mean, median, and standard deviation of latency, and peak CUDA memory;
- a random input at one `size`, or real images grouped by resolution (`data=testkit_efficiency`, `sizes=`);
- zero-shot models timed by their per-image `fit`, and MEF stacks as `[B, N, 3, H, W]`;
- out-of-memory and other errors recorded per size, after which the next size runs;
- YAML and CSV output.

What is missing:

| Gap                                  | Today                                                                                 |
| ------------------------------------ | ------------------------------------------------------------------------------------- |
| Many models in one run               | One `mon benchmark` call per model, by hand or in a shell loop                        |
| Size sweep on random input           | One `size` per call                                                                   |
| Largest size that fits               | Read off the OOM rows only                                                            |
| Cross-model summary and scaling fits | Written by hand into the wiki                                                         |
| Inputs for other model kinds         | Hard-coded: one image, or an MEF stack                                                |
| Tail latency and throughput          | Mean, median, and standard deviation only                                             |
| Precision and compilation            | float32 eager mode only                                                               |
| Element-wise cost                    | MACs exclude curve iterations, Retinex divisions, and softmax                         |
| Model-reported statistics            | Not recorded (e.g., CLODE's solver steps)                                             |
| Environment record                   | Device name only; no PyTorch, CUDA, or driver version, and no mon commit              |

## 3. Design

### 3.1 Suite config

A new schema, `BenchmarkSuiteConfig`, sits next to `BenchmarkConfig` in `mon.runners.benchmarker`. `mon benchmark` detects which schema a config uses: a config with `models:` is a suite; anything else is a single run as today, so the existing single-model command does not change.

```yaml
# configs/benchmark/curve.yaml
name: curve_efficiency
models:                            # explicit entries, each a BenchmarkConfig fragment
  - {name: zero_dce++_s12, model: zero_dce++, model_args: {scale_factor: 12}}
  - {name: clode, model: clode, weights: sice_me, warmup: 1, runs: 3}
select:                            # and/or selectors over MODELS, expanded with registry defaults
  tags: [curve]
  tasks: [lle]
  exclude: [sgz]
sizes:
  data: testkit_efficiency         # real images by resolution (as today), and/or
  sweep: {min: 256, max: 8192, step: sqrt2, aspect: 1}  # random inputs
  max_size: {step: 64, limit: 16384}                    # bisect the largest fitting side
defaults: {device: cuda:0, seed: 0, weights: default, warmup: 5, runs: 20}
rerun: false                       # reuse a matching result already on disk (3.2)
```

- Each model runs through the existing `benchmark()`, so single-model and suite results are identical.
- Results are written per model as soon as each one finishes, so a crash or out-of-memory error in one model does not lose the others.

### 3.2 Where results go

Results are kept per device and model rather than per study, so they accumulate and can be reused (`../../data/rules/runs.md`, Benchmark):

```text
runs/benchmark/<device>/
├ <model>/
│ ├ <variant>_<YYYY-MM-DD>.yaml   # full result: config, environment, mon commit, and a row per size
│ └ <variant>_<YYYY-MM-DD>.csv    # the rows
└ _suites/
  └ <suite>_<YYYY-MM-DD>/         # summary only (3.6), plus files.txt listing the result files used
```

- `<device>`: a snake_case slug of the hardware measured, derived by `mon.core.runtime.device_slug()` (e.g., `rtx_3090`, `agx_orin_32gb`, or `cpu_i7_7700`). For GPUs, the slug drops vendor prefixes and adds the memory size only where the name has variants (Orin 32 GB and 64 GB). On CPU, it is `cpu_` plus the CPU model. A config can override it with `device_name=`.
- `<variant>`: the settings that differ from the model's defaults, joined in a fixed order (`model_args`, weights, dtype, compile), e.g., `s12_fp32` or `no_denoise_fp32`. Stock settings are `default_fp32`. A suite entry can name the variant explicitly with `variant=`.
- `<YYYY-MM-DD>`: the date the result was measured, which keeps reruns apart. A suite folder may therefore use results with later dates than its own (e.g., a model added afterward).
- **Reuse:** before measuring, the suite looks for the newest result of the same model and variant on the same device, and reuses it if it covers the suite's sizes with the same timing settings and mon commit. `rerun: true` measures again. The summary lists which files were reused.
- A single `mon benchmark` call with `output=` still writes where it is told; without `output=`, it writes into the same layout.
- Optional process isolation (`isolate: true`) runs each model in its own subprocess, so a hard CUDA failure or a leaked allocator cache cannot affect the next model. It is slower, so the default is off.
- Archiving follows `../../data/rules/runs.md` (Archives): one zip per device, `archives/runs/benchmark/<device>.zip`, extracted before a run and replaced by the owner after each run.

### 3.3 Inputs for any kind of model

Generalizing the input is the core change. Today, `benchmark()` builds `[B, 3, H, W]`, or `[B, N, 3, H, W]` for MEF. That is replaced by a single hook, resolved in this order:

1. A model class may define `example_inputs(batch, height, width) -> tuple[Tensor, ...]` (a ClassVar-style classmethod), e.g., CoLIE's coordinates, a video model's `[B, T, C, H, W]`, or a model that needs a mask or a second image.
2. Otherwise, a per-task default from one table in `benchmarker`:
   - restoration tasks, detection, segmentation, depth, and classification: one image;
   - MEF: a stack of `stack` images;
   - video tasks: `frames` frames.
3. `input_multiple` padding stays as it is. A model with a fixed input size (e.g., classification at 224²) declares `input_size: ClassVar[tuple[int, int]]`, and the sweep skips it with a note.

Outputs are left untouched; tensors, dicts, and tuples are all fine for timing. The rule "every model must be benchmarkable" goes into `docs/conventions.md` (Models), enforced by a smoke test over `MODELS` at 64².

### 3.4 Added measurements

All of these are optional per config; the defaults reproduce today's numbers.

- **Latency:** p50, p90, and p99 in addition to mean and standard deviation; throughput in images/s and MP/s.
- **Memory:** peak reserved memory in addition to peak allocated (today). On CPU, the peak RSS delta, so CPU runs also report memory.
- **Precision and execution:** `dtype: float32|float16|bfloat16` (autocast), `channels_last`, `compile: false|default|max-autotune` (warm-up covers compilation, and the result records it), and `tf32`.
- **Element-wise FLOPs:** `count_elementwise: true` counts pointwise operations through a custom `FlopCounterMode` table in `mon.nn.complexity`, reported separately from MACs (`elementwise_ops`). Without it, curve and Retinex models appear cheaper than they actually run.
- **Model-reported statistics:** a model may define `benchmark_stats() -> dict`, read after each pass (e.g., CLODE's number of function evaluations, `nfe`). The values go into the row.
- **Environment, recorded once per result:** device name, total memory, driver, CUDA, cuDNN, PyTorch, Python, CPU, hostname, mon version and git commit, plus the settings that affect timing (TF32, `cudnn.benchmark`, `PYTORCH_CUDA_ALLOC_CONF`, and the memory fraction if capped).

### 3.5 Max size

For each model and aspect ratio, bisect the side length on random input between the last size that fit and the first that ran out of memory, at `step` granularity. Each probe is one forward pass followed by `empty_cache()`. The result is `max_size.csv`: model, largest H×W that fits, peak memory at that size, and the reason the next size failed (OOM, error, or `limit`).

### 3.6 Summary and scaling

After all models have run, the suite writes the following to `runs/benchmark/<device>/_suites/<suite>_<YYYY-MM-DD>/`:

- `summary.csv`: one row per model and size with every metric; the long table that plots are made from.
- `tables.md`: model × size grids for latency, memory, GMACs, and MP/s (OOM marked), ready to paste into the wiki.
- `scaling.csv`, per model:
  - the latency exponent *k* (latency ∝ pixels^k, from a log-log fit over sizes from `scaling_from`, default 720p, to skip launch overhead);
  - the memory slope (MiB per MP) and intercept;
  - the sizes at which latency exceeds 33 ms and 100 ms.
- `plots/` (only with the `gui` extra, which provides matplotlib): latency and memory against MP on log-log axes, one line per model, and parameters against latency at chosen sizes. Without matplotlib, the suite skips plots with a note, since the CSV files are what matter.
- `files.txt`: the result files the summary used.

A `mon.runners.benchmarker.summarize(suite_dir)` function rebuilds these from the result files listed in `files.txt`, so a summary can always be regenerated. A suite across devices (e.g., the RTX 3090 against the Orin) is a summary over result files from several `<device>` folders.

### 3.7 Model tags

`MODELS.add_lazy(..., tags={"curve"})` adds free-form families that `select.tags` can use, separate from `tasks` and `arch`. Curve methods get `curve`; later tags could include `retinex`, `transformer`, `zero_reference`, and `ode`. `tests/models/test_registry.py` checks that tags are lowercase snake_case.

## 4. Where the pieces go

| Piece                                                     | Location                                                                                                                                                                                                 |
| --------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `BenchmarkSuiteConfig`, suite loop, max size, `summarize` | `src/mon/runners/benchmarker.py` (split out `benchmark_suite.py` if it exceeds about 800 lines)                                                                                                          |
| Element-wise counter, latency percentiles, CPU RSS        | `src/mon/nn/complexity.py`                                                                                                                                                                               |
| Environment record and device slug                        | `src/mon/core/runtime.py` (`environment_info()`, `device_slug()`), shared with `train` and `evaluate`                                                                                                    |
| `example_inputs`, `benchmark_stats`, `input_size` hooks   | A convention in `docs/conventions.md`; implemented per model where needed                                                                                                                                |
| `tags`                                                    | `src/mon/models/registry.py`; `tests/models/test_registry.py`                                                                                                                                            |
| Suite configs                                             | `configs/benchmark/*.yaml` (a new top-level folder; update the `AGENTS.md` Layout table)                                                                                                                 |
| Tests                                                     | `tests/runners/test_benchmarker.py` (a suite of two tiny models on CPU, reuse of existing results, `summarize`, max size on a fake OOM), `tests/nn/test_complexity.py`, and a `MODELS` smoke test at 64² |
| Guide                                                     | This file, rewritten from plan to facts and rules (merged with `docs/efficiency.md`)                                                                                                                     |
| Changelog                                                 | `CHANGELOG.md`, Added                                                                                                                                                                                    |

## 5. Phases

Each phase is one commit or a small series, tested, with a `CHANGELOG.md` entry.

1. **Suite runner.** `BenchmarkSuiteConfig`, explicit `models` plus `select` (tasks, arch, names), `data` and `sweep` sizes, the `<device>/<model>/<variant>` layout with reuse (`device_slug()`), the environment record, `summary.csv`, `tables.md`, and `files.txt`. Rerunning the 15 models of the 2026-11-19 RTX 3090 study (`runs/benchmark/rtx_3090/_suites/efficiency_2026-11-19/files.txt`) as one suite must reproduce their numbers (within about 2% from 720p up). This unblocks the curve study.
2. **Max size and scaling.** Bisection, `max_size.csv`, `scaling.csv`, and plots with the `gui` extra.
3. **Any model kind.** `example_inputs`, `input_size`, the per-task input table, the `MODELS` smoke test, and the convention in `docs/conventions.md`.
4. **More measurements.** Percentiles, throughput, CPU memory, `dtype` / `channels_last` / `compile` / `tf32`, and `benchmark_stats` (CLODE `nfe`).
5. **Element-wise FLOPs.** The pointwise counter, checked against hand counts for Zero-DCE's curve iterations.
6. **Tags.** `tags` in the registry and `select.tags`. This is small and can move earlier.

After each phase, run `uv run ruff check`, `uv run mypy` (if mon's CI runs it), and `uv run pytest` (fast suite). Run GPU tests only when `nvidia-smi` shows the GPU is free.

## 6. First suite: curve methods across resolutions

Once phases 1–2 are done (phase 6 shortens the config), run `configs/benchmark/curve.yaml` on the Jetson AGX Orin 32 GB (`agx_orin_32gb`, `vsw-lp-agxorin32gb`; needs the source-built PyTorch, 7.1) and the RTX 3090 (`rtx_3090`, `vsw-lp-i77700`), write it up as the wiki page `curve_efficiency_exp`, and copy the raw files to `wiki/raw/experiments/curve_efficiency_exp/`.

Models: every curve method, plus SCI as the fast reference:

- `zero_dce`
- `zero_dce++` and `zero_dce_tiny` at `scale_factor` 1 and 12
- `rf_zero_dce`, `zero_didce`, and `zero_leinr`
- `self_dace`, with and without its denoiser
- `self_dace++` Small and Tiny
- `sce` (`SCE_Weights.SICE`, the owner's own run, since no weights are released)
- `clode` (`sice_me`, 1 warm-up pass, 3 timed passes, real images only)
- `sci`

SGZ is left out because its network is identical to Zero-DCE++'s.

Sizes:

- `testkit_efficiency`, so Zero-DCE, Zero-DCE++, CLODE, and SCI can be checked against the 2026-11-19 study;
- a √2 sweep from 256 to 8192;
- max size.

Settings: float32 first, then a float16 pass once phase 4 is in. On the Orin, use power mode MAXN (recorded in the environment). Its memory is shared with the CPU, so the maximum size is bounded by the system's 30 GB rather than by separate VRAM; cap PyTorch with `torch.cuda.set_per_process_memory_fraction` so an oversized input fails with OOM instead of swapping.

### 6.1 Interim run on the Orin (2026-12-06)

Before the suite runner exists, the study was run on the Orin with a script that calls today's `benchmark()` once per model variant, on `testkit_efficiency` and the √2 sweep (stopping at the first OOM), and writes into the layout of 3.2. Details:

- Setup: float32, batch size 1, MAXN, PyTorch capped at 75% of memory, mon `0d50ed8` (SCE with its own weights: `6c6f8a6`, 2026-12-07).
- All 16 variants completed, with OOM as the only failure. SCI, the `scale_factor=12` variants, and SCE run every size up to 8K and 8192²; the other full-resolution networks run out of memory at 8K, and CLODE already at 4K.
- Results: `runs/benchmark/agx_orin_32gb/<model>/<variant>_<YYYY-MM-DD>.*`; the summary, run logs, and both scripts (`curve_bench.py`, `summarize.py`) are in `_suites/curve_2026-12-06/`, archived in `archives/runs/benchmark/agx_orin_32gb.zip`.
- No max-size bisection, element-wise counts, or percentiles yet; these wait for phases 2, 4, and 5. The write-up goes to the wiki page above, not into this file.

## 7. Open questions

1. **Edge device (decided 2026-12-06):** yes; see 7.1.
2. **Element-wise FLOPs:** count them in `FlopCounterMode`, which keeps one tool, or use fvcore/thop-style estimates?
3. **Configs folder:** add a top-level `configs/benchmark/`, or ship the suites inside the package (`mon/runners/configs/`) so that `mon benchmark suite=curve` works after `pip install`?
4. **Release:** the playground pins mon `v3.0.1`. Tag 3.0.2 now with the curve models, or after phases 1–2?

### 7.1 Jetson AGX Orin environment

mon's lock (`torch 2.15.0+cu132`) requires a CUDA 13 driver. JetPack 6 (L4T R36.4.7) ships CUDA 12.6, PyTorch's `cu126` aarch64 wheels have no `sm_87` kernels, and NVIDIA's Jetson wheels stop at PyTorch 2.11 on Python 3.10. The Orin therefore uses PyTorch 2.15.0 and torchvision 0.29.2 built from source (`sm_87`, CUDA 12.6, cuDNN 9.3, Python 3.14; no NCCL and no flash or memory-efficient attention). They are installed with mon (editable) in an environment outside the repo, `~/envs/mon_jetson`, so `uv.lock` and `.venv` do not change. The build steps, the reinstall command, and the need to set `DATA_DIR` by hand are recorded in the machine profile (`../../coord/machines/vsw-lp-agxorin32gb.md`).
