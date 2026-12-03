# Changelog

## 3.0.2.dev0 — Unreleased

### Added

- RF Zero-DCE (`rf_zero_dce`): a trained Zero-DCE run forward, backward (on the inverted image, so it darkens) or fused (both, interleaved), with `mode`. It loads Zero-DCE's weights; `mon train model=rf_zero_dce` trains DCE-Net with Zero-DCE's recipe.
- `ZeroDCE.estimate`: the curve maps alone, without applying them.
- Self-DACE (`self_dace`): adaptive adjustment curves (stage I), then a DnCNN-style denoiser (stage II); `denoise=False` gives the stage-I image. Two training recipes follow the official scripts: `mon train model=self_dace` trains stage I, then `mon train model=self_dace recipe=stage2 weights=<stage-I best.pt>` trains the denoiser with stage I fixed.
- Named training recipes: a model's `train` entry can name several recipes (`{name: "module:RECIPE"}`, the first the default), chosen with `recipe=<name>` (`TrainConfig.recipe`); `mon.runners.trainer.recipe_names` lists them.
- `scheduler.interval` (`mon train`): `"step"` steps the LR schedule after every optimizer update instead of every epoch (`step` and `multistep` only).
- `ClampPixels` (`mon.data`): clamps float images and videos to a range (default `[0, 1]`); masks, boxes and integer tensors pass through.

### Changed

- Training run folders use ISO dates: `runs/train/<model>/<data>/<YYYY-MM-DD_HHMMSS>[_<name>]` (was `YYYY_MM_DD_HHMMSS`).

### Fixed

- Training transform: bicubic resizing (`resize`) left pixels outside `[0, 1]` (down to about −0.06 on SICE-ME at 128×128). They are now clamped. Models whose dynamics diverge for negative inputs (CLODE's curve ODE) could crash training with `underflow in dt`.
- `ColorConstancyLoss`: NaN gradients when an image's channel means are exactly equal (e.g. a fully saturated crop). The sum under `sqrt` is now clamped to `1e-12` (`SQRT_MIN`); values and gradients elsewhere are unchanged.
