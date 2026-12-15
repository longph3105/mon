# Changelog

## 3.0.2.dev0 — Unreleased

### Added

- Copy-paste augmentation (`mon.data.augment`) for detection and instance and semantic segmentation, written from the papers (Ghiasi et al. 2021; Dwibedi et al. 2017):
  - `CopyPaste` pastes objects from a `CutoutPool` of RGBA files, a `DatasetSource` (instances in another dataset), or an `ObjectList`. It updates boxes (in any format), labels, instance masks, and semantic and instance maps, and drops objects that end up fully covered.
  - Placement is in pixels (`PixelPlacement`), at the objects' original positions (`OriginalPlacement`), or in meters on the ground through a pinhole `Camera` (`BEVPlacement`, perspective-correct sizes).
  - Blending is alpha, Gaussian-feathered, Poisson, or histogram-matched (`AlphaBlend`, `GaussianBlend`, `PoissonBlend`, `HistogramMatch`).
  - `MultiClassCopyPaste` sets each class separately, and `BatchCopyPaste` pastes between the samples of a batch as a `collate_fn`.
  - `tools/extract_cutouts.py` writes cutouts from COCO JSON (polygons or RLE) or Cityscapes-style instance-ID maps.
- In-place copy-paste for stationary cameras (`InPlaceCopyPaste`, `InPlaceBank`; Otgonbold et al., CVPRW 2024, written from the paper): pastes objects from other frames of the same camera and time of day at their original positions, without overlap, up to `n_per_class` per class. `BlurOutsideROI` blurs the area outside a camera's labeled boxes (the paper's UA-DETRAC step), and `tools/in_place_augment.py` writes augmented copies of `fisheye8k` and `ua_detrac`. The paper's results are not reproduced yet.
- BM3D (`bm3d`): block matching and 3-D collaborative filtering for white Gaussian noise (`sigma` in the image's units), in PyTorch, so it runs on the GPU (color 4K in about 10 s on an RTX 3090). Follows the reference `bm3d` 4.x package's default profile, with opponent color for RGB and exact coefficient variances for overlapping blocks; PSNR within 0.07 dB of the package on the test images, except gray at σ = 0.05 (0.3 dB lower). `wiener=False` gives the hard-thresholding estimate.
- UEC (`uec`): unsupervised exposure correction toward a reference image's exposure, with the three released weights (`msec`, the default; `radiometry`; `tv_msec`, the paper commit's), matching the official code. Recipes `released` (no TV loss, native size) and `paper` (TV loss, 448×448) train on `msec_pairs`. MSEC test at 256×256: PSNR 18.82 (`tv_msec` 19.30; paper 18.756); retrains with either recipe give 18.04–18.72 (not reproduced).
- `msec_pairs`: MSEC training pairs as UEC draws them, two exposures of one scene plus a darker and a brighter exposure of another.
- `mon predict reference=<image>`: the reference image for models that need one (`needs_reference`); the default comes from the weights' `meta["reference"]`.
- NVIDIA Jetson support (Linux aarch64, JetPack 6, Python 3.14): `uv sync` installs self-built torch 2.15.0 and torchvision 0.29.2 wheels for CUDA 12.6 and sm_87 from the `jetson-wheels-torch2.15` pre-release, and the lock now covers Linux aarch64.
- `SCE_Weights.SICE`, the default: SCE trained with `SCE_RECIPE` (no weights are released); UHD-LL 18.81 / 0.570 (paper: 18.546 / 0.677).
- `SelfDACEPP_Weights.SICE_TINY_RETRAIN` and `SICE_SMALL_RETRAIN`: Self-DACE++ retrained with the official recipes to the release snapshots' epochs (LOL-v1 Tiny 17.42, release 17.65; Small 15.13, release 16.55).
- LOL-Blur (`lol_blur`, `lol_blur_noiseless`): LEDNet's joint low-light and deblurring set, 170 train / 30 test videos of 60 frames (10,200 / 1,800 pairs at 1120×640); `lol_blur` pairs the dark, blurry, noisy frames with the bright sharp targets (LEDNet), `lol_blur_noiseless` the noise-free blurry frames (HVI-CIDNet). The other upstream versions (`low_sharp`, `high_sharp_original`) are kept in the folder.
- BMD-45 (`bmd_45`): CCTV vehicle detection in Bengaluru traffic, 35,752 train / 10,178 val images at 1920×1080 with 372,890 / 106,292 boxes in 13 classes (YOLO labels; COCO kept per split); 56 upstream images whose labels don't fit their size are left out.
- Rain13K (`rain13k`) and its test sets (`rain13k_rain100h`, `rain13k_rain100l`, `rain13k_test100`, `rain13k_test1200`, `rain13k_test2800`): MPRNet / Restormer's composite synthetic deraining set, 13,711 train pairs, from an unofficial mirror (the official links are gone).
- Snow100K (`snow100k`, `snow100k_s`, `snow100k_m`, `snow100k_l`, `snow100k_real`): DesnowNet's synthetic snow set, 50,000 train triples (snowy, snow-free, snow mask as `snow_mask`) and three test sets by snowflake size (16,611 / 16,588 / 16,801), plus 1,329 real snowy photos without reference.
- Real paired deweathering sets (`gt_rain`, `weather_stream_rain`, `weather_stream_snow`): GT-RAIN (rain, train / val / test) and WeatherStream (rain and snow train, shared mixed-weather test); many degraded frames pair with one clean frame per scene.
- `SelfDACE_Weights.SICE_RETRAIN`: Self-DACE retrained with the official recipes (LOL-v1 16.90; release 19.15).
- RF Zero-DCE (`rf_zero_dce`): a trained Zero-DCE run forward, backward (on the inverted image, so it darkens) or fused (both, interleaved), with `mode`. It loads Zero-DCE's weights; `mon train model=rf_zero_dce` trains DCE-Net with Zero-DCE's recipe.
- `ZeroDCE.estimate`: the curve maps alone, without applying them.
- Self-DACE (`self_dace`): adaptive adjustment curves (stage I), then a DnCNN-style denoiser (stage II); `denoise=False` gives the stage-I image. Two training recipes follow the official scripts: `mon train model=self_dace` trains stage I, then `mon train model=self_dace recipe=stage2 weights=<stage-I best.pt>` trains the denoiser with stage I fixed.
- Named training recipes: a model's `train` entry can name several recipes (`{name: "module:RECIPE"}`, the first the default), chosen with `recipe=<name>` (`TrainConfig.recipe`); `mon.runners.trainer.recipe_names` lists them.
- Zero-DiDCE (`zero_didce`): an adaptive curve pulling the image toward a target light level, its iterations and amplitude set by the image mean, with the released weights (`lol`; LOL PSNR 17.94, paper 18.23). The training script isn't released: `ZeroDiDCELoss` is rebuilt from the bytecode of its `Myloss`, and the recipe follows the paper.
- SCE (`sce`): sparse dual control curves on a 16 × 16 grid, turned into 8-bit lookup tables and applied by color-spatial interpolation (`interpolation="csi"`, or `"bilinear"`, `"dense"`), with SCEglobal as `global_curve`. Trains densely with the paper's losses and settings (`SCELoss`; the official `train.py` is a simplified script). No released weights. The released Triton CSI kernels have spatial-weight bugs; `csi` computes the intended interpolation.
- Self-DACE++ (`self_dace++`): lifting and suppressing adaptive curves from disordered modules, trained in a random order and fused into one looped module for inference; variants Small and Tiny (`variant`), with the released weights (`sice_small`, `sice_tiny`) and one training recipe each (`recipe=small|tiny`). Only the released Tiny reproduces the paper (LOL PSNR 17.65); the released Small gives 16.55 (paper: 18.91).
- `self_dace` weights `sice_pp_standard`: the Self-DACE++ release's Standard model (Self-DACE's network, Luminance-Net fine-tuned, denoiser without `tanh`: `denoise_tanh`); LOL PSNR 19.42 (paper: 19.69).
- Weights can carry constructor arguments: `meta["model_args"]`, applied by `mon.models.load` under the caller's arguments (e.g. the fused layout of the Self-DACE++ release).
- Zero-LEINR (`zero_leinr`): two Zero-DCE branches (brightness, and color by a color angle loss) fused by brightness and color direction, then a Neighbor2Neighbor U-Net denoiser. `mon train model=zero_leinr` follows the official script: three optimizers updated in turn on each noisy batch. No released weights; `merge_official` combines the official per-part checkpoints.
- `zero_leinr` weights `sice_me` (the default): an own run of its recipe, epoch 100 (`lol_v1` PSNR 18.10, paper 18.02; full-size `sice_under` 14.47, paper 17.48 on its 1200×900 set, not reproduced).
- Zero-DCE Tiny (`zero_dce_tiny`): Zero-DCE++'s shared curve map from DCE-Net Tiny (a CSP split and Ghost modules, 2,731 parameters), trained with Zero-DCE++'s losses plus a channel consistency loss (`ZeroDCETinyLoss`). No code or weights are released: the layout follows the paper's figure and parameter counts, and the recipe its text (the channel loss's softmax is a guess).
- `zero_dce_tiny` weights `sice_me` (the default): an own run of its recipe, best epoch 93 (`scale_factor=12`: `sice_under` PSNR 16.20, `lol_v1` 17.24; the paper's SICE Part 2 16.50 isn't reproduced).
- Training recipes with several optimizers can update more than one per step (`schedule` returns a tuple, updated in order on the same batch, each with its own forward pass), give one step function per optimizer (`step={name: fn}`), and set each optimizer's optimizer, scheduler and clipping (`per_optimizer` in `mon train`). Step functions see the 0-based `epoch` and `epochs` in the batch.
- `scheduler.interval` (`mon train`): `"step"` steps the LR schedule after every optimizer update instead of every epoch (`step` and `multistep` only).
- MSEC (`msec`): Afifi et al.'s exposure-errors dataset, five exposures (EV −1.5 … +1.5) per FiveK scene with Expert C's target; one sample per exposure. `msec_expert_{a,b,d,e}` are its test split with another expert's targets.
- LCDP (`lcdp`): LCDPNet's 1,733 pairs of images with both over- and underexposed regions and their references (1,415 train, 100 val, 218 test), the data of RF Zero-DCE's paper.
- MS COCO 2017 (`coco`): 118,287 train / 5,000 val images in the detection layout, 80 classes (YOLO ids 0–79; the COCO id kept as `source_id`), crowd regions left out of the YOLO labels.
- LVIS v1 (`lvis`): 1,203-class detection labels on the COCO 2017 images (100,170 train / 19,809 val), read from `coco` through each split's `images.txt`; `classes` comes from the folder's `classes.txt`.
- LLVIP (`llvip`): 15,488 aligned visible-infrared pairs with pedestrian boxes (12,025 train / 3,463 test); samples carry the infrared image as `infrared`.
- UA-DETRACT (`ua_detrac`): vehicle detection in traffic video, 82,085 train / 56,167 test labelled frames, 4 classes (car, bus, van, others); the upstream XMLs with tracks are kept in the dataset folder.
- GoPro (`gopro`, `gopro_gamma`): GOPRO_Large dynamic-scene deblurring, 2,103 train / 1,111 test blurry/sharp pairs at 1280×720; `gopro_gamma` uses the gamma-corrected blurry frames.
- RealBlur (`realblur_j`, `realblur_r`): real-world motion deblurring, 3,758 train / 980 test pairs each; RealBlur-J (camera JPEG pipeline) and RealBlur-R (from raw) as separate datasets.
- IndraEye (`indraeye_eo`, `indraeye_ir`): aerial EO and IR detection, 12 classes; 2,026 / 60 EO and 2,963 / 58 IR images, one detection layout per sensor under `indraeye/`.
- BDD100K (`bdd100k_det`, `bdd100k_seg`, `bdd100k_drivable`): driving scenes; detection (70k / 10k / 20k, 10 classes, with weather and time-of-day in COCO), semantic segmentation (10K subset, Cityscapes train ids) and drivable area (masks on the detection images via `images.txt`).
- Real-haze dehazing sets (`o_haze`, `i_haze`, `dense_haze`, `nh_haze`): Ancuti et al.'s NTIRE 2018–2020 benchmarks, paired layout, NTIRE challenge splits.
- TrafficCAM segmentation (`traffic_cam`, `traffic_cam_unlabelled`): fixed-camera traffic frames from eight Indian cities, 10 classes plus background, official benchmark splits; the unlabelled frames for semi-supervised training.
- RESIDE dehazing sets (`reside_its`, `reside_sots_indoor`, `reside_sots_outdoor`, `reside_hsts`, `reside_hsts_real`, `reside_rtts`): ITS train (the authors' 10,000-clear / 100,000-hazy Box release), SOTS, HSTS and RTTS (detection, 5 classes); many hazy images pair with one clear image.
- `ClampPixels` (`mon.data`): clamps float images and videos to a range (default `[0, 1]`); masks, boxes and integer tensors pass through.

### Changed

- `collate` keeps instance `masks` (`[N, H, W]`, one per box) as a per-sample list, like `boxes` and `labels`; it used to try to stack them, which failed when samples had different object counts.
- `mon evaluate` writes `metrics.*` into `runs/eval/<model>/<weights>/<data>/` by default, mirroring the prediction folder under `runs/predict/`, instead of into the prediction folder (one outside `runs/predict/` still gets them).
- Training run folders use ISO dates: `runs/train/<model>/<data>/<YYYY-MM-DD_HHMMSS>[_<name>]` (was `YYYY_MM_DD_HHMMSS`).
- Predict run folders nest the weights: `runs/predict/<model>/<weights>/<data>` (was `<model>[-<weights>]/<data>`); `default` weights are named by their member (`sice_me`), a zero-shot fit is `zero_shot`.

### Fixed

- Training transform: bicubic resizing (`resize`) left pixels outside `[0, 1]` (down to about −0.06 on SICE-ME at 128×128). They are now clamped. Models whose dynamics diverge for negative inputs (CLODE's curve ODE) could crash training with `underflow in dt`.
- `ColorConstancyLoss`: NaN gradients when an image's channel means are exactly equal (e.g. a fully saturated crop). The sum under `sqrt` is now clamped to `1e-12` (`SQRT_MIN`); values and gradients elsewhere are unchanged.
