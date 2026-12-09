"""Low-light image enhancement models.

One module per model family; each is listed in ``mon.models.MODELS`` and imported on use:

- ``clode``: CLODE (curve adjustment as a neural ODE; exposure set by the end time ``T``).
- ``colie``: CoLIE (implicit illumination fitted per image; no weights).
- ``dccnet``: DCC-Net (gray, color, and restoration branches with pyramid color embedding).
- ``flol``: FLOL (FFT-amplitude enhancement, then SNR-guided spatial/frequency restoration).
- ``hvi_cidnet``: HVI-CIDNet (two cross-attending branches in the HVI color space).
- ``pairlie``: PairLIE (Retinex decomposition learned from low-light pairs).
- ``retinexnet``: RetinexNet (Retinex decomposition, then illumination adjustment).
- ``rf_zero_dce``: RF Zero-DCE (a trained Zero-DCE run on the inverted image too, so it also darkens).
- ``ruas``: RUAS (unrolled Retinex illumination stages and a denoiser, cells from architecture search).
- ``sce``: SCE (sparse dual control curves as lookup tables, color-spatial interpolation; real-time UHD).
- ``sci``: SCI and SCI++ (self-calibrated illumination).
- ``self_dace``: Self-DACE (adaptive adjustment curves, then a DnCNN-style denoiser; two training stages).
- ``self_dace_pp``: Self-DACE++ (lifting and suppressing curves from disordered modules fused into a loop; Small, Tiny).
- ``sgz``: SGZ (the Zero-DCE++ network trained with a semantic loss; released weights).
- ``uec``: UEC (a three-step pixel-wise curve toward a reference image's exposure; trained on exposure pairs).
- ``zero_dce``: Zero-DCE and Zero-DCE++ (zero-reference curve estimation).
- ``zero_dce_tiny``: Zero-DCE Tiny (Zero-DCE++'s curves from a CSP network of Ghost modules; from the paper).
- ``zero_didce``: Zero-DiDCE (an adaptive curve toward a target light level, set by the image mean).
- ``zero_ig``: Zero-IG (joint denoising and enhancement fitted per image; dataset-trained weights too).
- ``zero_leinr``: Zero-LEINR (two Zero-DCE branches fused by brightness and color, then a Neighbor2Neighbor denoiser).
"""

__all__: list[str] = []
