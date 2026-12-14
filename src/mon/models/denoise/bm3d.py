"""BM3D: block-matching and 3-D collaborative filtering for additive white Gaussian noise.

A PyTorch port of BM3D that follows the authors' reference package (``bm3d`` 4.x, Tampere University)
with its default ``"np"`` profile for white noise. Both stages use a grid of 8 × 8 reference blocks
every 3 pixels (plus the last row and column):

1. Hard thresholding. For each reference block, block matching searches the noisy image within
   ±19 pixels. It keeps at most 16 blocks whose sum of squared differences is at most
   ``3000 · 64 / 255²`` times the image's squared value range, and stacks them into a group. The
   group goes through a 2-D bior1.5 transform per block and a 1-D Haar transform across blocks.
   Coefficients below ``lambda_thr · σ_k`` are zeroed, and the blocks are transformed back.
2. Wiener filtering. Matching is repeated on the stage-1 estimate (at most 32 blocks; threshold
   ``400 · 64 / 255²`` times its squared range). The same groups are taken from the noisy image and
   from the estimate, both with a 2-D DCT per block and a 1-D Haar transform. The noisy coefficients
   are scaled by ``P² / (P² + mu2 · σ_k²)``, where ``P`` is the estimate's coefficient.

``σ_k`` is the exact noise standard deviation of 3-D coefficient ``k``. Matched blocks often
overlap and so share noise, and bior1.5 isn't orthonormal, so ``σ_k`` comes from the basis
functions' overlap at each pair of blocks' offset, not from ``σ`` alone (Mäkinen et al. 2020). A
group holds the largest power of 2 of matches (at least 2). Each filtered block goes back to its
place, weighted by an 8 × 8 Kaiser window (β = 2) and by the inverse of the group's noise
variance left after filtering. Each pixel's estimate is the weighted mean of the blocks covering it.

A color image (3 channels, ``color=True``) is converted to the reference package's opponent color
space. Each opponent channel is scaled to ``[0, 1]`` by its range, and ``σ`` is scaled to match.
Blocks are matched on the first (luminance) channel only, and each channel is filtered with those
matches. Other channel counts are filtered as they are, with matching on the first channel.

No parameters; any device; not differentiable (block matching is discrete; runs without gradients).
Memory is bounded by processing the search offsets and the groups in chunks.

Differences from the reference package: its filtering is a closed-source binary, so the steps above
follow its Python wrapper, profile, and papers, and its output is not reproduced to the pixel.

- No block-matching correction for noise (its ``gamma``) and no staggered reference grid (its block
  shifts); ties in matching may pick other blocks.
- On the test images (gray and color, σ = 0.05 and 0.15), the stage-1 PSNR agrees within 0.11 dB.
  With both stages it agrees within 0.07 dB, except gray at σ = 0.05, which is 0.3 dB lower
  (``tests/models/denoise/test_bm3d.py``).

Examples:
    >>> import torch
    >>> g = torch.Generator().manual_seed(0)
    >>> clean = torch.linspace(0, 1, 48).expand(1, 1, 40, 48)
    >>> noisy = clean + 0.1 * torch.randn(clean.shape, generator=g)
    >>> denoised = BM3D(sigma=0.1)(noisy)
    >>> bool((denoised - clean).pow(2).mean() < (noisy - clean).pow(2).mean() / 5)
    True

References:
    - Dabov, Foi, Katkovnik, Egiazarian, "Image Denoising by Sparse 3-D Transform-Domain
      Collaborative Filtering", IEEE TIP 2007. https://doi.org/10.1109/TIP.2007.901238
    - Dabov, Foi, Katkovnik, Egiazarian, "Color Image Denoising via Sparse 3D Collaborative
      Filtering with Grouping Constraint in Luminance-Chrominance Space", ICIP 2007.
    - Mäkinen, Azzari, Foi, "Collaborative Filtering of Correlated Noise: Exact Transform-Domain
      Variance for Improved Shrinkage and Patch Matching", IEEE TIP 2020.
    - Reference package: https://pypi.org/project/bm3d/ (``bm3d`` 4.0.3 with ``bm4d`` 4.2.5; the
      tests compare with it).
"""

__all__ = [
    "BM3D",
    "bm3d",
]

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# --- Profile ("np", the reference package's default) ---

_BLOCK         = 8                        # block side, both stages
_STEP          = 3                        # reference-block step, both stages
_HALF_WINDOW   = 19                       # search window ±19 (39 × 39), both stages
_MAX_GROUP_HT  = 16                       # most blocks per group, stage 1
_MAX_GROUP_WIE = 32                       # most blocks per group, stage 2
_TAU_HT        = 3000 * _BLOCK**2 / 255**2  # matching threshold on the sum of squared differences in [0, 1]
_TAU_WIE       = 400 * _BLOCK**2 / 255**2
_BETA          = 2.0                      # Kaiser window β for aggregation
_MIN_GROUP     = 2                        # fewest blocks per group (nearest ones even if above the threshold)

# The reference package's hard-coded 8-point bior1.5 analysis matrix (rows are basis functions; not normalized).
_BIOR15_8 = (
    (0.343550200747110, 0.343550200747110, 0.343550200747110, 0.343550200747110,
     0.343550200747110, 0.343550200747110, 0.343550200747110, 0.343550200747110),
    (-0.225454819240296, -0.461645582253923, -0.461645582253923, -0.225454819240296,
     0.225454819240296, 0.461645582253923, 0.461645582253923, 0.225454819240296),
    (0.569359398342840, 0.402347308162280, -0.402347308162280, -0.569359398342840,
     -0.083506045090280, 0.083506045090280, -0.083506045090280, 0.083506045090280),
    (-0.083506045090280, 0.083506045090280, -0.083506045090280, 0.083506045090280,
     0.569359398342840, 0.402347308162280, -0.402347308162280, -0.569359398342840),
    (0.707106781186550, -0.707106781186550, 0, 0, 0, 0, 0, 0),
    (0, 0, 0.707106781186550, -0.707106781186550, 0, 0, 0, 0),
    (0, 0, 0, 0, 0.707106781186550, -0.707106781186550, 0, 0),
    (0, 0, 0, 0, 0, 0, 0.707106781186550, -0.707106781186550),
)

# Opponent color transform of the reference package (``bm3d.rgb_to(..., "opp")``) and its inverse.
_OPP     = ((1 / 3, 1 / 3, 1 / 3), (0.5, 0.0, -0.5), (0.25, -0.5, 0.25))
_OPP_INV = ((1.0, 1.0, 2 / 3), (1.0, 0.0, -4 / 3), (1.0, -1.0, 2 / 3))

_CHUNK_ELEMENTS = 1 << 25  # rough cap on elements per intermediate tensor


# --- Transforms ---

def _dct_matrix(n: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    """Orthonormal DCT-II matrix (rows are basis functions)."""
    k = torch.arange(n, dtype=torch.float64)[:, None]
    i = torch.arange(n, dtype=torch.float64)[None, :]
    m = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2 / n)
    m[0] /= math.sqrt(2)
    return m.to(dtype=dtype, device=device)


def _haar_matrix(n: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    """Orthonormal Haar matrix for ``n`` a power of 2 (rows are basis functions)."""
    m = torch.ones(1, 1, dtype=torch.float64)
    while m.shape[0] < n:
        size = m.shape[0]
        top  = torch.kron(m, torch.tensor([[1.0, 1.0]], dtype=torch.float64))
        bot  = torch.kron(torch.eye(size, dtype=torch.float64), torch.tensor([[1.0, -1.0]], dtype=torch.float64))
        m    = torch.cat([top, bot]) / math.sqrt(2)
    return m.to(dtype=dtype, device=device)


def _kaiser_2d(dtype: torch.dtype, device: torch.device) -> Tensor:
    w = torch.kaiser_window(_BLOCK, periodic=False, beta=_BETA, dtype=torch.float64)
    return torch.outer(w, w).to(dtype=dtype, device=device)


# --- Block matching ---

def _positions(size: int) -> list[int]:
    """Reference-block coordinates along one side: every ``_STEP``, plus the last."""
    last = size - _BLOCK
    pos  = list(range(0, last + 1, _STEP))
    if pos[-1] != last:
        pos.append(last)
    return pos


def _reference_grid(h: int, w: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """``[R]`` row and column coordinates of the reference blocks (row-major)."""
    rows = torch.tensor(_positions(h), device=device)
    cols = torch.tensor(_positions(w), device=device)
    return rows.repeat_interleave(cols.numel()), cols.repeat(rows.numel())


def _match(guide: Tensor, ref_r: Tensor, ref_c: Tensor, max_group: int, tau: float) -> tuple[Tensor, Tensor, Tensor]:
    """Find the blocks most similar to each reference block.

    Args:
        guide: ``[H, W]`` image to match on.
        ref_r, ref_c: ``[R]`` reference-block coordinates (top-left).
        max_group: Most matches kept per reference block.
        tau: Largest sum of squared differences for a match.

    Returns:
        ``(rows, cols, size)``: ``[R, max_group]`` coordinates of the matches, nearest first (the
        reference block itself first), and ``[R]`` the group size: the largest power of 2 not above
        the number of matches within ``tau`` (at least ``_MIN_GROUP`` when the window has that many).
    """
    h, w     = guide.shape
    device   = guide.device
    span     = torch.arange(-_HALF_WINDOW, _HALF_WINDOW + 1, device=device)
    off_r    = span.repeat_interleave(len(span))
    off_c    = span.repeat(len(span))
    n_refs   = ref_r.numel()
    best_d   = torch.full((n_refs, max_group), torch.inf, dtype=guide.dtype, device=device)
    best_o   = torch.zeros((n_refs, max_group), dtype=torch.long, device=device)
    chunk    = max(1, min(off_r.numel(), _CHUNK_ELEMENTS // max(h * w, n_refs)))
    area     = _BLOCK * _BLOCK
    for start in range(0, off_r.numel(), chunk):
        dr, dc   = off_r[start:start + chunk], off_c[start:start + chunk]
        shifted  = torch.stack([torch.roll(guide, (-int(a), -int(b)), (0, 1)) for a, b in zip(dr, dc, strict=True)])
        ssd      = F.avg_pool2d((shifted - guide).square()[:, None], _BLOCK, stride=1)[:, 0] * area
        d        = ssd[:, ref_r, ref_c]                                     # [K, R]
        cand_r   = ref_r[None] + dr[:, None]
        cand_c   = ref_c[None] + dc[:, None]
        valid    = (cand_r >= 0) & (cand_r <= h - _BLOCK) & (cand_c >= 0) & (cand_c <= w - _BLOCK)
        d        = torch.where(valid, d, torch.inf)
        d        = torch.where(((dr == 0) & (dc == 0))[:, None], -1.0, d)  # the reference block always comes first
        all_d    = torch.cat([best_d, d.T], dim=1)
        all_o    = torch.cat([best_o, torch.arange(start, start + dr.numel(), device=device).expand(n_refs, -1)], 1)
        best_d, i = torch.topk(all_d, max_group, dim=1, largest=False, sorted=True)
        best_o   = torch.gather(all_o, 1, i)
    count = torch.maximum((best_d <= tau).sum(dim=1), torch.isfinite(best_d).sum(dim=1).clamp(max=_MIN_GROUP))
    size  = 2 ** torch.floor(torch.log2(count.double())).long()
    return ref_r[:, None] + off_r[best_o], ref_c[:, None] + off_c[best_o], size


# --- Collaborative filtering ---

def _filter(
    noisy    : Tensor,
    pilot    : Tensor | None,
    rows     : Tensor,
    cols     : Tensor,
    size     : Tensor,
    sigma    : Tensor,
    transform: Tensor,
    shrink   : float,
) -> Tensor:
    """Filter the groups and aggregate them into an image.

    Args:
        noisy: ``[C, H, W]`` noisy image.
        pilot: ``[C, H, W]`` stage-1 estimate for Wiener filtering; ``None``: hard thresholding.
        rows, cols, size: Matches from ``_match``.
        sigma: ``[C]`` noise standard deviation per channel.
        transform: ``[8, 8]`` 2-D block transform (rows are basis functions).
        shrink: ``lambda_thr`` (hard thresholding) or ``mu2`` (Wiener filtering).

    Returns:
        ``[C, H, W]`` estimate.
    """
    c, h, w  = noisy.shape
    dtype    = noisy.dtype
    device   = noisy.device
    inverse  = torch.linalg.inv(transform)
    auto     = _autocorrelation(transform)                            # [15, 8]
    sigma_sq = sigma.square()[:, None, None, None, None]               # [C, 1, 1, 1, 1]
    window   = _kaiser_2d(dtype, device)
    ar       = torch.arange(_BLOCK, device=device)
    num      = torch.zeros(c, h * w, dtype=dtype, device=device)
    den      = torch.zeros(c, h * w, dtype=dtype, device=device)
    flat_n   = noisy.reshape(c, -1)
    flat_p   = pilot.reshape(c, -1) if pilot is not None else None
    for g in torch.unique(size).tolist():
        haar  = _haar_matrix(g, dtype, device)
        refs  = torch.nonzero(size == g).squeeze(1)
        chunk = max(1, _CHUNK_ELEMENTS // ((c * 4 + g) * g * _BLOCK * _BLOCK))
        for start in range(0, refs.numel(), chunk):
            sel   = refs[start:start + chunk]
            r     = rows[sel, :g][..., None, None] + ar[:, None]         # [M, g, 8, 1]
            q     = cols[sel, :g][..., None, None] + ar[None, :]         # [M, g, 1, 8]
            index = (r * w + q).reshape(-1)                              # [M·g·8·8]
            shape = (c, sel.numel(), g, _BLOCK, _BLOCK)
            coef  = _forward(flat_n[:, index].reshape(shape), transform, haar)
            var_2d = sigma_sq * _group_variance(rows[sel, :g], cols[sel, :g], auto, haar)[None]
            if flat_p is None:
                keep   = coef.abs() > shrink * var_2d.sqrt()
                coef   = coef * keep
                energy = (keep * var_2d).sum(dim=(2, 3, 4))              # [C, M]
            else:
                p      = _forward(flat_p[:, index].reshape(shape), transform, haar).square()
                gain   = p / (p + shrink * var_2d)
                coef   = coef * gain
                energy = (gain.square() * var_2d).sum(dim=(2, 3, 4))
            weight = torch.where(energy > 0, 1 / energy, torch.ones_like(energy))[..., None, None, None] * window
            blocks = _inverse(coef, inverse, haar)
            num.index_add_(1, index, (weight * blocks).reshape(c, -1))
            den.index_add_(1, index, weight.expand(shape).reshape(c, -1))
    return (num / den).reshape(c, h, w)


def _autocorrelation(transform: Tensor) -> Tensor:
    """``[2·8 - 1, 8]``: ``a[d + 7, i] = Σ_x t_i(x) · t_i(x + d)`` for each 1-D basis function ``t_i``."""
    n    = transform.shape[0]
    out  = torch.zeros(2 * n - 1, n, dtype=transform.dtype, device=transform.device)
    for d in range(-n + 1, n):
        lo, hi = max(0, -d), min(n, n - d)
        out[d + n - 1] = (transform[:, lo:hi] * transform[:, lo + d:hi + d]).sum(dim=1)
    return out


def _group_variance(rows: Tensor, cols: Tensor, auto: Tensor, haar: Tensor) -> Tensor:
    """``[M, g, 8, 8]`` noise variance (for unit white noise) of each 3-D coefficient of each group.

    Blocks that overlap share noise, so their 2-D coefficients are correlated: the covariance of
    coefficient ``(i, j)`` of blocks ``a`` and ``b`` is ``a_i(Δr) · a_j(Δc)`` for their offset
    ``(Δr, Δc)``, and the Haar transform across blocks mixes these (exact transform-domain variance).
    """
    n      = auto.shape[1]
    dr     = rows[:, None, :] - rows[:, :, None]                       # [M, g, g]
    dc     = cols[:, None, :] - cols[:, :, None]
    near   = (dr.abs() < n) & (dc.abs() < n)
    ar     = auto[(dr.clamp(-n + 1, n - 1) + n - 1)]                    # [M, g, g, 8]
    ac     = auto[(dc.clamp(-n + 1, n - 1) + n - 1)]
    cov    = ar[..., :, None] * ac[..., None, :] * near[..., None, None]  # [M, g, g, 8, 8]
    return torch.einsum("ka,kb,mabij->mkij", haar, haar, cov)


def _forward(blocks: Tensor, transform: Tensor, haar: Tensor) -> Tensor:
    """``[C, M, g, 8, 8]`` blocks → 3-D group spectra (2-D transform per block, Haar across blocks)."""
    spec = torch.einsum("ij,cmgjk,lk->cmgil", transform, blocks, transform)
    return torch.einsum("hg,cmgil->cmhil", haar, spec)


def _inverse(coef: Tensor, inverse: Tensor, haar: Tensor) -> Tensor:
    spec = torch.einsum("hg,cmhil->cmgil", haar, coef)
    return torch.einsum("ij,cmgjk,lk->cmgil", inverse, spec, inverse)


def _range(x: Tensor) -> float:
    """Value range of all channels; the reference package scales the matching thresholds by its square."""
    return float(x.amax() - x.amin())


def _denoise(image: Tensor, sigma: Tensor, lambda_thr: float, mu2: float, wiener: bool) -> Tensor:
    """Both stages on one ``[C, H, W]`` image with per-channel ``sigma`` ``[C]``."""
    _, h, w  = image.shape
    ref_r, ref_c = _reference_grid(h, w, image.device)
    bior     = torch.tensor(_BIOR15_8, dtype=image.dtype, device=image.device)
    rows, cols, size = _match(image[0], ref_r, ref_c, _MAX_GROUP_HT, _TAU_HT * _range(image) ** 2)
    basic    = _filter(image, None, rows, cols, size, sigma, bior, lambda_thr)
    if not wiener:
        return basic
    rows, cols, size = _match(basic[0], ref_r, ref_c, _MAX_GROUP_WIE, _TAU_WIE * _range(basic) ** 2)
    dct      = _dct_matrix(_BLOCK, image.dtype, image.device)
    return _filter(image, basic, rows, cols, size, sigma, dct, mu2)


@torch.no_grad()
def bm3d(
    image     : Tensor,
    sigma     : float,
    lambda_thr: float = 3.0,
    mu2       : float = 0.4,
    wiener    : bool  = True,
    color     : bool  = True,
) -> Tensor:
    """Denoise ``image`` with BM3D.

    Args:
        image: ``[B, C, H, W]`` or ``[C, H, W]`` float, typically in ``[0, 1]``; H and W at least 8.
        sigma: Noise standard deviation in the image's units (e.g. ``25 / 255`` for σ = 25 on
            8-bit levels); > 0.
        lambda_thr: Hard-threshold multiplier (the reference package's default for white noise,
            3.0; the 2007 paper used 2.7).
        mu2: Noise-variance multiplier in the Wiener shrinkage (reference package: 0.4; paper: 1).
        wiener: Run stage 2. ``False`` returns the hard-thresholding (basic) estimate.
        color: For 3 channels, filter in the opponent color space with matching on luminance, as the
            reference package's ``bm3d_rgb``. ``False``: filter the channels as they are.

    Returns:
        Denoised image, same shape and dtype (not clipped).

    Raises:
        ValueError: If ``sigma <= 0``, or ``image`` isn't 3-D or 4-D or is smaller than 8 × 8.
        TypeError: If ``image`` isn't floating point.
    """
    if image.ndim not in (3, 4):
        raise ValueError(f"image must be [B, C, H, W] or [C, H, W], got shape {tuple(image.shape)}")
    if not image.is_floating_point():
        raise TypeError(f"image must be float, got {image.dtype}")
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    if min(image.shape[-2:]) < _BLOCK:
        raise ValueError(f"image must be at least {_BLOCK}×{_BLOCK}, got {tuple(image.shape[-2:])}")
    if image.ndim == 3:
        return bm3d(image[None], sigma, lambda_thr, mu2, wiener, color)[0]

    work = image if image.dtype in (torch.float32, torch.float64) else image.float()
    outs = []
    for x in work:
        if color and x.shape[0] == 3:
            fwd    = torch.tensor(_OPP, dtype=x.dtype, device=x.device)
            inv    = torch.tensor(_OPP_INV, dtype=x.dtype, device=x.device)
            opp    = torch.einsum("ij,jhw->ihw", fwd, x)
            lo     = opp.amin(dim=(1, 2), keepdim=True)
            span   = (opp.amax(dim=(1, 2), keepdim=True) - lo).clamp_min(1e-12)
            scaled = sigma * fwd.square().sum(dim=1).sqrt() / span.flatten()
            out    = _denoise((opp - lo) / span, scaled, lambda_thr, mu2, wiener)
            outs.append(torch.einsum("ij,jhw->ihw", inv, out * span + lo))
        else:
            per_channel = torch.full((x.shape[0],), sigma, dtype=x.dtype, device=x.device)
            outs.append(_denoise(x, per_channel, lambda_thr, mu2, wiener))
    return torch.stack(outs).to(image.dtype)


class BM3D(nn.Module):
    """BM3D denoising as a parameter-free module (see ``bm3d``).

    Args:
        sigma: Noise standard deviation in the image's units (> 0).
        lambda_thr: Hard-threshold multiplier.
        mu2: Noise-variance multiplier in the Wiener shrinkage.
        wiener: Run the Wiener stage.
        color: Opponent color space for 3-channel images.

    Shapes:
        ``forward(image [B, C, H, W])`` → ``[B, C, H, W]``.
    """

    def __init__(
        self,
        sigma     : float,
        lambda_thr: float = 3.0,
        mu2       : float = 0.4,
        wiener    : bool  = True,
        color     : bool  = True,
    ) -> None:
        super().__init__()
        self.sigma      = sigma
        self.lambda_thr = lambda_thr
        self.mu2        = mu2
        self.wiener     = wiener
        self.color      = color

    def extra_repr(self) -> str:
        return (f"sigma={self.sigma}, lambda_thr={self.lambda_thr}, mu2={self.mu2}, "
                f"wiener={self.wiener}, color={self.color}")

    def forward(self, image: Tensor) -> Tensor:
        return bm3d(image, self.sigma, self.lambda_thr, self.mu2, self.wiener, self.color)
