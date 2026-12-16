"""Neural-network building blocks: losses, model helpers, tiled inference.

Layers and losses are added when a ported model needs them; plain ``torch.nn`` and
``torchvision`` cover the rest. Names are re-exported lazily (see ``mon.core``).

Submodules (kept in sync with the code by ``tests/test_namespaces.py``):

    ==========  ===========================================================  ===========================================
    Module      Purpose                                                      Key names
    ==========  ===========================================================  ===========================================
    complexity  Model complexity: parameters, FLOPs/MACs, latency, and peak  profile_complexity, count_flops
                memory.
    losses      Loss functions shared by several models, one module per      ExposureControlLoss, SpatialConsistencyLoss
                family.
    noise       Noise level and SNR of one image, without weights.           estimate_sigma, noise_map, snr_map
    tiling      Tiled inference for large images, blended with a Hann        tiled_forward, tile_starts
                window.
    training    Training recipes: a model's step, loss, init, and official   TrainRecipe
                defaults.
    utils       Model helpers: parameter counts, freezing, device lookup.    count_parameters, freeze, module_device
    ==========  ===========================================================  ===========================================
"""

from typing import TYPE_CHECKING

from mon.core._lazy import make_lazy

_SUBMODULES: tuple[str, ...] = ("complexity", "losses", "noise", "tiling", "training", "utils")

# Public name -> submodule. Keep in sync with each submodule's ``__all__``.
_EXPORTS: dict[str, str] = {
    # complexity
    "Complexity"                : "complexity",
    "count_flops"               : "complexity",
    "measure_latency"           : "complexity",
    "measure_peak_memory"       : "complexity",
    "profile_complexity"        : "complexity",
    # losses
    "ColorConstancyLoss"        : "losses",
    "EdgeAwareSmoothnessLoss"   : "losses",
    "ExposureControlLoss"       : "losses",
    "IlluminationSmoothnessLoss": "losses",
    "Reduction"                 : "losses",
    "SpatialConsistencyLoss"    : "losses",
    "check_reduction"           : "losses",
    "reduce_loss"               : "losses",
    # noise
    "NoiseMap"                  : "noise",
    "NoiseMethod"               : "noise",
    "SNRMap"                    : "noise",
    "estimate_sigma"            : "noise",
    "noise_map"                 : "noise",
    "snr_map"                   : "noise",
    # tiling
    "hann_window_2d"            : "tiling",
    "tile_starts"               : "tiling",
    "tiled_forward"             : "tiling",
    # training
    "StepFn"                    : "training",
    "StepOutput"                : "training",
    "TrainRecipe"               : "training",
    # utils
    "count_parameters"          : "utils",
    "freeze"                    : "utils",
    "module_device"             : "utils",
    "unfreeze"                  : "utils",
}

# Literal list so static tools (mypy, pyright) see the re-exports; must equal sorted(_EXPORTS).
__all__ = [
    "ColorConstancyLoss",
    "Complexity",
    "EdgeAwareSmoothnessLoss",
    "ExposureControlLoss",
    "IlluminationSmoothnessLoss",
    "NoiseMap",
    "NoiseMethod",
    "Reduction",
    "SNRMap",
    "SpatialConsistencyLoss",
    "StepFn",
    "StepOutput",
    "TrainRecipe",
    "check_reduction",
    "count_flops",
    "count_parameters",
    "estimate_sigma",
    "freeze",
    "hann_window_2d",
    "measure_latency",
    "measure_peak_memory",
    "module_device",
    "noise_map",
    "profile_complexity",
    "reduce_loss",
    "snr_map",
    "tile_starts",
    "tiled_forward",
    "unfreeze",
]

__getattr__, __dir__ = make_lazy(__name__, _EXPORTS, _SUBMODULES, globals())


if TYPE_CHECKING:  # Real imports for type checkers and IDEs; never executed.
    from mon.nn.complexity import Complexity, count_flops, measure_latency, measure_peak_memory, profile_complexity
    from mon.nn.losses.reduction import Reduction, check_reduction, reduce_loss
    from mon.nn.losses.retinex import EdgeAwareSmoothnessLoss
    from mon.nn.losses.zero_reference import (
        ColorConstancyLoss, ExposureControlLoss, IlluminationSmoothnessLoss, SpatialConsistencyLoss,
    )
    from mon.nn.noise import NoiseMap, NoiseMethod, SNRMap, estimate_sigma, noise_map, snr_map
    from mon.nn.tiling import hann_window_2d, tile_starts, tiled_forward
    from mon.nn.training import StepFn, StepOutput, TrainRecipe
    from mon.nn.utils import count_parameters, freeze, module_device, unfreeze
