"""Shared fixtures."""

import platform
from collections.abc import Callable, Iterator

import pytest
import torch


@pytest.fixture
def tolerance() -> Callable[[float, float], float]:
    """``tolerance(strict, arm_linux)``: the second on Linux aarch64 (the Jetson), the first everywhere else.

    The reference values were not generated there, and its float32 rounding differs from theirs.
    """
    arm_linux = platform.system() == "Linux" and platform.machine() == "aarch64"
    return lambda strict, loose: loose if arm_linux else strict


@pytest.fixture
def regression_device() -> Iterator[torch.device]:
    """CUDA if available, else CPU, with TF32 off so CUDA matches CPU float32 within the regression tolerances."""
    if not torch.cuda.is_available():
        yield torch.device("cpu")
        return
    saved = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield torch.device("cuda")
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved
