"""Reference values for the SCE parity tests, from the official code (no ``mon`` imports). Needs CUDA and Triton.

Run as a script to regenerate ``OFFICIAL`` in ``test_sce.py``:

- ``inference.ipynb``: ``gen_lut`` on fixed parameters, then its Triton kernels on fixed 8-bit images, one image
  per call: both ``multi_lut_kernel`` versions (``triton_CSI``: the earlier with ``ln``, the last with ``log2``
  and 1-D spatial weights) and ``bilinear_lut_kernel`` (``triton_BI``);
- ``train.py`` (``pyiqa`` and ``pytorch_lightning`` stubbed): ``PDGCENet.forward`` in training mode with its last
  layer replaced by ``curve_params()`` (its dense curve and histogram term on a fixed image), and
  ``Module.training_step``'s LUT smoothness term on those parameters.

    uv run python -I tests/models/lle/sce_reference.py <SCE checkout>
"""

import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import torch

_here = Path(__file__).parent


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_fmt = _load(_here.parents[1] / "reference_format.py", "reference_format")
_sd  = _load(_here / "self_dace_reference.py", "self_dace_reference")
format_literal, reference_input, stats = _fmt.format_literal, _sd.reference_input, _sd.stats


def curve_params(batch: int = 2, channels: int = 8, h: int = 16, w: int = 16) -> torch.Tensor:
    """Fixed curve parameters in ``(−1, 1)``, smooth over the grid."""
    i = torch.arange(batch * channels * h * w, dtype=torch.float64).view(batch, channels, h, w)
    y = torch.arange(h, dtype=torch.float64).view(1, 1, h, 1)
    x = torch.arange(w, dtype=torch.float64).view(1, 1, 1, w)
    return (0.9 * torch.sin(0.3 * y + 0.2 * x + 0.05 * i / (h * w))).float()


def image_levels(batch: int = 2, h: int = 37, w: int = 53) -> torch.Tensor:
    """Fixed 8-bit images (``uint8``) with smooth regions and edges."""
    y = torch.arange(h, dtype=torch.float64).view(1, 1, h, 1)
    x = torch.arange(w, dtype=torch.float64).view(1, 1, 1, w)
    c = torch.arange(3, dtype=torch.float64).view(1, 3, 1, 1)
    b = torch.arange(batch, dtype=torch.float64).view(batch, 1, 1, 1)
    v = 90 + 80 * torch.sin(0.21 * x * (c + 1) + 0.13 * y + b) * torch.cos(0.07 * y - 0.05 * x * (b + 1))
    v = v + 40 * ((x + 2 * y) % 17 < 5)
    return v.round().clamp(0, 255).to(torch.uint8)


def _notebook_cells(root: Path) -> list[str]:
    nb = json.loads((root / "inference.ipynb").read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _train_module(root: Path) -> Any:
    stubs = {"pyiqa": types.ModuleType("pyiqa"), "pytorch_lightning": types.ModuleType("pytorch_lightning"),
             "pytorch_lightning.callbacks": types.ModuleType("pytorch_lightning.callbacks")}
    stubs["pytorch_lightning"].LightningModule = torch.nn.Module  # type: ignore[attr-defined]
    stubs["pytorch_lightning.callbacks"].ModelCheckpoint = object  # type: ignore[attr-defined]
    sys.modules.update(stubs)
    return _load(root / "train.py", "sce_train")


def main(code_dir: str) -> dict[str, Any]:
    root, dev = Path(code_dir), torch.device("cuda")
    cells = _notebook_cells(root)
    tmp = Path(tempfile.mkdtemp())  # Triton compiles from source files, so the cells go to files
    first, last = (next(c for c in cells if key in c) for key in ("def gen_lut", "tl.log2"))
    (tmp / "sce_cell_lut.py").write_text("import torch\n" + first)  # gen_lut, triton_BI (an older triton_CSI)
    (tmp / "sce_cell_csi.py").write_text(last)     # the last triton_CSI
    early, late = _load(tmp / "sce_cell_lut.py", "sce_cell_lut"), _load(tmp / "sce_cell_csi.py", "sce_cell_csi")

    params = curve_params().to(dev)
    init = (torch.arange(0, 256).view(1, 256, 1, 1).repeat(1, 1, 16, 16) / 255).to(dev)
    lut = torch.cat([early.gen_lut(p[None], init) for p in params])  # gen_lut broadcasts for one image only
    lut8 = (lut * 255).to(dtype=torch.uint8)
    image = image_levels().to(dev)
    color = torch.nn.functional.interpolate(image.float(), (16, 16))
    # one image per call: the kernels overwrite their spatial weights inside the batch loop
    def per_image(fn: Any, *args: torch.Tensor) -> torch.Tensor:
        return torch.cat([fn(*(a[i:i + 1].contiguous() for a in args)) for i in range(image.shape[0])])

    luts, levels = lut8.float(), image.float()
    result: dict[str, Any] = {
        "lut"     : stats(lut),
        "csi_ln"  : stats(per_image(early.triton_CSI, luts, color, levels)),  # 2-D spatial weights, ln
        "csi_last": stats(per_image(late.triton_CSI, luts, color, levels)),   # log2, 1-D spatial weights
        "bilinear": stats(per_image(early.triton_BI, luts, levels)),
    }

    train = _train_module(root)
    net = train.PDGCENet(iter=4).to(dev).train()
    fixed = curve_params().to(dev)
    net.final = _Fixed(fixed)  # its own layout differs from the paper's: feed the fixed parameters
    x = reference_input().to(dev)
    with torch.no_grad():
        res, _, loss_his, curve = net(x)
    logged: dict[str, float] = {}
    with torch.no_grad():
        train.Module.training_step(_Caller((res, x, loss_his, curve), logged), x, 0)
    result["train"] = {"enhanced": stats(res), "his": loss_his.item(), "lut_tv": logged["train/loss_tv"]}
    return result


class _Fixed(torch.nn.Module):
    """Replaces ``PDGCENet.final``: returns fixed curve parameters."""

    def __init__(self, value: torch.Tensor) -> None:
        super().__init__()
        self.value = value

    def forward(self, _features: torch.Tensor) -> torch.Tensor:
        return self.value


class _Caller:
    """Stands in for the LightningModule in ``training_step``: returns fixed outputs, records ``log`` calls."""

    def __init__(self, outputs: tuple, logged: dict[str, float]) -> None:
        self.model, self._outputs, self._logged = types.SimpleNamespace(iter=4), outputs, logged

    def log(self, key: str, value: torch.Tensor, **_: Any) -> None:
        self._logged[key] = value.item()

    def __call__(self, _x: Any) -> tuple:
        return self._outputs


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(f"# Generated from the official code (cgwu1999/SCE) with torch {torch.__version__}.")
    print(format_literal("OFFICIAL", main(sys.argv[1])))
