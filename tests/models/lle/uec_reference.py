"""Reference values for the UEC parity tests, from the official code (no ``mon`` imports).

Run as a script to regenerate ``OFFICIAL`` in ``test_uec.py``: the three released files through the official
``UECNetwork``, applied three times toward a fixed reference as ``UECModel.forward`` does at test time (batch 1,
as the official scripts), plus one training step's loss terms (``UECModel.backward``; ``TVLoss`` as in the
paper's commit) on fixed tensors. ``models/uec/networks.py`` and ``loss.py`` are loaded by path; the rest of the
repository (options, datasets, visdom) is not imported.

    uv run python -I tests/models/lle/uec_reference.py <uec_code checkout> <dir with uec_msec.pt, uec_radiometry.pt,
        uec_tv_msec.pt>
"""

import importlib.util
import sys
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

_here = Path(__file__).parent


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_fmt = _load(_here.parents[1] / "reference_format.py", "reference_format")
_sd  = _load(_here / "self_dace_reference.py", "self_dace_reference")
format_literal, stats = _fmt.format_literal, _sd.stats

WEIGHTS = ("uec_msec", "uec_radiometry", "uec_tv_msec")


def reference_pair(h: int = 40, w: int = 70) -> tuple[torch.Tensor, torch.Tensor]:
    """A fixed dark input ``[1, 3, h, w]`` and a brighter reference ``[1, 3, 50, 50]`` (no RNG)."""
    x = _sd.reference_input(batch=1, h=h, w=w)  # in [0.02, 0.5]
    ref = _sd.reference_input(batch=1, h=50, w=50) * 1.6 + 0.1
    return x, ref.clamp(0, 1)


def loss_inputs() -> dict[str, torch.Tensor]:
    """Fixed ``enhanced``, ``target``, ``dark``, ``bright`` ``[1, 3, 24, 36]`` for the loss terms."""
    base = _sd.reference_input(batch=4)
    return {"enhanced": base[0:1], "target": base[1:2] * 1.3, "dark": base[2:3] * 1.4, "bright": base[3:4]}


def main(code_dir: str, weights_dir: str) -> dict[str, Any]:
    root = Path(code_dir) / "models" / "uec"
    nets, losses = _load(root / "networks.py", "uec_networks"), _load(root / "loss.py", "uec_loss")
    x, ref = reference_pair()
    result: dict[str, Any] = {}
    for name in WEIGHTS:
        net = nets.UECNetwork().eval()
        net.load_state_dict(torch.load(Path(weights_dir) / f"{name}.pt", map_location="cpu", weights_only=True))
        with torch.no_grad():
            y, alphas = x, []
            for _ in range(3):  # UECModel.forward
                y, vals = net(y, ref)
                alphas.append(vals[0].item())
        result[name] = {"enhanced": stats(y), "alpha": alphas}

    t = loss_inputs()
    result["loss"] = {  # UECModel.backward: cri_pix = MSELoss, monopoly, TVLoss (9578ef1)
        "restoration": torch.nn.MSELoss()(t["enhanced"], t["target"]).item(),
        "monopoly"   : torch.mean(F.relu(t["dark"] - t["bright"])).item(),
        "tv"         : losses.TVLoss()(t["enhanced"]).item(),
    }
    return result


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(f"# Generated from the official code (BeyondHeaven/uec_code b90ac63) with torch {torch.__version__}.")
    print(format_literal("OFFICIAL", main(sys.argv[1], sys.argv[2])))
