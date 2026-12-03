"""Reference values for the Zero-DiDCE parity tests, from the official code (no ``mon`` imports).

Run as a script to regenerate ``OFFICIAL`` in ``test_zero_didce.py``: the official ``enhance_net_nopool`` with the
released ``Epoch99.pth`` (the test script's) and with ``formula_state`` weights, one image per call (its means are
over the whole batch), on ``reference_input()`` and on a brighter and a darker version of it (other iterator
branches).

    uv run python -I tests/models/lle/zero_didce_reference.py <Zero-DiDCE>/DiDCE/DiDCE_code
"""

import importlib.util
import sys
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
_pp  = _load(_here / "self_dace_pp_reference.py", "self_dace_pp_reference")
format_literal, reference_input, stats, formula_state = (
    _fmt.format_literal, _sd.reference_input, _sd.stats, _pp.formula_state,
)


def inputs() -> dict[str, torch.Tensor]:
    """Images whose means fall in each branch of the iterator: < 0.1, [0.1, 0.45), ≥ 0.45."""
    x = reference_input()
    return {"dark": x * 0.3, "mid": x, "bright": (x * 2.6).clamp(0, 1)}


def main(code_dir: str) -> dict[str, Any]:
    root = Path(code_dir)
    model = _load(root / "model.py", "didce_model")
    nets = {"release": torch.load(root / "snapshots" / "Epoch99.pth", weights_only=True), "formula": None}
    result: dict[str, Any] = {}
    for kind, state in nets.items():
        net = model.enhance_net_nopool().eval()
        net.load_state_dict(state if state is not None else
                            formula_state({k: list(v.shape) for k, v in net.state_dict().items()}))
        for name, x in inputs().items():
            with torch.no_grad():
                pairs = [net(x[i:i + 1]) for i in range(x.shape[0])]
            result[f"{kind}_{name}"] = {"enhanced": stats(torch.cat([p[0] for p in pairs])),
                                        "curve": stats(torch.cat([p[1] for p in pairs]))}
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(f"# Generated from the official code (Zero-DiDCE 6018687) with torch {torch.__version__}.")
    print(format_literal("OFFICIAL", main(sys.argv[1])))
