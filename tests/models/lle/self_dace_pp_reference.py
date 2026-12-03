"""Reference values for the Self-DACE++ parity tests, from the official code (no ``mon`` imports).

Run as a script to regenerate ``OFFICIAL`` in ``test_self_dace_pp.py``:

- the released Small and Tiny weights through the official test-mode networks (``layers=12``);
- formula weights (``formula_state``: no RNG) through the official training-mode networks, with the module order
  fixed to 0, 1, 2, … (``np.random.permutation`` patched), and through the test-mode networks after the official
  ``save_network`` fusion;
- the official loss terms (``new_version`` ``Myloss.py``), weighted as each ``train_1stage.py``, on
  ``self_dace_reference.loss_inputs()``;
- the released Standard pipeline (``stage_2_denoising``: ``litEpoch10.pth`` and ``pre_train_2.pth``) through its
  ``test_2stage.py`` networks (mon: ``self_dace`` with ``SICE_PP_STANDARD``).

    uv run python -I tests/models/lle/self_dace_pp_reference.py <Self-DACE>/codes_SelfDACE/new_version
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
format_literal = _fmt.format_literal
reference_input, loss_inputs, stats = _sd.reference_input, _sd.loss_inputs, _sd.stats

LOSS_WEIGHTS = {  # (exposure, alpha_tv, beta_tv, local_color, global_color), each variant's train_1stage.py
    "small": (5.0, 5000.0, 5000.0, 20000.0, 50.0),
    "tiny" : (5.0, 1e5, 1e5, 1000.0, 10.0),
}


def formula_state(shapes: dict[str, list[int]]) -> dict[str, torch.Tensor]:
    """Deterministic weights for the given parameter shapes; each tensor depends only on its own name."""
    out = {}
    for name, shape in shapes.items():
        k = sum(ord(ch) * (i + 1) for i, ch in enumerate(name)) % 997
        n = 1
        for s in shape:
            n *= s
        i = torch.arange(n, dtype=torch.float64)
        scale = 0.05 if name.endswith("weight") else 0.1
        out[name] = (scale * torch.sin(0.731 * i + 0.013 * k)).float().view(shape)
    return out


def main(code_dir: str) -> dict[str, Any]:
    import numpy as np

    root = Path(code_dir)
    x = reference_input()
    result: dict[str, Any] = {}
    for variant, folder, snapshot in (("small", "stage_1_lit", "Epoch70.pth"),
                                      ("tiny", "stage_1_small_lit", "Epoch100.pth")):
        sys.path.insert(0, str(root / folder))  # train_1stage.py imports dataloader, model, Myloss by name
        for name in ("dataloader", "model", "Myloss", "train_1stage"):
            sys.modules.pop(name, None)
        model = importlib.import_module("model")
        train = importlib.import_module("train_1stage")
        losses = importlib.import_module("Myloss")
        sys.path.pop(0)

        test_net = model.light_net(mode="test", layers=12).eval()
        state = torch.load(root / folder / "snapshots_light" / snapshot, weights_only=True)["net_decay"]
        test_net.load_state_dict(state)
        with torch.no_grad():
            enhanced, alpha, beta = test_net(x)
        result[f"{variant}_release"] = {"enhanced": stats(enhanced), "alpha": stats(alpha), "beta": stats(beta)}

        train_net = model.light_net(mode="train", layers=12)
        shapes = {k: list(v.shape) for k, v in train_net.state_dict().items()}
        train_net.load_state_dict(formula_state(shapes))
        perm, np.random.permutation = np.random.permutation, np.arange
        try:
            with torch.no_grad():
                out_train, a_train, _ = train_net(x, mode="train")
        finally:
            np.random.permutation = perm
        fused = model.light_net(mode="test", layers=12)
        cfg = type("Config", (), {"layers": 12, "snapshots_folder": "/nonexistent/"})()
        save = torch.save
        torch.save = lambda *a, **k: None  # save_network writes the snapshot; only the fusion is wanted
        try:
            train.save_network(fused, train_net, torch.optim.SGD(train_net.parameters(), lr=0.0), cfg, 0)
        finally:
            torch.save = save
        with torch.no_grad():
            out_fused, _, _ = fused.eval()(x)
        result[f"{variant}_formula"] = {"train": stats(out_train), "train_alpha": stats(a_train),
                                         "fused": stats(out_fused)}

        t = loss_inputs()
        w = LOSS_WEIGHTS[variant]
        exp, smo, locl, gcol = losses.L_exp(4, 0.8), losses.L_SMO(), losses.L_localcolor(), losses.L_color()
        result[f"{variant}_terms"] = {
            "exposure"    : (w[0] * torch.mean(exp(t["enhanced"], t["image"]))).item(),
            "alpha_tv"    : (w[1] * smo(t["alpha"])).item(),
            "beta_tv"     : (w[2] * smo(t["beta"])).item(),
            "local_color" : (w[3] * torch.mean(locl(t["enhanced"], t["image"]))).item(),
            "global_color": (w[4] * torch.mean(gcol(t["enhanced"]))).item(),
        }
    st2 = _load(root / "stage_2_denoising" / "model.py", "sdpp_stage2_model")
    light, denoise = st2.light_net().eval(), st2.denoise_net().eval()
    snap = root / "stage_2_denoising" / "snapshots_denoise"
    light.load_state_dict(torch.load(snap / "litEpoch10.pth", weights_only=True)["net"])
    denoise.load_state_dict(torch.load(snap / "pre_train_2.pth", weights_only=True)["net"])
    with torch.no_grad():
        stage1, _, _ = light(x)
        result["standard_release"] = {"light": stats(stage1), "enhanced": stats(denoise(stage1))}
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(f"# Generated from the official code (new_version) with torch {torch.__version__}.")
    print(format_literal("OFFICIAL", main(sys.argv[1])))
