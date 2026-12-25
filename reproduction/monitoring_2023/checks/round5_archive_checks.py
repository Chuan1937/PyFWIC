#!/usr/bin/env python3
"""Checks for the archived PyFWI 0.1.9 (commit 4e0e727) code path."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(MON))

import PyFWI  # noqa: E402
from PyFWI import grad_switcher as gs  # noqa: E402
from PyFWI import rock_physics as rp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=MON / "results_round5" / "archive_checks.json")
    args = ap.parse_args()
    props = dict(k_q=37e9, k_c=21e9, k_w=2.25e9, k_h=0.04e9,
                 mu_q=44e9, mu_c=10e9,
                 rho_q=2650., rho_c=2550., rho_w=1000., rho_h=100., cs=20.)
    rng = np.random.default_rng(20261225)
    model = {
        "phi": 0.3 + 0.01 * rng.standard_normal((8, 8)),
        "cc": 0.05 + 0.005 * rng.standard_normal((8, 8)),
        "sw": 0.5 + 0.05 * rng.standard_normal((8, 8)),
    }
    result = {
        "runtime": {
            "python_prefix": sys.prefix,
            "python": sys.version,
            "PyFWI_file": PyFWI.__file__,
            "rock_physics_file": rp.__file__,
            "grad_switcher_file": gs.__file__,
            "numpy": np.__version__,
        },
        "source_lines": {},
        "pcs_chain_checks": {},
    }
    src_root = Path(PyFWI.__file__).resolve().parent
    for name, rel, line_no in (
        ("rock_physics.py", "rock_physics.py", 589),
        ("grad_switcher.py", "grad_switcher.py", 256),
        ("elastic.cl", "elastic.cl", 485),
    ):
        lines = (src_root / rel).read_text(encoding="utf-8").splitlines()
        result["source_lines"][name] = {
            "line": line_no,
            "text": lines[line_no - 1] if line_no <= len(lines) else None,
            "context": lines[max(0, line_no - 3): min(len(lines), line_no + 3)],
        }
    # archive as-is chain: forward 0.75, analytic grad 4/3
    gweights = {k: rng.standard_normal((8, 8)) for k in ("vp", "vs", "rho")}
    analytic = gs.grad_dv2pcs_gassmann(gweights, props, model, "VRH")
    errors = {}
    for key in ("phi", "cc", "sw"):
        step = 1e-6
        direction = rng.standard_normal((8, 8))
        plus = {**model, key: model[key] + step * direction}
        minus = {**model, key: model[key] - step * direction}
        fp = rp.pcs2dv_gassmann(plus, props, "VRH")
        fm = rp.pcs2dv_gassmann(minus, props, "VRH")
        fd = sum(np.sum(gweights[k] * (fp[k] - fm[k])) for k in ("vp", "vs", "rho")) / (2 * step)
        pred = float(np.sum(analytic[key] * direction))
        errors[key] = float(abs(fd - pred) / max(abs(fd), abs(pred), 1e-12))
    result["pcs_chain_checks"]["archive_as_is_forward_075_grad_43"] = {
        "relative_errors": errors, "max_relative_error": max(errors.values()),
    }
    # same archive gradient against a 4/3 forward (temporarily monkeypatched
    # to an independent 4/3 evaluator)
    from round5_pcs_chain import pcs_to_dv_coeff
    original = rp.pcs2dv_gassmann

    def forward43(m, pr, method):
        return {k: np.asarray(v, dtype=np.float32) for k, v in pcs_to_dv_coeff(m, 4.0 / 3.0).items()}

    try:
        rp.pcs2dv_gassmann = forward43
        analytic43 = gs.grad_dv2pcs_gassmann(gweights, props, model, "VRH")
    finally:
        rp.pcs2dv_gassmann = original
    errors43 = {}
    for key in ("phi", "cc", "sw"):
        step = 1e-6
        direction = rng.standard_normal((8, 8))
        plus = {**model, key: model[key] + step * direction}
        minus = {**model, key: model[key] - step * direction}
        fp = pcs_to_dv_coeff(plus, 4.0 / 3.0)
        fm = pcs_to_dv_coeff(minus, 4.0 / 3.0)
        fd = sum(np.sum(gweights[k] * (fp[k] - fm[k])) for k in ("vp", "vs", "rho")) / (2 * step)
        pred = float(np.sum(analytic43[key] * direction))
        errors43[key] = float(abs(fd - pred) / max(abs(fd), abs(pred), 1e-12))
    result["pcs_chain_checks"]["archive_grad_43_with_forward_43"] = {
        "relative_errors": errors43, "max_relative_error": max(errors43.values()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
