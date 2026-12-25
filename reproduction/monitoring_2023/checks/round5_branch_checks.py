#!/usr/bin/env python3
"""Round 5 consistency checks for 0.75 and 4/3 PCS conversion branches.

Checks:
  1. pointwise PCS->DV chain rule against central finite differences,
  2. full unified objective directional derivative (data + Tikhonov) of the
     transformed objective at the uniform M0 using the corrected backend and
     the fixed 30 Hz observations.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(MON))
sys.path.insert(0, str(HERE))

import invert  # noqa: E402
import round4_common  # noqa: E402
from case import PCS_KEYS, layered_models  # noqa: E402
from round4_common import BandObjective  # noqa: E402
from round5_common import build_wave, get_observations, make_weights_map  # noqa: E402
from round5_pcs_chain import chain_check, pcs_to_dv_coeff  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=MON / "results_round5" / "branch_checks.json")
    ap.add_argument("--device", default="1:0")
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs" / "round5" / "cache")
    args = ap.parse_args()
    result = {"device": args.device, "branch_checks": {}}
    pcs, _, uniform = layered_models()
    truth_pcs = {k: np.asarray(pcs[0][k], dtype=np.float64) for k in PCS_KEYS}
    m0 = {k: np.asarray(uniform[k], dtype=np.float64) for k in PCS_KEYS}
    shape = m0["phi"].shape

    # 1. pointwise chain check on a small laterally varying model
    rng = np.random.default_rng(20261225)
    small = {
        "phi": 0.3 + 0.01 * rng.standard_normal((12, 12)),
        "cc": 0.05 + 0.005 * rng.standard_normal((12, 12)),
        "sw": 0.5 + 0.05 * rng.standard_normal((12, 12)),
    }
    wave, pcs_l, elastic, uniform_pcs, params, sources, receivers, nrs, nrw, source = build_wave(
        args.device, fdom=30.0, duration=0.8)
    obs, obs_meta = get_observations(
        wave, source, truth_pcs, 30.0, 0.8, args.cache_dir, args.device, verify=True)
    cutoff = 10.0
    D_map = make_weights_map(shape, xi=0.1, beta=1.0)
    original_convert = invert.pcs_to_dv
    original_r4_convert = round4_common.pcs_to_dv
    try:
        for coeff, name in ((0.75, "0.75"), (4.0 / 3.0, "4/3")):
            convert = lambda model, gradient=None, c=coeff: pcs_to_dv_coeff(
                model, c, gradient=gradient)
            invert.pcs_to_dv = convert
            round4_common.pcs_to_dv = convert
            chain_errors = chain_check(small, coeff)
            objective = BandObjective(wave, obs, m0, list(PCS_KEYS), D_map, cutoff,
                                      tikhonov_x=0.01, reg_scope="unified")
            y0 = objective.pack(m0)
            loss0, grad_y, detail = objective.evaluate(y0)
            gnorm = float(np.linalg.norm(grad_y))
            unit = rng.standard_normal(y0.shape)
            unit /= np.linalg.norm(unit)
            v = 0.8 * (grad_y / gnorm) + 0.2 * unit
            v /= np.linalg.norm(v)
            gv = float(np.dot(grad_y, v))
            curve = []
            for h in (3e-2, 1e-2, 3e-3, 1e-3, 3e-4):
                lp, _, _ = objective.evaluate(y0 + h * v, need_grad=False)
                lm, _, _ = objective.evaluate(y0 - h * v, need_grad=False)
                fd = (lp - lm) / (2 * h)
                rel = abs(fd - gv) / max(abs(fd), abs(gv), 1e-30)
                curve.append({"h": h, "fd": float(fd), "grad_dot": gv,
                              "rel_error": float(rel),
                              "sign_agree": bool(np.sign(fd) == np.sign(gv))})
            best = min(curve, key=lambda r: r["rel_error"])
            stable = [r["h"] for r in curve if r["sign_agree"] and r["rel_error"] <= 0.05]
            result["branch_checks"][name] = {
                "vp_mu_coeff": coeff,
                "pcs_chain_relative_errors": chain_errors,
                "pcs_chain_max_relative_error": max(chain_errors.values()),
                "objective_initial": float(loss0),
                "objective_data": float(detail["data"]),
                "objective_penalty": float(detail["penalty"]),
                "gradient_l2_y": gnorm,
                "best_h": best["h"], "best_fd": best["fd"], "best_grad_dot": gv,
                "best_rel_error": best["rel_error"],
                "best_sign_agree": best["sign_agree"],
                "stable_h_range": [min(stable), max(stable)] if stable else [],
                "directional_curve": curve,
            }
            print(f"branch {name}: chain_max={max(chain_errors.values()):.3e} "
                  f"dir_best={best['rel_error']:.3e}@h={best['h']:g} "
                  f"sign={best['sign_agree']} stable={result['branch_checks'][name]['stable_h_range']}",
                  flush=True)
    finally:
        invert.pcs_to_dv = original_convert
        round4_common.pcs_to_dv = original_r4_convert
    result["observation_meta"] = obs_meta
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
