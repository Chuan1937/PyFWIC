#!/usr/bin/env python3
"""Round 4 consistency checks:
  * initial Sw physical gradient: only-Sw vs joint inversion (same M0, same
    objective/scale), with unified regularization vs old active-only scaling,
  * directional derivative spot checks of the diagonal-transformed objective
    for original / illumination / parameter-scale / pseudo-Hessian variants.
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

from case import PCS_KEYS, PCS_LIMITS, layered_models, pcs_to_dv  # noqa: E402
from invert import pressure  # noqa: E402
from round4_common import (BASE_WEIGHTS, BandObjective, build_wave,  # noqa: E402
                           prepare_band_preconditioner)


def rel(a, b):
    denom = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)), 1e-30)
    return float(np.linalg.norm(a - b) / denom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=MON / "results_round4" / "checks.json")
    ap.add_argument("--device", default="0:1")
    args = ap.parse_args()
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    wave, pcs, elastic, initial_pcs, parameters, sources, receivers, nrs, nrw, source = build_wave(
        args.device, energy_balancing_kernel=True)
    shape = pcs[0]["phi"].shape
    truth_pcs = {k: np.asarray(pcs[0][k], dtype=np.float64) for k in PCS_KEYS}
    m0 = {k: np.asarray(initial_pcs[k], dtype=np.float64) for k in PCS_KEYS}
    obs = pressure(wave, pcs_to_dv(truth_pcs))
    cutoff = 10.0

    result = {"device": args.device, "cutoff_Hz": cutoff,
              "regularization": "unified via full 3-parameter denominator",
              "initial_sw_gradient": {}, "directional_derivative": {}}

    # --- Sw physical gradient consistency at M0, 10 Hz ---
    D_original, _ = prepare_band_preconditioner("original", wave, m0, obs, cutoff, True)
    objective_joint = BandObjective(wave, obs, m0, list(PCS_KEYS), D_original, cutoff,
                                    tikhonov_x=0.01, reg_scope="unified")
    y_joint = objective_joint.pack(m0)
    loss_j, g_y_j, det_j = objective_joint.evaluate(y_joint)
    size = int(np.prod(shape))
    D_joint_flat = objective_joint.D_flat
    # Sw is the last active block in PCS_KEYS order.
    g_sw_joint = (g_y_j[-size:] / D_joint_flat[-size:]).reshape(shape)

    objective_only = BandObjective(wave, obs, m0, ["sw"], D_original, cutoff,
                                   tikhonov_x=0.01, reg_scope="unified")
    y_only = objective_only.pack(m0)
    loss_o, g_y_o, det_o = objective_only.evaluate(y_only)
    g_sw_only = (g_y_o / objective_only.D_flat).reshape(shape)

    objective_old = BandObjective(wave, obs, m0, ["sw"], D_original, cutoff,
                                  tikhonov_x=0.01, reg_scope="active")
    y_old = objective_old.pack(m0)
    loss_old, g_y_old, det_old = objective_old.evaluate(y_old)
    g_sw_old = (g_y_old / objective_old.D_flat).reshape(shape)

    result["initial_sw_gradient"] = {
        "joint_loss": loss_j, "only_sw_loss": loss_o,
        "loss_difference": loss_o - loss_j,
        "only_sw_unified_vs_joint_max_abs_diff": float(np.max(np.abs(g_sw_only - g_sw_joint))),
        "only_sw_unified_vs_joint_rel_l2": rel(g_sw_only, g_sw_joint),
        "only_sw_old_active_reg_vs_joint_max_abs_diff": float(np.max(np.abs(g_sw_old - g_sw_joint))),
        "only_sw_old_active_reg_vs_joint_rel_l2": rel(g_sw_old, g_sw_joint),
        "grad_sw_norm_joint": float(np.linalg.norm(g_sw_joint)),
        "grad_sw_norm_unified_only": float(np.linalg.norm(g_sw_only)),
        "grad_sw_norm_old_only": float(np.linalg.norm(g_sw_old)),
        "grad_sw_deep_ratio_unified_vs_joint": float(
            np.linalg.norm(g_sw_only[65:]) / max(np.linalg.norm(g_sw_joint[65:]), 1e-30)),
    }

    # Laterally varying state test (so horizontal regularization gradients are
    # nonzero, unlike the x-independent layered truth).
    zz, xx = np.mgrid[0:shape[0], 0:shape[1]]
    waves = {
        "phi": 0.02 * np.sin(2 * np.pi * xx / 37.0 + zz / 53.0),
        "cc": 0.01 * np.sin(2 * np.pi * xx / 41.0 - zz / 47.0),
        "sw": 0.05 * np.sin(2 * np.pi * xx / 33.0 + zz / 59.0),
    }
    m_test = {k: 0.7 * m0[k] + 0.3 * truth_pcs[k] + waves[k] for k in PCS_KEYS}
    objective_joint_nu = BandObjective(wave, obs, m_test, list(PCS_KEYS), D_original,
                                       cutoff, tikhonov_x=0.01, reg_scope="unified")
    y_joint_nu = objective_joint_nu.pack(m_test)
    loss_jn, g_y_jn, _ = objective_joint_nu.evaluate(y_joint_nu)
    g_sw_joint_nu = (g_y_jn[-size:] / objective_joint_nu.D_flat[-size:]).reshape(shape)
    objective_only_nu = BandObjective(wave, obs, m_test, ["sw"], D_original, cutoff,
                                      tikhonov_x=0.01, reg_scope="unified")
    y_only_nu = objective_only_nu.pack(m_test)
    loss_on, g_y_on, _ = objective_only_nu.evaluate(y_only_nu)
    g_sw_only_nu = (g_y_on / objective_only_nu.D_flat).reshape(shape)
    objective_old_nu = BandObjective(wave, obs, m_test, ["sw"], D_original, cutoff,
                                     tikhonov_x=0.01, reg_scope="active")
    y_old_nu = objective_old_nu.pack(m_test)
    loss_oldn, g_y_oldn, _ = objective_old_nu.evaluate(y_old_nu)
    g_sw_old_nu = (g_y_oldn / objective_old_nu.D_flat).reshape(shape)
    result["initial_sw_gradient_nonuniform_state"] = {
        "state": "0.7*M0 + 0.3*truth + lateral sinusoidal perturbation",
        "joint_loss": loss_jn, "only_sw_loss": loss_on,
        "only_sw_unified_vs_joint_max_abs_diff": float(np.max(np.abs(g_sw_only_nu - g_sw_joint_nu))),
        "only_sw_unified_vs_joint_rel_l2": rel(g_sw_only_nu, g_sw_joint_nu),
        "only_sw_old_active_reg_vs_joint_max_abs_diff": float(np.max(np.abs(g_sw_old_nu - g_sw_joint_nu))),
        "only_sw_old_active_reg_vs_joint_rel_l2": rel(g_sw_old_nu, g_sw_joint_nu),
        "grad_sw_norm_joint": float(np.linalg.norm(g_sw_joint_nu)),
        "grad_sw_norm_unified_only": float(np.linalg.norm(g_sw_only_nu)),
        "grad_sw_norm_old_only": float(np.linalg.norm(g_sw_old_nu)),
    }

    # --- directional derivative spot checks of transformed objective ---
    rng = np.random.default_rng(20261224)
    variants = ["original", "illum", "paramscale", "hessian"]
    hs = [3e-2, 1e-2, 3e-3, 1e-3, 3e-4]
    for variant in variants:
        D_map, pstats = prepare_band_preconditioner(variant, wave, m0, obs, cutoff, True)
        objective = BandObjective(wave, obs, m0, list(PCS_KEYS), D_map, cutoff,
                                  tikhonov_x=0.01, reg_scope="unified")
        y0 = objective.pack(m0)
        loss0, grad_y, detail = objective.evaluate(y0)
        grad_norm = float(np.linalg.norm(grad_y))
        rnd = rng.standard_normal(y0.shape)
        rnd /= np.linalg.norm(rnd)
        # Use a non-degenerate direction (mostly aligned with grad_y) so the
        # finite difference is well above float32 objective noise.
        v = 0.8 * (grad_y / grad_norm) + 0.2 * rnd
        v /= np.linalg.norm(v)
        gv = float(np.dot(grad_y, v))
        g_u = grad_y / objective.D_flat
        wrong_gv = float(np.dot(g_u, v))
        curve = []
        for h in hs:
            lp, _, _ = objective.evaluate(y0 + h * v, need_grad=False)
            lm, _, _ = objective.evaluate(y0 - h * v, need_grad=False)
            fd = (lp - lm) / (2.0 * h)
            abs_err = abs(fd - gv)
            rerr = abs_err / max(abs(fd), abs(gv), 1e-30)
            curve.append({"h": h, "fd": fd, "grad_dot": gv,
                          "rel_error": rerr, "abs_error": abs_err,
                          "sign_agree": bool(np.sign(fd) == np.sign(gv)),
                          "wrong_grad_dot": wrong_gv,
                          "wrong_rel_error": abs(fd - wrong_gv) / max(abs(fd), abs(wrong_gv), 1e-30)})
        best = min(curve, key=lambda r: r["rel_error"])
        stable = [r["h"] for r in curve if r["sign_agree"] and r["rel_error"] <= 0.05]
        result["directional_derivative"][variant] = {
            "loss0": loss0, "grad_norm_y": float(np.linalg.norm(grad_y)),
            "grad_norm_u": float(np.linalg.norm(g_u)),
            "best_h": best["h"], "best_fd": best["fd"], "best_grad_dot": gv,
            "best_rel_error": best["rel_error"], "best_sign_agree": best["sign_agree"],
            "best_wrong_rel_error": best["wrong_rel_error"],
            "stable_h_range": [min(stable), max(stable)] if stable else [],
            "curve": curve,
            "preconditioner_stats": pstats,
        }
        print(f"{variant:12s} best rel={best['rel_error']:.3e} @h={best['h']:g} "
              f"sign={best['sign_agree']} wrong_rel={best['wrong_rel_error']:.2e} "
              f"stable={result['directional_derivative'][variant]['stable_h_range']}",
              flush=True)

    result["directional_derivative_summary"] = {
        v: {k: result["directional_derivative"][v][k] for k in
            ("best_h", "best_fd", "best_grad_dot", "best_rel_error",
             "best_sign_agree", "best_wrong_rel_error", "stable_h_range")}
        for v in variants}
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
                   encoding="utf-8")
    print("Wrote", out, flush=True)


if __name__ == "__main__":
    main()
