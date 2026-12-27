#!/usr/bin/env python3
"""Round 9 P0-C curvature methods on the same spectral-weighted objective.

Compares from early/mid/late weighted d1 checkpoints:
  * L-BFGS-B (same objective)
  * bounded adaptive Levenberg-Marquardt (damped GN, actual/predicted ratio,
    rejected steps reuse cached Jacobian)
  * block Schur elimination with separate nuisance/target damping
  * truncated-SVD GN on column-scaled parameter directions
Also compares alternating phi/C vs Sw (2+2 steps x 5 cycles) and briefly
freezing phi/C to update Sw before joint refinement, starting from the
inverted background checkpoint itself.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import PCS_KEYS, PCS_LIMITS, save_arrays  # noqa: E402
from round5_common import build_wave  # noqa: E402
from round6_core import make_grid_from_token  # noqa: E402
from round7_common import (C_MAIN, get_observations7, save_csv, save_json,  # noqa: E402
                           truth_models)
from round9_core import (Round9Objective, build_gain, default_nfft, make_trace_mask,  # noqa: E402
                         solve_lbfgs_traj)
from round9_metrics import full_metrics, load_model_npz  # noqa: E402


def make_obj(grid, wave, obs, source, cutoff=10.0, variant="deconv",
             eps=0.01, floor=0.01, cap=100.0, fmin=2.0, fmax_extra=2.0,
             reg=0.01, nfft=None):
    nfft = default_nfft(obs.shape[0]) if nfft is None else int(nfft)
    gain, gm = build_gain(source, nfft, cutoff, variant, eps, floor, cap, fmin, fmax_extra)
    mask, _ = make_trace_mask(())
    obj = Round9Objective(grid, wave, obs, [cutoff], mask=mask, tikhonov_x=reg)
    obj.set_linear([cutoff], [1.0], [gain], [variant], [gm], nfft=nfft)
    return obj


def fd_jacobian_residual(obj, y, h=3e-4, r0=None):
    """Forward-difference Jacobian of full residual vector wrt transformed y."""
    y = np.asarray(y, dtype=np.float64)
    if r0 is None:
        r0 = obj.residual_total(y)
    npar = y.size
    m = r0.size
    J = np.empty((npar, m), dtype=np.float32)
    sides = []
    for p in range(npar):
        step = float(h)
        if y[p] + step > obj.grid.hi[p] + 1e-12:
            step = -float(h)
        yt = y.copy()
        yt[p] += step
        rj = obj.residual_total(yt)
        J[p] = ((rj - r0) / step).astype(np.float32)
        sides.append("forward" if step > 0 else "backward")
    return J, np.asarray(r0, dtype=np.float64), sides


def gram_grad_from_J(J, r, chunk=4096):
    npar = J.shape[0]
    H = np.zeros((npar, npar), dtype=np.float64)
    g = np.zeros(npar, dtype=np.float64)
    rr = float(np.dot(r, r))
    for i in range(0, J.shape[1], chunk):
        A = J[:, i:i + chunk].astype(np.float64)
        H += A @ A.T
        g += A @ r[i:i + chunk]
    return 0.5 * (H + H.T), g, 0.5 * rr


def apply_J_vec(J, v, chunk=4096):
    out = np.empty(J.shape[1], dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    for i in range(0, J.shape[1], chunk):
        A = J[:, i:i + chunk].astype(np.float64)
        out[i:i + chunk] = v @ A
    return out


def trust_box(grid, y, trust_fraction=0.2):
    """Physical-control trust box converted to transformed y units."""
    lo_d = np.zeros_like(y); hi_d = np.zeros_like(y)
    for i, k in enumerate(PCS_KEYS):
        lo_k, hi_k = PCS_LIMITS[i]
        span_c = float(hi_k - lo_k)
        sl = grid.offsets[k]
        scale = grid.d_flat[sl]
        max_dc = float(trust_fraction) * span_c
        lo_d[sl] = np.maximum(grid.lo[sl] - y[sl], -max_dc / scale)
        hi_d[sl] = np.minimum(grid.hi[sl] - y[sl], max_dc / scale)
    return lo_d, hi_d


def schur_delta(H, g, nuis, targ, lam_nuis, lam_targ):
    n = H.shape[0]
    Ann = H[np.ix_(nuis, nuis)] + lam_nuis * np.eye(len(nuis))
    Ant = H[np.ix_(nuis, targ)]
    Atn = H[np.ix_(targ, nuis)]
    Att = H[np.ix_(targ, targ)] + lam_targ * np.eye(len(targ))
    gn, gt = g[nuis], g[targ]
    # Solve using SVD/Cholesky without explicit inverse
    try:
        L = np.linalg.cholesky(Ann)
        # Ann^{-1} Ant and Ann^{-1} gn
        X = np.linalg.solve(L.T, np.linalg.solve(L, Ant))
        yv = np.linalg.solve(L.T, np.linalg.solve(L, gn))
    except np.linalg.LinAlgError:
        X = np.linalg.pinv(Ann) @ Ant
        yv = np.linalg.pinv(Ann) @ gn
    Schur = Att - Atn @ X
    rhs_t = -gt + Atn @ yv
    try:
        dt = np.linalg.solve(Schur, rhs_t)
    except np.linalg.LinAlgError:
        dt = np.linalg.pinv(Schur) @ rhs_t
    dn = -yv - X @ dt
    dx = np.zeros(n, dtype=np.float64)
    dx[nuis] = dn
    dx[targ] = dt
    # Relative residual of full system for audit
    full = H.copy()
    full[np.ix_(nuis, nuis)] += lam_nuis * np.eye(len(nuis))
    full[np.ix_(targ, targ)] += lam_targ * np.eye(len(targ))
    res = full @ dx + g
    return dx, float(np.linalg.norm(res) / max(np.linalg.norm(g), 1e-300))


def optimize_gn_variant(obj, y0, iterations, method="lm", h=3e-4,
                        trust_fraction=0.2, svd_threshold=1e-3,
                        damping0=1e-3, log_prefix=""):
    t0 = perf_counter()
    y = np.asarray(y0, dtype=np.float64).copy()
    grid = obj.grid
    nf0 = obj.nf
    r0 = obj.residual_total(y)
    J, r, sides = fd_jacobian_residual(obj, y, h, r0=r0)
    H, g, loss0 = gram_grad_from_J(J, r)
    peak = float(np.max(np.diag(H))) if H.size else 1.0
    damp = float(damping0) * max(peak, 1e-30)
    idx = {}
    off = 0
    for k in PCS_KEYS:
        n = grid.nz[k] * grid.nx[k]
        idx[k] = np.arange(off, off + n)
        off += n
    nuis = np.concatenate([idx["phi"], idx["cc"]]) if "phi" in idx else np.arange(0)
    targ = idx["sw"]
    history = []
    accepted = 0
    jac_evals = 1
    equivalence = None
    if method == "schur":
        # confirm same damping full vs Schur equivalence at initial point
        lam_same = damp
        full_mat = H + lam_same * np.eye(y.size)
        dx_full = -np.linalg.solve(full_mat, g)
        dx_sch, resid = schur_delta(H, g, nuis, targ, lam_same, lam_same)
        equivalence = {"lam_same": float(lam_same),
                       "relative_difference": float(np.linalg.norm(dx_sch - dx_full) /
                                                    max(np.linalg.norm(dx_full), 1e-300)),
                       "schur_system_relative_residual": float(resid)}
    while accepted < int(iterations):
        lo_d, hi_d = trust_box(grid, y, trust_fraction)
        accepted_step = False
        attempts = 0
        while attempts < 7:
            attempts += 1
            if method == "lm":
                mat = H + damp * np.eye(y.size)
                try:
                    dx = -np.linalg.solve(mat, g)
                except np.linalg.LinAlgError:
                    dx = -np.linalg.lstsq(mat, g, rcond=None)[0]
                lam_nuis = lam_targ = damp
            elif method == "schur":
                lam_nuis = damp * 10.0
                lam_targ = max(damp * 1e-2, 1e-12 * max(peak, 1e-30))
                dx, resid = schur_delta(H, g, nuis, targ, lam_nuis, lam_targ)
            elif method == "svd":
                ev, U = np.linalg.eigh(H)
                ev = np.clip(ev, 0.0, None)
                smax = np.sqrt(float(ev.max())) if ev.size else 0.0
                keep = (np.sqrt(ev) > float(svd_threshold) * smax) & (ev > 1e-300)
                dx = np.zeros_like(y)
                if np.any(keep):
                    Uk = U[:, keep]
                    dx = -(Uk @ ((Uk.T @ g) / ev[keep]))
                lam_nuis = lam_targ = float(svd_threshold) * max(peak, 1e-30)
            else:
                raise ValueError(method)
            dx = np.clip(dx, lo_d, hi_d)
            pred = -float(np.dot(g, dx)) - 0.5 * float(dx @ (H @ dx))
            y_trial = np.clip(y + dx, grid.lo, grid.hi)
            r_trial = obj.residual_total(y_trial)
            trial_loss = 0.5 * float(np.dot(r_trial, r_trial))
            actual = loss0 - trial_loss
            ratio = actual / pred if pred > 1e-30 else (-1.0 if actual <= 0 else 1e30)
            rec = {
                "accepted_iteration": accepted + 1, "attempt": attempts,
                "method": method, "damping": float(damp / max(peak, 1e-30)),
                "lam_nuis": float(lam_nuis), "lam_targ": float(lam_targ),
                "dx_norm_y": float(np.linalg.norm(dx)),
                "dx_norm_physical": float(np.linalg.norm(dx * grid.d_flat)),
                "predicted_decrease": float(pred), "actual_decrease": float(actual),
                "ratio_actual_over_predicted": float(ratio),
                "objective_before": float(loss0), "objective_trial": float(trial_loss),
                "reused_J": bool(attempts > 1),
                "forward": int(obj.nf - nf0),
            }
            if method == "svd":
                rec["svd_rank_retained"] = int(np.sum(keep))
                rec["svd_rank_total"] = int(ev.size)
                rec["svd_retained_energy_fraction_of_ev"] = float(ev[keep].sum() / max(ev.sum(), 1e-300))
                rec["svd_threshold_relative"] = float(svd_threshold)
            if np.isfinite(trial_loss) and actual > 0:
                y = y_trial
                r = r_trial
                loss0 = trial_loss
                accepted += 1
                accepted_step = True
                if method in ("lm", "schur"):
                    if ratio > 0.75:
                        damp = max(damp / 3.0, 1e-12 * max(peak, 1e-30))
                    elif ratio < 0.25:
                        damp = min(damp * 2.0, 1e10 * max(peak, 1e-30))
                history.append(rec)
                break
            else:
                history.append(rec)
                if method in ("lm", "schur"):
                    damp = min(damp * 4.0, 1e10 * max(peak, 1e-30))
        if not accepted_step or accepted >= int(iterations):
            break
        # new Jacobian at accepted point (r0 reused from trial)
        J, r, sides = fd_jacobian_residual(obj, y, h, r0=r)
        jac_evals += 1
        H, g, loss0 = gram_grad_from_J(J, r)
        peak = float(np.max(np.diag(H))) if H.size else 1.0
        print(f"{log_prefix} {method} accepted {accepted} loss={loss0:.6e} "
              f"fwd={obj.nf - nf0}", flush=True)
    model = grid.expand_dict(y)
    return model, y, {
        "method": method, "iterations_requested": int(iterations),
        "iterations_accepted": int(accepted), "jacobian_evaluations": int(jac_evals),
        "forward": int(obj.nf - nf0), "adjoint": 0,
        "fd_step": float(h), "trust_fraction": float(trust_fraction),
        "damping_initial_relative": float(damping0),
        "svd_threshold": float(svd_threshold) if method == "svd" else None,
        "schur_equivalence_same_damping": equivalence,
        "history": history, "objective_final": float(loss0),
        "seconds": float(perf_counter() - t0),
    }


def run_alternating(obj, y0, variant="alternate", log_prefix=""):
    """Alternating phi/C vs Sw or freeze-phi/C-then-joint sequence."""
    t0 = perf_counter(); nf0, na0 = obj.nf, obj.na
    y = np.asarray(y0, dtype=np.float64).copy()
    stages = []
    if variant == "alternate":
        seq = []
        for cyc in range(5):
            seq.append(("phi_cc", 2))
            seq.append(("sw", 2))
    elif variant == "freeze_phicc_sw2_joint5":
        seq = [("sw", 2), ("all", 5)]
    else:
        raise ValueError(variant)
    for si, (active, nit) in enumerate(seq, 1):
        f0 = float(obj.value(y))
        nfb, nab = obj.nf, obj.na
        y, h = solve_lbfgs_traj(obj, y, nit, active_keys=active, log=False)
        stages.append({
            "stage": si, "active": active, "iterations_requested": int(nit),
            "iterations_nit": h["nit"], "objective_initial": f0,
            "objective_final": h["objective_final"],
            "forward": int(obj.nf - nfb), "adjoint": int(obj.na - nab),
            "seconds": h["seconds"],
        })
        print(f"{log_prefix} {variant} stage {si} active={active} "
              f"J={h['objective_final']:.6e} nit={h['nit']}", flush=True)
    model = obj.grid.expand_dict(y)
    return model, y, {"variant": variant, "stages": stages,
                      "forward": int(obj.nf - nf0), "adjoint": int(obj.na - na0),
                      "seconds": float(perf_counter() - t0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="0:1")
    ap.add_argument("--iterations", type=int, default=4)
    ap.add_argument("--fd-step", type=float, default=3e-4)
    ap.add_argument("--svd-threshold", type=float, default=1e-3)
    ap.add_argument("--states", default=(
        "early=runs/round9/d1_traj/stage_01/iter_020_model.npz,"
        "mid=runs/round9/d1_traj/stage_01/iter_060_model.npz,"
        "late=runs/round9/d1_traj/stage_01/iter_100_model.npz"))
    ap.add_argument("--methods", default="lbfgs,lm,schur,svd")
    ap.add_argument("--alternate", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs/round7/cache")
    args = ap.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    states = []
    for tok in args.states.split(","):
        if tok.strip():
            lab, path = tok.strip().split("=", 1)
            states.append((lab, Path(path)))
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    truth, _, m0 = truth_models()
    wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
        build_wave(args.device, fdom=30.0, duration=0.8)
    source.Ricker(30.0)
    obs, obs_meta = get_observations7(wave, source, truth, 30.0, 0.8, C_MAIN,
                                      args.cache_dir, verify=False)
    grid = make_grid_from_token("1x10", "linear", 0.1, 1.0)
    summary = {"methods": methods, "iterations": args.iterations, "states": {}}
    rows = []
    for slab, spath in states:
        model0 = load_model_npz(spath)
        y0 = grid.project(model0)
        m0met = full_metrics(model0, truth)["summary"]
        print(f"curvature state {slab}: init J="
              f"{float(make_obj(grid, wave, obs, source).value(y0)):.6e}", flush=True)
        summary["states"][slab] = {"checkpoint": str(spath),
                                   "initial_metrics": m0met, "runs": {}}
        state_out = out / slab; state_out.mkdir(parents=True, exist_ok=True)
        for method in methods:
            obj = make_obj(grid, wave, obs, source)
            ts = perf_counter()
            if method == "lbfgs":
                y, h = solve_lbfgs_traj(obj, y0, args.iterations, log=False)
                model = grid.expand_dict(y)
                met = full_metrics(model, truth)["summary"]
                res = {
                    "method": "lbfgs", "iterations_nit": h["nit"],
                    "objective_initial": h["objective_initial"],
                    "objective_final": h["objective_final"],
                    "forward": h["forward"], "adjoint": h["adjoint"],
                    "seconds": h["seconds"],
                }
            else:
                model, y, res = optimize_gn_variant(
                    obj, y0, args.iterations, method=method, h=args.fd_step,
                    svd_threshold=args.svd_threshold,
                    log_prefix=f"{slab}/{method}")
                met = full_metrics(model, truth)["summary"]
                res["seconds"] = float(perf_counter() - ts)
            save_arrays(state_out / f"{method}_model.npz",
                        **{f"bl_{k}": model[k] for k in PCS_KEYS})
            res["metrics_r9"] = met
            summary["states"][slab]["runs"][method] = res
            rows.append({
                "state": slab, "method": method,
                "iterations_accepted": res.get("iterations_accepted", res.get("iterations_nit")),
                "jacobian_evaluations": res.get("jacobian_evaluations"),
                "forward": res["forward"], "adjoint": res.get("adjoint", 0),
                "seconds": res["seconds"],
                "objective_final": res["objective_final"],
                "sw_middle_mean": met["sw_middle_mean"],
                "sw_deep_mean": met["sw_deep_mean"],
                "sw_contrast_recovery": met["sw_signed_contrast_recovery"],
                "sw_nrmse_global": met["sw_nrmse_global"],
                "sw_rmse_global": met["sw_rmse_global"],
                "mean_six_nrmse_global": met["mean_six_nrmse_global"],
                "cc_nrmse_global": met["cc_nrmse_global"],
                "phi_nrmse_global": met["phi_nrmse_global"],
            })
            print(f"{slab} {method}: sw_mid={met['sw_middle_mean']:.4f} "
                  f"sw_deep={met['sw_deep_mean']:.4f} contrast={met['sw_signed_contrast_recovery']:.3f} "
                  f"sw_nrmse={met['sw_nrmse_global']:.4f} "
                  f"fwd={res['forward']} adj={res.get('adjoint',0)} "
                  f"sec={res['seconds']:.1f}", flush=True)
            save_json(out / "curvature_summary.json", summary)
    if args.alternate:
        for slab, spath in states:
            model0 = load_model_npz(spath); y0 = grid.project(model0)
            for variant in ("alternate", "freeze_phicc_sw2_joint5"):
                obj = make_obj(grid, wave, obs, source)
                model, y, res = run_alternating(obj, y0, variant=variant,
                                                log_prefix=slab)
                met = full_metrics(model, truth)["summary"]
                res["metrics_r9"] = met
                key = f"{slab}/{variant}"
                summary["states"][slab].setdefault("sequence_runs", {})[variant] = res
                save_arrays(out / slab / f"{variant}_model.npz",
                            **{f"bl_{k}": model[k] for k in PCS_KEYS})
                rows.append({
                    "state": slab, "method": variant,
                    "iterations_accepted": sum(s["iterations_nit"] for s in res["stages"]),
                    "jacobian_evaluations": None,
                    "forward": res["forward"], "adjoint": res["adjoint"],
                    "seconds": res["seconds"],
                    "objective_final": res["stages"][-1]["objective_final"],
                    "sw_middle_mean": met["sw_middle_mean"],
                    "sw_deep_mean": met["sw_deep_mean"],
                    "sw_contrast_recovery": met["sw_signed_contrast_recovery"],
                    "sw_nrmse_global": met["sw_nrmse_global"],
                    "sw_rmse_global": met["sw_rmse_global"],
                    "mean_six_nrmse_global": met["mean_six_nrmse_global"],
                    "cc_nrmse_global": met["cc_nrmse_global"],
                    "phi_nrmse_global": met["phi_nrmse_global"],
                })
                print(f"{slab} {variant}: sw_mid={met['sw_middle_mean']:.4f} "
                      f"sw_deep={met['sw_deep_mean']:.4f} contrast={met['sw_signed_contrast_recovery']:.3f} "
                      f"sw_nrmse={met['sw_nrmse_global']:.4f}", flush=True)
                save_json(out / "curvature_summary.json", summary)
    save_csv(out / "curvature_summary.csv", rows)
    save_json(out / "curvature_summary.json", summary)
    print("curvature done", flush=True)


if __name__ == "__main__":
    main()
