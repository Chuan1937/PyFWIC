#!/usr/bin/env python3
"""Round 6 independent methods on the reduced PCS grid (30 Hz priority).

Implements prioritized methods 1, 2, 9, 17, 23, 27 and several lightweight
diagnostics.  Every run starts from uniform M0 and unknown layer boundaries
unless explicitly labelled a known-interface diagnostic.  Truth is used only
to synthesize observations and for post-hoc metrics.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import lsq_linear, minimize

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import (DV_KEYS, PCS_KEYS, PCS_LIMITS, PCS_SCALE, layered_models,  # noqa: E402
                  pcs_to_dv, save_arrays)
from invert import Lowpass, pressure  # noqa: E402
from round4_common import unified_objective_value  # noqa: E402
from round5_common import build_wave, get_observations  # noqa: E402
from round6_core import (AdditiveGrid6, DEPTH_SLICE, Grid6, HuberOperator,  # noqa: E402
                         Objective6, QuadraticOperator, SpectralWhiteningOperator,
                         block_edges_matrix, bounds_stats, basis_matrix, center_profile,
                         check_directional, cosine_modes, file_sha, filtered_energy,
                         first_break_times, group_normalized_weights, init_run,
                         jacobian_fd, late_time_weights, load_model_checkpoint,
                         make_grid_from_token, model_metrics, receiver_groups,
                         rms, save_csv, schur_solve_equivalence, solve_active_lbfgs,
                         solve_gn_generic, solve_lbfgs, time_window_weights,
                         trace_group_ids, trace_shot_ids, training_mask_traces,
                         trust_vector, write_figures_paper, write_final, save_json)


def parse_float_list(text):
    return [float(x) for x in str(text).split(",") if x.strip() != ""]


def build_context(args, extra_config=None, out=None):
    out = Path(out if out is not None else args.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output directory must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    wave, pcs, elastic, uniform_pcs, parameters, sources, receivers, nr_surface, nr_well, source = \
        build_wave(args.device, fdom=args.fdom, duration=args.duration)
    truth_pcs = {k: np.asarray(pcs[0][k], dtype=np.float64) for k in PCS_KEYS}
    start_pcs = {k: np.asarray(uniform_pcs[k], dtype=np.float64) for k in PCS_KEYS}
    source.Ricker(float(args.fdom))
    obs, obs_meta = get_observations(wave, source, truth_pcs, float(args.fdom),
                                     float(args.duration), cache_dir, args.device,
                                     verify=True)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config["method"] = getattr(args, "method", None)
    config.update(extra_config or {})
    init_run(out, config, Path(__file__), wave, source, truth_pcs, start_pcs, args.device,
             known_interfaces=False)
    return {"out": out, "wave": wave, "pcs": pcs, "elastic": elastic,
            "uniform_pcs": uniform_pcs, "parameters": parameters,
            "sources": sources, "receivers": receivers, "nr_surface": nr_surface,
            "nr_well": nr_well, "source": source, "truth": truth_pcs,
            "start": start_pcs, "obs": obs, "obs_meta": obs_meta}


def receiver_geometry_audit(receivers):
    rec = np.asarray(receivers, dtype=np.float64)
    groups = receiver_groups(rec.shape[0])
    rows = []
    for g, name in enumerate(("left_well", "surface", "right_well")):
        sel = groups == g
        rows.append({"group": name, "indices": [int(np.where(sel)[0][0]),
                                                int(np.where(sel)[0][-1])],
                     "count": int(sel.sum()),
                     "x_min": float(rec[sel, 0].min()), "x_max": float(rec[sel, 0].max()),
                     "z_min": float(rec[sel, 1].min()), "z_max": float(rec[sel, 1].max())})
    ok = (rows[0]["x_min"] == rows[0]["x_max"] == 40.0 and rows[0]["count"] == 96 and
          rows[2]["x_min"] == rows[2]["x_max"] == 960.0 and rows[2]["count"] == 96 and
          rows[1]["z_min"] == rows[1]["z_max"] == 20.0 and rows[1]["count"] == 96)
    return {"groups": rows, "verified": bool(ok)}


def standard_operator(wave, obs, cutoff, mask=None, trace_weights=None):
    if trace_weights is None:
        if mask is None:
            mask = np.ones(obs.shape[1])
        E = filtered_energy(obs, cutoff, mask)
        floor = 1e-12 * max(filtered_energy(obs, cutoff), 1e-30)
        w = np.asarray(mask, dtype=np.float64) / max(E, floor)
    else:
        w = np.asarray(trace_weights, dtype=np.float64)
    return QuadraticOperator(wave, obs, cutoff, trace_weights=w)


def common_eval(wave, source, truth, start, model, obs, cutoff, args, run_meta):
    """Own/raw and unified objective references (same observations)."""
    op = standard_operator(wave, obs, cutoff)
    obj = Objective6(None, wave, obs, cutoff, op, tikhonov_x=args.tikhonov_x)
    # evaluate standard unified objective directly
    u0, d0, p0 = unified_objective_value(wave, obs, start, cutoff,
                                          tikhonov_x=args.tikhonov_x)
    uf, df, pf = unified_objective_value(wave, obs, model, cutoff,
                                          tikhonov_x=args.tikhonov_x)
    return {"cutoff_Hz": float(cutoff), "unified_start": float(u0),
            "unified_final": float(uf), "data_start": float(d0), "data_final": float(df),
            "penalty_start": float(p0), "penalty_final": float(pf)}


def finish(ctx, model, extra=None, stage_rows=None, plot=False, args=None):
    out = ctx["out"]
    truth = ctx["truth"]
    dv_model = pcs_to_dv(model)
    dv_truth = pcs_to_dv(truth)
    metrics = model_metrics(model, truth, dv_model)
    summary_extra = {
        "metrics": metrics, "bounds": bounds_stats(model),
        "center_column": 50, "truth_used_for": "observations_and_posthoc_metrics_only",
        "elapsed_s": ctx.get("elapsed_s"),
    }
    summary_extra.update(extra or {})
    write_final(out, model, extra_summary=summary_extra, stage_rows=stage_rows)
    save_csv(out / "center_profile.csv", center_profile(model, truth))
    save_csv(out / "metrics.csv", [
        {"param": k, **{kk: vv for kk, vv in metrics[k].items() if kk != "layers"},
         **{f"layer_{ln}_{lk}": lv for ln, ld in metrics[k]["layers"].items()
            for lk, lv in ld.items()}}
        for k in metrics if "layers" in metrics[k]])
    if plot:
        audit = write_figures_paper(out, model, truth, ctx["start"])
        save_json(out / "figures" / "panel_audit.json", audit)
    return metrics


# ---------------------------------------------------------------------------
# Method 1: Jacobian singular spectrum and sensitivity diagnostics
# ---------------------------------------------------------------------------

def _block_indices(grid):
    return {k: np.arange(grid.size)[grid.offsets[k]] for k in PCS_KEYS}


def _subspace_angles(A, B):
    """Principal angles (deg) between row spaces of A and B."""
    if A.size == 0 or B.size == 0:
        return None
    Haa = A @ A.T
    Hbb = B @ B.T
    Hab = A @ B.T
    ea, Va = np.linalg.eigh(Haa)
    eb, Vb = np.linalg.eigh(Hbb)
    ca = max(float(ea.max()), 1e-300)
    cb = max(float(eb.max()), 1e-300)
    ka = ea > 1e-12 * ca
    kb = eb > 1e-12 * cb
    Wa = Va[:, ka] / np.sqrt(ea[ka])[None, :]
    Wb = Vb[:, kb] / np.sqrt(eb[kb])[None, :]
    M = Wa.T @ Hab @ Wb
    cosines = np.clip(np.linalg.svd(M, compute_uv=False), 0.0, 1.0)
    angles = np.degrees(np.arccos(cosines))
    return {"principal_angles_deg": [float(x) for x in angles],
            "max_deg": float(angles.max()), "min_deg": float(angles.min()),
            "median_deg": float(np.median(angles))}


def _column_angles(A, B):
    if A.size == 0 or B.size == 0:
        return None
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-300)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-300)
    cs = np.abs(An @ Bn.T)
    return {"max_abs_cos": float(cs.max()), "mean_abs_cos": float(cs.mean()),
            "min_angle_deg": float(np.degrees(np.arccos(min(1.0, cs.max())))),
            "median_angle_deg": float(np.degrees(np.arccos(min(1.0, float(np.median(cs))))))}


def jacobian_diagnostics(J, grid):
    idx = _block_indices(grid)
    norms = np.linalg.norm(J, axis=1)
    Jn = J / np.maximum(norms, 1e-300)[:, None]
    out = {}
    for scale_name, M in (("physical", J), ("column_normalized", Jn)):
        H = M @ M.T
        ev = np.linalg.eigvalsh(H)[::-1]
        ev = np.clip(ev, 0.0, None)
        sv = np.sqrt(ev)
        smax = float(sv[0]) if sv.size else 0.0
        info = {
            "singular_values": [float(x) for x in sv],
            "condition_number": (float(sv[0] / sv[-1]) if sv.size and sv[-1] > 1e-30 else None),
            "condition_number_threshold_1e-12": (
                float(sv[0] / max(float(sv[sv > max(smax * 1e-12, 1e-30)].min())
                                  if np.any(sv > max(smax * 1e-12, 1e-30)) else 1e-30, 1e-30))),
            "effective_rank": {str(t): int(np.sum(sv > t * smax)) for t in (1e-1, 1e-2, 1e-3, 1e-4)},
            "column_norm_stats": {
                k: {"min": float(norms[idx[k]].min()), "median": float(np.median(norms[idx[k]])),
                    "max": float(norms[idx[k]].max())} for k in PCS_KEYS},
        }
        for a, b in (("phi", "cc"), ("phi", "sw"), ("cc", "sw")):
            A, B = M[idx[a]], M[idx[b]]
            info[f"angles_{a}_{b}"] = {"column": _column_angles(A, B),
                                       "subspace": _subspace_angles(A, B)}
        out[scale_name] = info

    # Sw sensitivity residual after projecting out phi and cc span.
    for scale_name, M in (("physical", J), ("column_normalized", Jn)):
        F = np.vstack([M[idx["phi"]], M[idx["cc"]]])
        S = M[idx["sw"]]
        coef = S @ F.T @ np.linalg.pinv(F @ F.T)
        proj = coef @ F
        resid = S - proj
        frac = float(np.sum(resid * resid) / max(np.sum(S * S), 1e-300))
        out[scale_name]["sw_residual_after_phi_cc_projection_fraction"] = frac
    return out


def gn_step_from_J(obj, y, J, r, h, trust_fraction=0.2, damp_list=(1e-7, 1e-5, 1e-3, .1, 10.0)):
    grid = obj.grid
    H = J @ J.T
    g = J @ r
    peak = float(np.max(np.diag(H)))
    if not np.isfinite(peak) or peak <= 0:
        raise FloatingPointError("invalid GN Jacobian")
    L = np.linalg.cholesky(H + 1e-11 * peak * np.eye(y.size))
    scales = trust_vector(grid, y)
    lo = np.maximum((grid.lo - y) * grid.d_flat, -trust_fraction * scales)
    hi = np.minimum((grid.hi - y) * grid.d_flat, trust_fraction * scales)
    cur = obj.value(y)
    rhs = np.r_[-np.linalg.solve(L, g), np.zeros_like(y)]
    for damp in damp_list:
        mat = np.vstack((L.T, np.diag(np.sqrt(damp * peak) / scales)))
        res = lsq_linear(mat, rhs, bounds=(lo, hi), method="bvls")
        if not res.success:
            continue
        trial = np.clip(y + res.x / grid.d_flat, grid.lo, grid.hi)
        try:
            val = obj.value(trial)
        except FloatingPointError:
            continue
        if val < cur:
            return trial, True, {"damping": damp, "objective_before": cur,
                                 "objective_after": float(val),
                                 "step_l2": float(np.linalg.norm(res.x))}
    return y, False, {"damping": None, "objective_before": cur, "objective_after": cur}


def method_m01(args, ctx):
    grid = make_grid_from_token(args.grid, args.basis, args.xi, args.beta)
    obs = ctx["obs"]
    op = standard_operator(ctx["wave"], obs, args.cutoff)
    obj = Objective6(grid, ctx["wave"], obs, args.cutoff, op, tikhonov_x=args.tikhonov_x)
    y = grid.project(ctx["start"])
    states = []
    for state in range(3):
        t0 = perf_counter()
        J, r = jacobian_fd(obj, y, args.fd_step)
        diag = jacobian_diagnostics(J, grid)
        m = grid.expand_dict(y)
        if state < 2:
            y_new, accepted, info = gn_step_from_J(obj, y, J, r, args.fd_step)
        else:
            y_new, accepted, info = y, False, {}
        states.append({
            "state": state, "label": "M0" if state == 0 else f"after_update_{state}",
            "objective": float(obj.value(y)),
            "forward": obj.nf, "adjoint": obj.na,
            "update_accepted": bool(accepted), "update_info": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                                               for k, v in info.items()},
            "metrics": model_metrics(m, ctx["truth"]),
            "jacobian": diag,
            "seconds": float(perf_counter() - t0),
        })
        save_arrays(ctx["out"] / f"jacobian_state_{state}.npz", y=y,
                    r_norm=np.array(float(np.linalg.norm(r))))
        save_json(ctx["out"] / f"diag_state_{state}.json", states[-1])
        print(f"m01 state={state} obj={states[-1]['objective']:.6e} "
              f"accepted={accepted} seconds={states[-1]['seconds']:.1f}", flush=True)
        if state < 2:
            y = y_new
    model = grid.expand_dict(y)
    save_json(ctx["out"] / "method_diagnostics.json",
              {"method": "m01_jacobian_diagnostics", "grid": args.grid,
               "fdom_Hz": args.fdom, "cutoff_Hz": args.cutoff, "states": states})
    extra = {"method": "m01_jacobian_diagnostics", "states": [
        {"state": s["state"], "label": s["label"], "objective": s["objective"],
         "accepted": s["update_accepted"]} for s in states]}
    finish(ctx, model, extra=extra, plot=args.plot, args=args)
    print(json.dumps({"method": "m01", "done": True, "out": str(ctx["out"])}), flush=True)


# ---------------------------------------------------------------------------
# Method 2: Schur-complement block elimination
# ---------------------------------------------------------------------------

def method_m02(args, ctx):
    grid = make_grid_from_token(args.grid, args.basis, args.xi, args.beta)
    obs = ctx["obs"]
    op = standard_operator(ctx["wave"], obs, args.cutoff)
    obj = Objective6(grid, ctx["wave"], obs, args.cutoff, op, tikhonov_x=args.tikhonov_x)
    y0 = grid.project(ctx["start"])
    idx = _block_indices(grid)
    nuis = np.concatenate([idx["phi"], idx["cc"]])
    targ = idx["sw"]
    t0 = perf_counter()
    J0, r0 = jacobian_fd(obj, y0, args.fd_step)
    H0, g0 = J0 @ J0.T, J0 @ r0
    peak0 = float(np.max(np.diag(H0)))
    equiv = schur_solve_equivalence(H0, g0, nuis, targ, lam=args.eq_lam * peak0)
    try:
        eq_small = schur_solve_equivalence(H0 * 1.0, g0, nuis, targ, lam=0.0)
    except Exception as exc:
        eq_small = {"error": str(exc)}
    print(f"m02 equivalence relative={equiv['relative_difference']:.3e}", flush=True)
    save_json(ctx["out"] / "schur_equivalence.json", {
        "lambda_relative_to_peak": float(args.eq_lam),
        "equals_damped_normal_equations": equiv,
        "unregularized": eq_small,
        "passed": bool(equiv["relative_difference"] < 1e-8),
    })
    if args.mode == "equivalence":
        y = y0
        hist = []
    else:
        block = {"nuisance": nuis, "target": targ, "lam_nuis": args.lam_nuis,
                 "lam_targ": args.lam_targ}
        y, nit, hist, _ = solve_gn_generic(
            obj, y0, args.iterations, h=args.fd_step,
            trust_fraction=args.trust_fraction, block_schur=block)
        print(f"m02 schur nit={nit} hist={len(hist)}", flush=True)
    model = grid.expand_dict(y)
    # update decomposition in physical PCS controls
    c0 = grid.control_model(y0)
    cf = grid.control_model(y)
    upd = {}
    for k in PCS_KEYS:
        upd[k] = float(np.linalg.norm(cf[k] - c0[k]))
    # quantify crosstalk: Sw change vs nuisance change and layer metrics
    _, r_end = jacobian_fd(obj, y, args.fd_step)
    metrics = model_metrics(model, ctx["truth"])
    save_json(ctx["out"] / "schur_summary.json", {
        "method": "m02_schur_block_elimination", "grid": args.grid,
        "fdom_Hz": args.fdom, "cutoff_Hz": args.cutoff,
        "iterations": int(args.iterations), "fd_step": float(args.fd_step),
        "trust_fraction": float(args.trust_fraction),
        "lam_nuis_relative_peak": float(args.lam_nuis),
        "lam_targ_relative_peak": float(args.lam_targ),
        "equivalence": equiv, "history": hist,
        "forward": obj.nf, "adjoint": obj.na,
        "update_l2_by_param": upd,
        "nuisance_update_l2": float(np.linalg.norm(np.r_[cf["phi"] - c0["phi"], cf["cc"] - c0["cc"]])),
        "sw_update_l2": float(np.linalg.norm(cf["sw"] - c0["sw"])),
        "metrics": metrics,
        "elapsed_s": float(perf_counter() - t0),
    })
    save_csv(ctx["out"] / "schur_history.csv", hist)
    extra = {"method": "m02_schur_block_elimination", "equivalence_relative": equiv["relative_difference"],
             "sw_update_l2": upd["sw"], "nuisance_update_l2": upd["phi"] + upd["cc"]}
    finish(ctx, model, extra=extra, plot=args.plot, args=args)
    print(json.dumps({"method": "m02", "done": True, "out": str(ctx["out"])}), flush=True)


# ---------------------------------------------------------------------------
# Method 9: receiver-group energy normalization and gradient angles
# ---------------------------------------------------------------------------

def _gradient_for_weights(ctx, grid, weights, cutoff):
    op = QuadraticOperator(ctx["wave"], ctx["obs"], cutoff, trace_weights=weights)
    obj = Objective6(grid, ctx["wave"], ctx["obs"], cutoff, op, tikhonov_x=ctx["args"].tikhonov_x)
    y = grid.project(ctx["start"])
    loss, g, _ = obj.fg(y)
    return loss, g, obj


def method_m09(args, ctx):
    ctx["args"] = args
    grid = make_grid_from_token(args.grid, args.basis, args.xi, args.beta)
    obs = ctx["obs"]
    ntr = obs.shape[1]
    groups = trace_group_ids(288, 7)[:ntr]
    shots, train_mask = training_mask_traces(ns=7, nr=288)
    geom = receiver_geometry_audit(ctx["receivers"])
    save_json(ctx["out"] / "receiver_geometry_audit.json", geom)
    if not geom["verified"]:
        raise RuntimeError("receiver group coordinates/index layout mismatch")
    # group energy weights at this cutoff; all fixed from observations
    w_raw, info_raw = group_normalized_weights(obs, args.cutoff, groups, mask=train_mask,
                                                mode="raw")
    w_eq, info_eq = group_normalized_weights(obs, args.cutoff, groups, mask=train_mask,
                                              mode="equal3", floor_ratio=args.floor_ratio)
    w_dual, info_dual = group_normalized_weights(obs, args.cutoff, groups, mask=train_mask,
                                                  mode="dualwell", floor_ratio=args.floor_ratio)
    # gradient angles at M0 for each individual receiver group
    y0 = grid.project(ctx["start"])
    grads = {}
    losses = {}
    for g, name in enumerate(("left_well", "surface", "right_well")):
        w = np.zeros(ntr)
        sel = groups == g
        Eg = float(np.sum(np.abs(Lowpass(obs.shape[0], args.cutoff).apply(obs)[:, sel]) ** 2))
        w[sel] = 1.0 / max(Eg, 1e-30)
        loss, grad, _ = _gradient_for_weights(ctx, grid, w, args.cutoff)
        grads[name] = grad
        losses[name] = float(loss)
    loss_raw0, grad_raw, _ = _gradient_for_weights(ctx, grid, w_raw, args.cutoff)
    loss_eq0, grad_eq, _ = _gradient_for_weights(ctx, grid, w_eq, args.cutoff)
    loss_dual0, grad_dual, _ = _gradient_for_weights(ctx, grid, w_dual, args.cutoff)
    grads["raw_all"] = grad_raw
    grads["equal3"] = grad_eq
    grads["dualwell"] = grad_dual
    losses.update({"raw_all": loss_raw0, "equal3": loss_eq0, "dualwell": loss_dual0})
    names = list(grads)
    angle_rows = []
    for i, a in enumerate(names):
        for b in names[i:]:
            ga, gb = grads[a], grads[b]
            na, nb = np.linalg.norm(ga), np.linalg.norm(gb)
            cos = float(ga @ gb / max(na * nb, 1e-300))
            angle_rows.append({"a": a, "b": b, "cos": cos,
                               "angle_deg": float(np.degrees(np.arccos(np.clip(cos, -1, 1)))),
                               "grad_norm_a": float(na), "grad_norm_b": float(nb)})
    angles = {"loss_at_M0": losses, "pairs": angle_rows,
              "weights": {"raw": info_raw, "equal3": info_eq, "dualwell": info_dual}}
    save_json(ctx["out"] / "gradient_angles.json", angles)

    def run_with_operator(op, y_init, iters, tag, hist_out):
        obj = Objective6(grid, ctx["wave"], obs, args.cutoff, op, tikhonov_x=args.tikhonov_x)
        t0 = perf_counter()
        y, nit, msg, hist = solve_lbfgs(obj, y_init, iters)
        hist_out.append({"stage": tag, "iterations": nit, "message": msg,
                         "forward": obj.nf, "adjoint": obj.na,
                         "seconds": float(perf_counter() - t0), "history": hist})
        return y

    stages = []
    if args.variant == "raw":
        y = run_with_operator(QuadraticOperator(ctx["wave"], obs, args.cutoff,
                                                trace_weights=w_raw), y0, args.iterations,
                              "raw_all", stages)
    elif args.variant == "equal3":
        y = run_with_operator(QuadraticOperator(ctx["wave"], obs, args.cutoff,
                                                trace_weights=w_eq), y0, args.iterations,
                              "equal3", stages)
    elif args.variant == "dualwell_then_raw":
        n1 = max(1, args.iterations // 2)
        n2 = max(0, args.iterations - n1)
        y = run_with_operator(QuadraticOperator(ctx["wave"], obs, args.cutoff,
                                                trace_weights=w_dual), y0, n1,
                              "dualwell", stages)
        if n2:
            y = run_with_operator(QuadraticOperator(ctx["wave"], obs, args.cutoff,
                                                    trace_weights=w_raw), y, n2,
                                  "raw_all_after_dualwell", stages)
    elif args.variant == "dualwell":
        y = run_with_operator(QuadraticOperator(ctx["wave"], obs, args.cutoff,
                                                trace_weights=w_dual), y0, args.iterations,
                              "dualwell", stages)
    else:
        raise ValueError(args.variant)
    model = grid.expand_dict(y)
    # common raw unweighted objective evaluation (same observations)
    op_common = standard_operator(ctx["wave"], obs, args.cutoff)
    obj_common = Objective6(grid, ctx["wave"], obs, args.cutoff, op_common,
                            tikhonov_x=args.tikhonov_x)
    common_loss = float(obj_common.value(y))
    # group loss values at final model
    final_groups = {}
    pred = obj_common.predict(y)
    for w_name, w in (("raw", w_raw), ("equal3", w_eq), ("dualwell", w_dual)):
        opw = QuadraticOperator(ctx["wave"], obs, args.cutoff, trace_weights=w)
        lw, _ = opw.loss_grad(pred)
        final_groups[w_name] = float(lw)
    save_json(ctx["out"] / "m09_summary.json", {
        "method": "m09_receiver_group_normalization", "variant": args.variant,
        "grid": args.grid, "fdom_Hz": args.fdom, "cutoff_Hz": args.cutoff,
        "iterations": int(args.iterations), "floor_ratio": float(args.floor_ratio),
        "geometry_verified": geom["verified"], "gradient_angles": angles,
        "stages": stages, "common_raw_objective": common_loss,
        "final_weighted_objectives": final_groups,
        "metrics": model_metrics(model, ctx["truth"]),
        "weights": {"raw": info_raw, "equal3": info_eq, "dualwell": info_dual},
    })
    extra = {"method": "m09_receiver_group_normalization", "variant": args.variant,
             "common_raw_objective": common_loss,
             "weighted_objective_final": final_groups.get(args.variant, final_groups["raw"])}
    finish(ctx, model, extra=extra, plot=args.plot, args=args)
    print(json.dumps({"method": "m09", "done": True, "variant": args.variant,
                      "out": str(ctx["out"])}), flush=True)


# ---------------------------------------------------------------------------
# Method 17: adaptive depth blocking (no truth)
# ---------------------------------------------------------------------------

def _full_profile_gradient(ctx, model, cutoff, grid_params):
    """Physical data gradient wrt depth for the 1-D profile (unknown interfaces)."""
    full = make_grid_from_token("1x100", "block", grid_params["xi"], grid_params["beta"])
    op = standard_operator(ctx["wave"], ctx["obs"], cutoff)
    obj = Objective6(full, ctx["wave"], ctx["obs"], cutoff, op, tikhonov_x=0.0)
    y = full.project(model)
    loss, g, _ = obj.fg(y)
    grad = {}
    for k in PCS_KEYS:
        d = full.d_flat[full.offsets[k]]
        grad[k] = (g[full.offsets[k]] / d).reshape(full.nz[k], full.nx[k])[:, 0]
    return grad, float(loss)


def _projected_trial_decrease(ctx, model, cutoff, grid, grad_profile,
                              grid_params):
    """One bounded projected-gradient trial step; return data decrease."""
    op = standard_operator(ctx["wave"], ctx["obs"], cutoff)
    obj = Objective6(grid, ctx["wave"], ctx["obs"], cutoff, op, tikhonov_x=0.01)
    y = grid.project(model)
    base = float(obj.value(y))
    step_c = {}
    max_step = 0.0
    for i, k in enumerate(PCS_KEYS):
        gk = grid.Z[k].T @ grad_profile[k]
        # gradient wrt physical control c; scale to y variable
        step_c[k] = -gk / np.maximum(grid.scale[k][:, 0], 1e-30)
        max_step = max(max_step, float(np.max(np.abs(step_c[k]))))
    if max_step <= 0 or not np.isfinite(max_step):
        return 0.0, base, base
    step = {k: step_c[k] * (0.004 / max_step) for k in step_c}
    ystep = np.concatenate([step[k] for k in PCS_KEYS])
    eta = 1.0
    for _ in range(8):
        trial = np.clip(y + eta * ystep, grid.lo, grid.hi)
        try:
            val = float(obj.value(trial))
        except FloatingPointError:
            eta *= 0.5
            continue
        if val < base:
            return float(base - val), base, val
        eta *= 0.5
    return 0.0, base, base


def _adaptive_split(ctx, model, edges, target_blocks, cutoff, args, log_rows):
    """Split blocks sequentially using full-grid gradient variation and
    bounded trial-step data decrease.  Only gradient/model/observations used."""
    params = {"xi": args.xi, "beta": args.beta}
    edges = list(edges)
    while len(edges) - 1 < target_blocks:
        grad, _ = _full_profile_gradient(ctx, model, cutoff, params)
        min_cells = int(args.min_cells)
        blocks = []
        while True:
            blocks = []
            for bi in range(len(edges) - 1):
                a, b = edges[bi], edges[bi + 1]
                if b - a < 2 * min_cells:
                    continue
                score = 0.0
                for k in PCS_KEYS:
                    seg = grad[k][a:b]
                    score += float(np.sum(np.abs(seg - seg.mean())))
                blocks.append((score, bi))
            if blocks or min_cells <= 2:
                break
            # relax thickness only as far as needed (never below 2 cells=20 m)
            min_cells = max(2, min_cells - 1)
        if not blocks:
            # final fallback: split the thickest block at its midpoint
            lengths = [(edges[i + 1] - edges[i], i) for i in range(len(edges) - 1)]
            bi = max(lengths)[1]
            a, b = edges[bi], edges[bi + 1]
            pos = (a + b) // 2
            edges = sorted(edges + [pos])
            log_rows.append({"target_blocks": int(target_blocks),
                             "new_blocks": len(edges) - 1, "cutoff_Hz": float(cutoff),
                             "split_block": bi, "block_edges": [a, b],
                             "gradient_score": 0.0, "candidate_trials": [],
                             "chosen_split": int(pos), "chosen_data_decrease": 0.0,
                             "min_cells_used": 0, "fallback": True})
            continue
        blocks.sort(reverse=True)
        chosen = None
        for score, bi in blocks[:3]:
            a, b = edges[bi], edges[bi + 1]
            cand_positions = set()
            for frac in (0.25, 0.5, 0.75):
                pos = int(round(a + frac * (b - a)))
                if pos - a >= min_cells and b - pos >= min_cells:
                    cand_positions.add(pos)
            # gradient-jump candidate
            jump_best, jump_pos = -1.0, None
            for pos in range(a + min_cells, b - min_cells + 1):
                jump = 0.0
                for k in PCS_KEYS:
                    jump += abs(float(grad[k][pos] - grad[k][pos - 1]))
                if jump > jump_best:
                    jump_best, jump_pos = jump, pos
            if jump_pos is not None:
                cand_positions.add(int(jump_pos))
            cand_rows = []
            for pos in sorted(cand_positions):
                et = edges[:bi + 1] + [pos] + edges[bi + 1:]
                Z = {k: block_edges_matrix(et) for k in PCS_KEYS}
                X = {k: np.ones((100, 1)) for k in PCS_KEYS}
                from round6_core import Grid6
                gt = Grid6(Z, X, args.xi, args.beta)
                dec, before, after = _projected_trial_decrease(
                    ctx, model, cutoff, gt, grad, params)
                cand_rows.append({"pos": int(pos), "data_decrease": float(dec),
                                  "before": float(before), "after": float(after)})
            cand_rows.sort(key=lambda r: r["data_decrease"], reverse=True)
            if chosen is None or cand_rows[0]["data_decrease"] > chosen["best"]["data_decrease"]:
                chosen = {"block_index": bi, "a": a, "b": b, "gradient_score": score,
                          "best": cand_rows[0], "candidates": cand_rows}
            if chosen["best"]["data_decrease"] > 0:
                break
        if chosen is None:
            raise RuntimeError("split search failed")
        pos = chosen["best"]["pos"]
        edges = sorted(edges + [pos])
        log_rows.append({"target_blocks": int(target_blocks),
                         "new_blocks": len(edges) - 1, "cutoff_Hz": float(cutoff),
                         "split_block": chosen["block_index"],
                         "block_edges": [chosen["a"], chosen["b"]],
                         "gradient_score": chosen["gradient_score"],
                         "candidate_trials": chosen["candidates"],
                         "min_cells_used": min_cells,
                         "chosen_split": int(pos),
                         "chosen_data_decrease": chosen["best"]["data_decrease"]})
    return edges


def method_m17(args, ctx):
    grids_log = []
    split_log = []
    stages = []
    cutoffs = parse_float_list(args.cutoffs)
    block_schedule = [5, 8, 12, 20]
    if len(cutoffs) != len(block_schedule):
        raise ValueError("m17 expects 4 cutoffs for block stages 5,8,12,20")
    model = {k: ctx["start"][k].copy() for k in PCS_KEYS}
    if args.variant == "adaptive":
        edges = list(np.linspace(0, 100, 6).astype(int))
        Z = {k: block_edges_matrix(edges) for k in PCS_KEYS}
        X = {k: np.ones((100, 1)) for k in PCS_KEYS}
        grid = Grid6(Z, X, args.xi, args.beta)
        for si, (cutoff, target) in enumerate(zip(cutoffs, block_schedule), 1):
            if si > 1:
                log_before = len(split_log)
                edges = _adaptive_split(ctx, model, edges, target, cutoff, args, split_log)
                Z = {k: block_edges_matrix(edges) for k in PCS_KEYS}
                grid = Grid6(Z, X, args.xi, args.beta)
            y = grid.project(model)
            transfer = float(np.sqrt(np.mean((grid.expand(y) - np.stack(
                [model[k] for k in PCS_KEYS])) ** 2)))
            op = standard_operator(ctx["wave"], ctx["obs"], cutoff)
            obj = Objective6(grid, ctx["wave"], ctx["obs"], cutoff, op,
                             tikhonov_x=args.tikhonov_x)
            t0 = perf_counter()
            f0 = float(obj.value(y))
            y, nit, msg, hist = solve_lbfgs(obj, y, args.iterations)
            model = grid.expand_dict(y)
            row = {"stage": si, "grid": f"1x{len(edges)-1}", "edges": list(edges),
                   "cutoff_Hz": float(cutoff), "transfer_rms": transfer,
                   "iterations": nit, "message": msg, "objective_initial": f0,
                   "objective_final": float(obj.value(y)),
                   "forward": obj.nf, "adjoint": obj.na,
                   "seconds": float(perf_counter() - t0),
                   "metrics": model_metrics(model, ctx["truth"])}
            stages.append(row)
            save_arrays(ctx["out"] / f"stage_{si:02d}_model.npz",
                        **{f"bl_{k}": model[k] for k in PCS_KEYS})
            save_json(ctx["out"] / f"stage_{si:02d}_history.json", hist)
            print(f"m17 stage {si} blocks={len(edges)-1} cutoff={cutoff} "
                  f"J={row['objective_final']:.5e} sw_mid={row['metrics']['sw']['layers']['middle']['rmse']:.4f} "
                  f"sw_deep={row['metrics']['sw']['layers']['deep']['rmse']:.4f} "
                  f"sec={row['seconds']:.1f}", flush=True)
    else:
        for si, (cutoff, target) in enumerate(zip(cutoffs, block_schedule), 1):
            grid = make_grid_from_token(f"1x{target}", "block", args.xi, args.beta)
            y = grid.project(model)
            transfer = float(np.sqrt(np.mean((grid.expand(y) - np.stack(
                [model[k] for k in PCS_KEYS])) ** 2)))
            op = standard_operator(ctx["wave"], ctx["obs"], cutoff)
            obj = Objective6(grid, ctx["wave"], ctx["obs"], cutoff, op,
                             tikhonov_x=args.tikhonov_x)
            t0 = perf_counter()
            f0 = float(obj.value(y))
            y, nit, msg, hist = solve_lbfgs(obj, y, args.iterations)
            model = grid.expand_dict(y)
            row = {"stage": si, "grid": f"1x{target}", "cutoff_Hz": float(cutoff),
                   "transfer_rms": transfer, "iterations": nit, "message": msg,
                   "objective_initial": f0, "objective_final": float(obj.value(y)),
                   "forward": obj.nf, "adjoint": obj.na,
                   "seconds": float(perf_counter() - t0),
                   "metrics": model_metrics(model, ctx["truth"])}
            stages.append(row)
            save_arrays(ctx["out"] / f"stage_{si:02d}_model.npz",
                        **{f"bl_{k}": model[k] for k in PCS_KEYS})
            save_json(ctx["out"] / f"stage_{si:02d}_history.json", hist)
            print(f"m17eq stage {si} blocks={target} cutoff={cutoff} "
                  f"J={row['objective_final']:.5e} sw_mid={row['metrics']['sw']['layers']['middle']['rmse']:.4f} "
                  f"sw_deep={row['metrics']['sw']['layers']['deep']['rmse']:.4f} "
                  f"sec={row['seconds']:.1f}", flush=True)
    # final release to full 2-D grid (100x100@55)
    rel_cut = cutoffs[-1]
    grid_full = make_grid_from_token("100x100", "linear", args.xi, args.beta)
    y = grid_full.project(model)
    transfer = float(np.sqrt(np.mean((grid_full.expand(y) - np.stack(
        [model[k] for k in PCS_KEYS])) ** 2)))
    op = standard_operator(ctx["wave"], ctx["obs"], rel_cut)
    obj = Objective6(grid_full, ctx["wave"], ctx["obs"], rel_cut, op,
                     tikhonov_x=args.tikhonov_x)
    t0 = perf_counter()
    f0 = float(obj.value(y))
    y, nit, msg, hist = solve_lbfgs(obj, y, args.iterations)
    model = grid_full.expand_dict(y)
    stages.append({"stage": "release_2d", "grid": "100x100", "cutoff_Hz": float(rel_cut),
                   "transfer_rms": transfer, "iterations": nit, "message": msg,
                   "objective_initial": f0, "objective_final": float(obj.value(y)),
                   "forward": obj.nf, "adjoint": obj.na,
                   "seconds": float(perf_counter() - t0),
                   "metrics": model_metrics(model, ctx["truth"])})
    save_arrays(ctx["out"] / "stage_release_model.npz", **{f"bl_{k}": model[k] for k in PCS_KEYS})
    save_json(ctx["out"] / "stage_release_history.json", hist)
    save_json(ctx["out"] / "adaptive_split_log.json", split_log)
    save_json(ctx["out"] / "stage_summary.json", {"stages": stages, "splits": split_log})
    print(f"m17 release J={stages[-1]['objective_final']:.5e} "
          f"sw_mid={stages[-1]['metrics']['sw']['layers']['middle']['rmse']:.4f} "
          f"sw_deep={stages[-1]['metrics']['sw']['layers']['deep']['rmse']:.4f}", flush=True)
    finish(ctx, model, extra={"method": "m17_adaptive_blocks", "variant": args.variant,
                              "stages": stages}, plot=args.plot, args=args)
    print(json.dumps({"method": "m17", "done": True, "variant": args.variant}), flush=True)


# ---------------------------------------------------------------------------
# Method 23: first/second-order difference L1 via ADMM, smooth L2 control
# ---------------------------------------------------------------------------

def _diff_apply(U, order):
    if order == 1:
        return np.diff(U, n=1, axis=1)
    if order == 2:
        return U[:, 2:, :] - 2.0 * U[:, 1:-1, :] + U[:, :-2, :]
    raise ValueError("order must be 1 or 2")


def _diff_adjoint(r, order):
    U = np.zeros((r.shape[0], 100, r.shape[2]), dtype=np.float64)
    if order == 1:
        U[:, :-1, :] -= r
        U[:, 1:, :] += r
    elif order == 2:
        U[:, :-2, :] += r
        U[:, 1:-1, :] -= 2.0 * r
        U[:, 2:, :] += r
    else:
        raise ValueError("order must be 1 or 2")
    return U


def _profile_regularization_metrics(model):
    out = {}
    for k in PCS_KEYS:
        a = np.asarray(model[k], dtype=np.float64)
        prof = a[:, 50]
        d1 = np.diff(prof)
        d2 = np.diff(prof, n=2)
        out[k] = {"center_total_variation": float(np.sum(np.abs(d1))),
                  "center_second_diff_l1": float(np.sum(np.abs(d2))),
                  "center_max_adjacent_jump": float(np.max(np.abs(d1))),
                  "rmse_vs_mean_smoothness": float(np.std(d1))}
    return out


def _calibrate_tv_lambda(ctx, grid, args):
    """Calibrate L1/smooth penalties on a deterministic non-uniform probe
    model (never truth).  Avoids zero-difference constant-M0 division."""
    probe = {}
    z = np.arange(100, dtype=np.float64)
    for i, k in enumerate(PCS_KEYS):
        lo, hi = PCS_LIMITS[i]
        base = float(ctx["start"][k][0, 0])
        amp = 0.08 * (hi - lo)
        prof = base + amp * (np.sin(2 * np.pi * z / 27.0) + 0.6 * np.cos(2 * np.pi * z / 11.0))
        prof = np.clip(prof, lo + 1e-4, hi - 1e-4)
        probe[k] = np.repeat(prof[:, None], 100, axis=1)
    probe_grid = make_grid_from_token("1x100", "block", args.xi, args.beta)
    y = probe_grid.project(probe)
    op = standard_operator(ctx["wave"], ctx["obs"], 10.0)
    obj0 = Objective6(probe_grid, ctx["wave"], ctx["obs"], 10.0, op, tikhonov_x=0.0)
    loss, g, _ = obj0.fg(y)
    full_probe = {k: probe_grid.expand_dict(y)[k] for k in PCS_KEYS}
    # per-pixel gradient (uniform in x, 100 columns)
    U = np.stack([full_probe[k] for k in PCS_KEYS], axis=0)
    G_data = np.zeros_like(U)
    for i, k in enumerate(PCS_KEYS):
        # g_y / scale = derivative wrt physical control c_i = sum_x dL/dm_i,x
        gc = g[probe_grid.offsets[k]] / probe_grid.scale[k].ravel()
        G_data[i] = (gc[:, None] / 100.0)
    N = 3 * (100 - args.order) * 100
    Udiff = _diff_apply(U, args.order)
    DnU = Udiff / np.sqrt(N)
    smooth_grad_unit = _diff_adjoint(_diff_apply(U, args.order), args.order) / N
    l1_grad_unit = _diff_adjoint(np.sign(Udiff), args.order) / np.sqrt(N)
    nd = float(np.linalg.norm(G_data))
    ps = float(np.linalg.norm(smooth_grad_unit))
    pl = float(np.linalg.norm(l1_grad_unit))
    ratio = float(args.reg_grad_ratio)
    reg_z = ratio * nd / max(ps, 1e-300)
    lam = ratio * nd / max(pl, 1e-300)
    typ = float(np.median(np.abs(DnU))) if DnU.size else 0.0
    return {"probe_description": "deterministic sin/cos perturbation of M0; not truth",
            "order": int(args.order), "data_gradient_l2": nd,
            "smooth_unit_gradient_l2": ps, "l1_unit_gradient_l2": pl,
            "target_penalty_to_data_gradient_ratio": ratio,
            "reg_z_l2": float(reg_z), "lam_l1": float(lam),
            "median_abs_DnU": typ}


def method_m23(args, ctx):
    grid = make_grid_from_token("1x100", "block", args.xi, args.beta)
    cutoffs = parse_float_list(args.cutoffs)
    cal = _calibrate_tv_lambda(ctx, grid, args)
    save_json(ctx["out"] / "regularization_calibration.json", cal)
    print("m23 calibration", json.dumps(cal), flush=True)
    model = {k: ctx["start"][k].copy() for k in PCS_KEYS}
    stages = []
    N = 3 * (100 - args.order) * 100
    if args.variant == "smooth_l2":
        for si, cutoff in enumerate(cutoffs, 1):
            y = grid.project(model)
            op = standard_operator(ctx["wave"], ctx["obs"], cutoff)
            obj = Objective6(grid, ctx["wave"], ctx["obs"], cutoff, op,
                             tikhonov_x=args.tikhonov_x, reg_z=cal["reg_z_l2"],
                             reg_z_order=args.order)
            t0 = perf_counter()
            f0 = float(obj.value(y))
            y, nit, msg, hist = solve_lbfgs(obj, y, args.iterations)
            model = grid.expand_dict(y)
            stages.append({"stage": si, "cutoff_Hz": float(cutoff), "iterations": nit,
                           "message": msg, "objective_initial": f0,
                           "objective_final": float(obj.value(y)),
                           "forward": obj.nf, "adjoint": obj.na,
                           "seconds": float(perf_counter() - t0),
                           "regularization_metrics": _profile_regularization_metrics(model),
                           "metrics": model_metrics(model, ctx["truth"])})
            save_arrays(ctx["out"] / f"stage_{si:02d}_model.npz",
                        **{f"bl_{k}": model[k] for k in PCS_KEYS})
            print(f"m23 l2 stage {si} cutoff={cutoff} J={stages[-1]['objective_final']:.5e} "
                  f"sw_mid={stages[-1]['metrics']['sw']['layers']['middle']['rmse']:.4f} "
                  f"sec={stages[-1]['seconds']:.1f}", flush=True)
    elif args.variant == "admm_tv":
        lam = cal["lam_l1"]
        typ = max(cal["median_abs_DnU"], 1e-8)
        rho = max(1e-4, float(args.rho_factor) * lam / typ)
        for si, cutoff in enumerate(cutoffs, 1):
            y = grid.project(model)
            U0 = np.stack([model[k] for k in PCS_KEYS], axis=0)
            Z = _diff_apply(U0, args.order) / np.sqrt(N)
            W = np.zeros_like(Z)
            op = standard_operator(ctx["wave"], ctx["obs"], cutoff)
            stage_rows = []
            t0 = perf_counter()
            for outer in range(args.admm_outer):
                def extra_pen(m):
                    U = np.stack([m[k] for k in PCS_KEYS], axis=0)
                    DnU = _diff_apply(U, args.order) / np.sqrt(N)
                    res = DnU - Z + W
                    val = 0.5 * rho * float(np.sum(res * res))
                    gm = rho * _diff_adjoint(res, args.order) / np.sqrt(N)
                    return val, {k: gm[i] for i, k in enumerate(PCS_KEYS)}
                obj = Objective6(grid, ctx["wave"], ctx["obs"], cutoff, op,
                                 tikhonov_x=args.tikhonov_x, extra_penalty=extra_pen)
                y, nit, msg, hist = solve_lbfgs(obj, y, args.admm_inner)
                model_inner = grid.expand_dict(y)
                U = np.stack([model_inner[k] for k in PCS_KEYS], axis=0)
                DnU = _diff_apply(U, args.order) / np.sqrt(N)
                Z_old = Z.copy()
                V = DnU + W
                thresh = lam / rho
                Z = np.sign(V) * np.maximum(np.abs(V) - thresh, 0.0)
                W = W + DnU - Z
                primal = float(np.linalg.norm(DnU - Z))
                # dual residual rho * Dn^T(Z-Z_old)
                dual_vec = rho * _diff_adjoint(Z - Z_old, args.order) / np.sqrt(N)
                dual = float(np.linalg.norm(dual_vec))
                data_loss, _ = op.loss_grad(obj.predict(y))
                l1 = float(np.sum(np.abs(Z)))
                row = {"stage": si, "cutoff_Hz": float(cutoff), "outer": outer,
                       "inner_iterations": nit, "data_loss": float(data_loss),
                       "l1_penalty": float(lam * l1), "primal_residual": primal,
                       "dual_residual": dual, "forward": obj.nf, "adjoint": obj.na}
                stage_rows.append(row)
                print(f"m23 admm stage={si} outer={outer} data={row['data_loss']:.5e} "
                      f"l1={row['l1_penalty']:.5e} primal={primal:.3e} dual={dual:.3e}", flush=True)
            model = grid.expand_dict(y)
            stages.append({"stage": si, "cutoff_Hz": float(cutoff),
                           "seconds": float(perf_counter() - t0),
                           "outer_rows": stage_rows,
                           "regularization_metrics": _profile_regularization_metrics(model),
                           "metrics": model_metrics(model, ctx["truth"])})
            save_arrays(ctx["out"] / f"stage_{si:02d}_model.npz",
                        **{f"bl_{k}": model[k] for k in PCS_KEYS})
            save_json(ctx["out"] / f"stage_{si:02d}_admm.json", stage_rows)
    else:
        raise ValueError(args.variant)
    save_json(ctx["out"] / "m23_summary.json", {
        "method": "m23_difference_tv", "variant": args.variant,
        "order": int(args.order), "cutoffs_Hz": cutoffs,
        "calibration": cal, "stages": stages,
        "metrics": model_metrics(model, ctx["truth"]),
        "regularization_metrics": _profile_regularization_metrics(model),
    })
    extra = {"method": "m23_difference_tv", "variant": args.variant,
             "order": int(args.order), "calibration": cal}
    finish(ctx, model, extra=extra, plot=args.plot, args=args)
    print(json.dumps({"method": "m23", "done": True, "variant": args.variant}), flush=True)


# ---------------------------------------------------------------------------
# Method 27: alternating block optimization vs joint
# ---------------------------------------------------------------------------

def method_m27(args, ctx):
    grid = make_grid_from_token(args.grid, args.basis, args.xi, args.beta)
    cutoffs = parse_float_list(args.cutoffs)
    model = {k: ctx["start"][k].copy() for k in PCS_KEYS}
    stages = []
    for si, cutoff in enumerate(cutoffs, 1):
        y = grid.project(model)
        op = standard_operator(ctx["wave"], ctx["obs"], cutoff)
        obj = Objective6(grid, ctx["wave"], ctx["obs"], cutoff, op,
                         tikhonov_x=args.tikhonov_x)
        t0 = perf_counter()
        f0 = float(obj.value(y))
        rows = []
        if args.variant == "joint":
            y, nit, msg, hist = solve_lbfgs(obj, y, args.iterations)
            rows.append({"block": "joint", "active": ",".join(PCS_KEYS),
                         "requested": int(args.iterations), "nit": nit,
                         "message": msg, "history": hist})
        else:
            if args.variant == "alt_phic_sw_joint":
                blocks = (["phi", "cc"], ["sw"], ["phi", "cc", "sw"])
            elif args.variant == "alt_sw_phic_joint":
                blocks = (["sw"], ["phi", "cc"], ["phi", "cc", "sw"])
            else:
                raise ValueError(args.variant)
            nb = max(1, args.iterations // len(blocks))
            remaining = args.iterations
            for bi_block, keys in enumerate(blocks):
                if remaining <= 0:
                    break
                use = remaining if bi_block == len(blocks) - 1 else min(nb, remaining)
                before_nf, before_na = obj.nf, obj.na
                y, nit, msg, hist = solve_active_lbfgs(obj, y, keys, use)
                rows.append({"block": "+".join(keys), "active": ",".join(keys),
                             "requested": int(use), "nit": nit, "message": msg,
                             "forward": obj.nf - before_nf, "adjoint": obj.na - before_na,
                             "history": hist})
                remaining -= use
        model = grid.expand_dict(y)
        stages.append({"stage": si, "cutoff_Hz": float(cutoff),
                       "iterations_requested": int(args.iterations),
                       "iterations_nit": int(sum(r["nit"] for r in rows)),
                       "forward": obj.nf, "adjoint": obj.na,
                       "objective_initial": f0, "objective_final": float(obj.value(y)),
                       "seconds": float(perf_counter() - t0), "blocks": rows,
                       "metrics": model_metrics(model, ctx["truth"])})
        save_arrays(ctx["out"] / f"stage_{si:02d}_model.npz",
                    **{f"bl_{k}": model[k] for k in PCS_KEYS})
        save_json(ctx["out"] / f"stage_{si:02d}_history.json", rows)
        print(f"m27 {args.variant} stage {si} cutoff={cutoff} J={stages[-1]['objective_final']:.5e} "
              f"sw_mid={stages[-1]['metrics']['sw']['layers']['middle']['rmse']:.4f} "
              f"sw_deep={stages[-1]['metrics']['sw']['layers']['deep']['rmse']:.4f} "
              f"sec={stages[-1]['seconds']:.1f}", flush=True)
    save_json(ctx["out"] / "m27_summary.json", {
        "method": "m27_alternating_blocks", "variant": args.variant,
        "grid": args.grid, "cutoffs_Hz": cutoffs,
        "iterations_per_band": int(args.iterations), "stages": stages,
        "metrics": model_metrics(model, ctx["truth"]),
    })
    finish(ctx, model, extra={"method": "m27_alternating_blocks", "variant": args.variant},
           plot=args.plot, args=args)
    print(json.dumps({"method": "m27", "done": True, "variant": args.variant}), flush=True)


# ---------------------------------------------------------------------------
# Lightweight extra methods
# ---------------------------------------------------------------------------

def method_m29(args, ctx):
    """Frequency revisit schedules via the fixed reduced-grid L-BFGS solver."""
    from round6_reduced import Grid, Objective, solve_lbfgs as reduced_lbfgs, metrics as rm
    stages = []
    model = {k: ctx["start"][k].copy() for k in PCS_KEYS}
    cutoffs = parse_float_list(args.cutoffs)
    op = None
    for si, cutoff in enumerate(cutoffs, 1):
        grid = make_grid_from_token(args.grid, args.basis, args.xi, args.beta)
        y = grid.project(model)
        oper = standard_operator(ctx["wave"], ctx["obs"], cutoff)
        obj = Objective6(grid, ctx["wave"], ctx["obs"], cutoff, oper,
                         tikhonov_x=args.tikhonov_x)
        t0 = perf_counter()
        f0 = float(obj.value(y))
        y, nit, msg, hist = solve_lbfgs(obj, y, args.iterations)
        model = grid.expand_dict(y)
        row = {"stage": si, "cutoff_Hz": float(cutoff), "iterations": nit,
               "message": msg, "objective_initial": f0,
               "objective_final": float(obj.value(y)), "forward": obj.nf,
               "adjoint": obj.na, "seconds": float(perf_counter() - t0),
               "metrics": model_metrics(model, ctx["truth"])}
        stages.append(row)
        save_arrays(ctx["out"] / f"stage_{si:02d}_model.npz",
                    **{f"bl_{k}": model[k] for k in PCS_KEYS})
        print(f"m29 stage {si} cutoff={cutoff} J={row['objective_final']:.5e} "
              f"sw_mid={row['metrics']['sw']['layers']['middle']['rmse']:.4f} "
              f"sw_deep={row['metrics']['sw']['layers']['deep']['rmse']:.4f}", flush=True)
    save_json(ctx["out"] / "m29_summary.json", {
        "method": "m29_frequency_revisit", "grid": args.grid,
        "cutoffs_Hz": cutoffs, "iterations_per_band": int(args.iterations),
        "stages": stages, "metrics": model_metrics(model, ctx["truth"])})
    finish(ctx, model, extra={"method": "m29_frequency_revisit",
                              "cutoffs_Hz": cutoffs}, plot=args.plot, args=args)
    print(json.dumps({"method": "m29", "done": True}), flush=True)


def method_m28(args, ctx):
    """Finite multi-start ensemble on a low-dimensional unknown-boundary grid."""
    grid = make_grid_from_token(args.grid, args.basis, args.xi, args.beta)
    base_y = grid.project(ctx["start"])
    rng = np.random.default_rng(args.seed)
    rows = []
    best = None
    for si in range(args.starts):
        if si == 0:
            y0 = base_y.copy()
        else:
            ctrl = base_y.reshape(-1).copy()
            # smooth low-frequency perturbations in physical control space
            y0 = base_y.copy()
            for i, k in enumerate(PCS_KEYS):
                sl = np.arange(y0.size)[grid.offsets[k]]
                amp = args.perturb * (PCS_LIMITS[i][1] - PCS_LIMITS[i][0])
                shape = grid.control_model(y0)[k].shape
                nz, nx = shape
                zt = np.linspace(0, 1, nz)[:, None]
                pert = rng.standard_normal((nz, nx))
                # smooth along depth by simple cumulative average
                pert = np.apply_along_axis(lambda v: np.convolve(v, np.ones(5) / 5, mode="same")
                                           if v.size >= 5 else v, 0, pert)
                pert = amp * pert / max(float(np.max(np.abs(pert))), 1e-12)
                yk = y0[grid.offsets[k]].reshape(nz, nx) + pert / grid.scale[k]
                y0[grid.offsets[k]] = np.clip(yk, grid.lo[grid.offsets[k]].reshape(nz, nx),
                                              grid.hi[grid.offsets[k]].reshape(nz, nx)).ravel()
        op = standard_operator(ctx["wave"], ctx["obs"], args.cutoff)
        obj = Objective6(grid, ctx["wave"], ctx["obs"], args.cutoff, op,
                         tikhonov_x=args.tikhonov_x)
        t0 = perf_counter()
        y, nit, msg, hist = solve_lbfgs(obj, y0, args.iterations)
        m = grid.expand_dict(y)
        met = model_metrics(m, ctx["truth"])
        row = {"start": si, "objective": float(obj.value(y)),
               "seconds": float(perf_counter() - t0),
               "sw_middle_rmse": met["sw"]["layers"]["middle"]["rmse"],
               "sw_deep_rmse": met["sw"]["layers"]["deep"]["rmse"],
               "full_rmse": float(np.sqrt(np.mean((m["sw"] - ctx["truth"]["sw"]) ** 2)))}
        rows.append(row)
        save_arrays(ctx["out"] / f"start_{si:02d}_model.npz",
                    **{f"bl_{k}": m[k] for k in PCS_KEYS})
        print(f"m28 start {si} obj={row['objective']:.5e} sw_mid={row['sw_middle_rmse']:.4f} "
              f"sw_deep={row['sw_deep_rmse']:.4f}", flush=True)
        if best is None or row["objective"] < best[0]:
            best = (row["objective"], m, y, si)
    arr = np.array([r["full_rmse"] for r in rows])
    save_json(ctx["out"] / "m28_summary.json", {
        "method": "m28_multistart", "grid": args.grid, "starts": rows,
        "median_sw_rmse": float(np.median(arr)), "q25_sw_rmse": float(np.percentile(arr, 25)),
        "q75_sw_rmse": float(np.percentile(arr, 75)), "best_start": best[3],
        "metrics_best": model_metrics(best[1], ctx["truth"])})
    finish(ctx, best[1], extra={"method": "m28_multistart",
                                "median_sw_rmse": float(np.median(arr)),
                                "starts_count": int(len(rows))}, plot=args.plot, args=args)
    print(json.dumps({"method": "m28", "done": True}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", required=True,
                    choices=["m01", "m02", "m09", "m14", "m15", "m17", "m23",
                             "m27", "m28", "m29", "m32"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="0:0")
    ap.add_argument("--fdom", type=float, default=30.0)
    ap.add_argument("--duration", type=float, default=0.8)
    ap.add_argument("--cutoff", type=float, default=10.0)
    ap.add_argument("--grid", default="1x10")
    ap.add_argument("--basis", choices=["linear", "block", "spline"], default="linear")
    ap.add_argument("--iterations", type=int, default=6)
    ap.add_argument("--xi", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tikhonov-x", type=float, default=0.01)
    ap.add_argument("--fd-step", type=float, default=3e-4)
    ap.add_argument("--cutoffs", default="10,20,35,55")
    ap.add_argument("--variant", default="raw")
    ap.add_argument("--mode", default="schur")
    ap.add_argument("--eq-lam", type=float, default=1e-4)
    ap.add_argument("--lam-nuis", type=float, default=1e-5)
    ap.add_argument("--lam-targ", type=float, default=1e-5)
    ap.add_argument("--trust-fraction", type=float, default=0.2)
    ap.add_argument("--floor-ratio", type=float, default=1e-4)
    ap.add_argument("--min-cells", type=int, default=5)
    ap.add_argument("--order", type=int, default=1)
    ap.add_argument("--reg-grad-ratio", type=float, default=0.05)
    ap.add_argument("--rho-factor", type=float, default=1.0)
    ap.add_argument("--admm-outer", type=int, default=4)
    ap.add_argument("--admm-inner", type=int, default=2)
    ap.add_argument("--starts", type=int, default=6)
    ap.add_argument("--holdout", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--perturb", type=float, default=0.08)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--cache-dir", type=Path,
                    default=REPO / "runs" / "round6-main" / "cache")
    args = ap.parse_args()
    t0 = perf_counter()
    ctx = build_context(args)
    ctx["args"] = args
    funcs = {"m01": method_m01, "m02": method_m02, "m09": method_m09,
             "m17": method_m17, "m23": method_m23, "m27": method_m27,
             "m28": method_m28, "m29": method_m29, "m14": method_m14,
             "m15": method_m15, "32": method_m32, "m32": method_m32}
    funcs[args.method](args, ctx)
    ctx["elapsed_s"] = float(perf_counter() - t0)
    # update run.json elapsed
    rp = ctx["out"] / "run.json"
    meta = json.loads(rp.read_text(encoding="utf-8"))
    meta["elapsed_s"] = ctx["elapsed_s"]
    save_json(rp, meta)
    sp = ctx["out"] / "summary.json"
    if sp.exists():
        sm = json.loads(sp.read_text(encoding="utf-8"))
        sm["elapsed_s"] = ctx["elapsed_s"]
        save_json(sp, sm)




# ---------------------------------------------------------------------------
# Lightweight extraction checks: pseudo-Huber (14), spectral whitening (15),
# leave-one-shot validation (32)
# ---------------------------------------------------------------------------

def _single_objective_run(ctx, args, operator, tag, check_seed=99, seed=None):
    if seed is not None:
        check_seed = seed
    grid = make_grid_from_token(args.grid, args.basis, args.xi, args.beta)
    obj = Objective6(grid, ctx["wave"], ctx["obs"], args.cutoff, operator,
                     tikhonov_x=args.tikhonov_x)
    y = grid.project(ctx["start"])
    deriv = check_directional(obj, y, h_values=(1e-3, 3e-4, 1e-4), seed=check_seed)
    t0 = perf_counter()
    f0 = float(obj.value(y))
    y, nit, msg, hist = solve_lbfgs(obj, y, args.iterations)
    model = grid.expand_dict(y)
    row = {"tag": tag, "grid": args.grid, "fdom_Hz": args.fdom,
           "cutoff_Hz": args.cutoff, "iterations": int(nit), "message": msg,
           "objective_initial": f0, "objective_final": float(obj.value(y)),
           "forward": obj.nf, "adjoint": obj.na,
           "seconds": float(perf_counter() - t0),
           "directional_check": deriv,
           "metrics": model_metrics(model, ctx["truth"])}
    return y, model, row


def method_m14(args, ctx):
    ctx["args"] = args
    grid = make_grid_from_token(args.grid, args.basis, args.xi, args.beta)
    obs = ctx["obs"]
    op_raw = standard_operator(ctx["wave"], obs, args.cutoff)
    rows = {}
    if args.variant == "huber":
        y0 = grid.project(ctx["start"])
        lp = Lowpass(obs.shape[0], args.cutoff)
        r0 = lp.apply(pressure(ctx["wave"], pcs_to_dv(ctx["start"])) - obs).astype(np.float64)
        delta = float(np.median(np.abs(r0)) / 0.6745) if np.median(np.abs(r0)) > 0 else 1e-6
        tw = np.ones(obs.shape[1]) / max(filtered_energy(obs, args.cutoff), 1e-30)
        op = HuberOperator(ctx["wave"], obs, args.cutoff, tw, delta)
        y, model, row = _single_objective_run(ctx, args, op, "huber", seed=141)
        row["huber_delta"] = delta
        row["residual_abs_median_at_M0"] = float(np.median(np.abs(r0)))
        rows["huber"] = row
    elif args.variant == "raw":
        y, model, row = _single_objective_run(ctx, args, op_raw, "raw_l2", seed=142)
        rows["raw"] = row
    else:
        raise ValueError(args.variant)
    model = grid.expand_dict(y)
    save_json(ctx["out"] / "m14_summary.json", {
        "method": "m14_pseudo_huber", "variant": args.variant,
        "grid": args.grid, "cutoff_Hz": args.cutoff,
        "iterations": int(args.iterations), "rows": rows,
        "metrics": model_metrics(model, ctx["truth"]),
        "note": "pseudo-Huber threshold fixed from initial residual before updates"})
    finish(ctx, model, extra={"method": "m14_pseudo_huber", "variant": args.variant},
           plot=args.plot, args=args)
    print(json.dumps({"method": "m14", "done": True, "variant": args.variant}), flush=True)


def method_m15(args, ctx):
    ctx["args"] = args
    grid = make_grid_from_token(args.grid, args.basis, args.xi, args.beta)
    obs = ctx["obs"]
    lp = Lowpass(obs.shape[0], args.cutoff)
    if args.variant == "raw":
        op = standard_operator(ctx["wave"], obs, args.cutoff)
        y, model, row = _single_objective_run(ctx, args, op, "raw_l2", seed=151)
        row_out = {"raw": row}
        gain_info = {"mode": "none"}
    elif args.variant in ("global", "shot"):
        lp_obs = lp.apply(obs).astype(np.float64)
        spec = np.fft.rfft(lp_obs, n=lp.nfft, axis=0)
        nf = spec.shape[0]
        if args.variant == "global":
            power = np.mean(np.abs(spec) ** 2, axis=1)
            floor = max(float(np.mean(power)) * 1e-4, 1e-30)
            gain = 1.0 / np.sqrt(power + floor)
            med = float(np.median(gain))
            gain = np.clip(gain / max(med, 1e-30), 0.05, 20.0)[:, None]
            gain_info = {"mode": "global", "floor": floor, "gain_min": float(gain.min()),
                         "gain_max": float(gain.max()), "median": float(np.median(gain))}
        else:
            # columns grouped per shot: ns blocks of nr traces
            ns, nr = 7, 288
            sp = spec.reshape(nf, ns, nr) if spec.shape[1] == ns * nr else None
            if sp is None:
                raise ValueError("unexpected trace count")
            power = np.mean(np.abs(sp) ** 2, axis=2)
            floor = np.maximum(np.mean(power, axis=0) * 1e-4, 1e-30)
            gain_s = 1.0 / np.sqrt(power + floor[None, :])
            med = np.median(gain_s, axis=0)
            gain_s = np.clip(gain_s / np.maximum(med[None, :], 1e-30), 0.05, 20.0)
            gain = np.repeat(gain_s[:, :, None], nr, axis=2).reshape(nf, ns * nr)
            gain_info = {"mode": "shot", "floor": floor.tolist(),
                         "gain_min": float(gain.min()), "gain_max": float(gain.max())}
        temp = SpectralWhiteningOperator(ctx["wave"], obs, args.cutoff,
                                         np.ones(obs.shape[1]), gain)
        z_obs = temp.apply(lp.apply(obs)).astype(np.float64)
        Ew = float(np.sum(z_obs ** 2))
        tw = np.ones(obs.shape[1]) / max(Ew, 1e-30)
        op = SpectralWhiteningOperator(ctx["wave"], obs, args.cutoff, tw, gain)
        y, model, row = _single_objective_run(ctx, args, op, f"whiten_{args.variant}",
                                              seed=152 if args.variant == "global" else 153)
        row["weighted_observation_energy"] = Ew
        row_out = {args.variant: row}
    else:
        raise ValueError(args.variant)
    model = grid.expand_dict(y)
    save_json(ctx["out"] / "m15_summary.json", {
        "method": "m15_spectral_whitening", "variant": args.variant,
        "grid": args.grid, "cutoff_Hz": args.cutoff,
        "iterations": int(args.iterations), "gain": gain_info,
        "rows": row_out, "metrics": model_metrics(model, ctx["truth"]),
        "note": "fixed observation-derived gain, reported weighted energies; missing low frequencies not treated as recovered"})
    finish(ctx, model, extra={"method": "m15_spectral_whitening", "variant": args.variant},
           plot=args.plot, args=args)
    print(json.dumps({"method": "m15", "done": True, "variant": args.variant}), flush=True)


def method_m32(args, ctx):
    ctx["args"] = args
    grid = make_grid_from_token(args.grid, args.basis, args.xi, args.beta)
    obs = ctx["obs"]
    ns, nr = 7, 288
    shots, mask = training_mask_traces(ns=ns, nr=nr, holdout_shots=(int(args.holdout),))
    hold_mask = 1.0 - mask
    # masked operator: training mask applied to data term, normalization, adjoint
    if args.variant == "masked":
        tw = mask / max(filtered_energy(obs, args.cutoff, mask), 1e-30)
        op = QuadraticOperator(ctx["wave"], obs, args.cutoff, trace_weights=tw)
    elif args.variant == "all":
        tw = np.ones(obs.shape[1]) / max(filtered_energy(obs, args.cutoff), 1e-30)
        op = QuadraticOperator(ctx["wave"], obs, args.cutoff, trace_weights=tw)
    else:
        raise ValueError(args.variant)
    obj = Objective6(grid, ctx["wave"], obs, args.cutoff, op, tikhonov_x=args.tikhonov_x)
    y0 = grid.project(ctx["start"])
    deriv = check_directional(obj, y0, h_values=(1e-3, 3e-4), seed=321)
    t0 = perf_counter()
    f0 = float(obj.value(y0))
    y, nit, msg, hist = solve_lbfgs(obj, y0, args.iterations)
    model = grid.expand_dict(y)
    # held-out validation residual (never in training data term/normalization/weights above)
    pred = pressure(ctx["wave"], pcs_to_dv(model))
    lp = Lowpass(obs.shape[0], args.cutoff)
    r = lp.apply(pred - obs).astype(np.float64)
    hold_idx = np.where(hold_mask > 0)[0]
    val_energy = float(np.sum(lp.apply(obs[:, hold_idx]).astype(np.float64) ** 2))
    val_loss = float(0.5 * np.sum(r[:, hold_idx] ** 2) / max(val_energy, 1e-30))
    train_loss = f0
    op_raw = standard_operator(ctx["wave"], obs, args.cutoff)
    obj_raw = Objective6(grid, ctx["wave"], obs, args.cutoff, op_raw,
                         tikhonov_x=args.tikhonov_x)
    raw_all = float(obj_raw.value(y))
    row = {"method": "m32_independent_validation", "variant": args.variant,
           "grid": args.grid, "holdout_shot": int(args.holdout),
           "holdout_traces": int(hold_idx.size), "train_trace_weight_sum": float(tw.sum()),
           "train_norm2": float(filtered_energy(obs, args.cutoff, mask)),
           "val_norm2": val_energy, "validation_loss": val_loss,
           "raw_all_shot_objective": raw_all,
           "objective_initial": train_loss, "objective_final": float(obj.value(y)),
           "iterations": int(nit), "message": msg,
           "forward": obj.nf, "adjoint": obj.na,
           "seconds": float(perf_counter() - t0),
           "directional_check": deriv,
           "metrics": model_metrics(model, ctx["truth"])}
    save_json(ctx["out"] / "m32_summary.json", row)
    finish(ctx, model, extra={"method": "m32_independent_validation",
                              "variant": args.variant, "holdout_shot": int(args.holdout),
                              "validation_loss": val_loss}, plot=args.plot, args=args)
    print(json.dumps({"method": "m32", "validation_loss": val_loss,
                      "raw_all_objective": raw_all}), flush=True)


if __name__ == "__main__":
    main()
