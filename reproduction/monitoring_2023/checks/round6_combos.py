#!/usr/bin/env python3
"""Round 6 combination chains with explicit cross-solver warm-start validation.

Combo 1: 1x5 small-dimensional bounded GN -> adaptive depth blocks ->
         background profile + zero-mean lateral residual -> full 2-D grid.
Combo 2: receiver-group normalized data -> Schur-complement block elimination
         -> joint raw waveform L2 refinement.
Every stage is written with bl_phi/bl_cc/bl_sw plus unit/bounds metadata and
the next stage loads, verifies and records the provenance before projecting.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import PCS_KEYS, PCS_LIMITS, save_arrays  # noqa: E402
from round6_core import (AdditiveGrid6, DEPTH_SLICE, Grid6, Objective6,  # noqa: E402
                         QuadraticOperator, basis_matrix, bounds_stats, center_profile,
                         check_directional, file_sha, filtered_energy,
                         group_normalized_weights, init_run, load_model_checkpoint,
                         make_grid_from_token, model_metrics, save_csv,
                         schur_solve_equivalence, solve_gn_generic, solve_lbfgs,
                         trace_group_ids, trace_shot_ids, training_mask_traces,
                         write_figures_paper, write_final, save_json)
from round6_methods import (_adaptive_split, build_context, common_eval,  # noqa: E402
                            finish, parse_float_list, standard_operator)
from round6_core import block_edges_matrix  # noqa: E402
from round4_common import unified_objective_value  # noqa: E402
from invert import pressure  # noqa: E402


def save_chain_stage(ctx, idx, name, model, grid_desc, extra=None):
    folder = ctx["out"] / "chain"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"stage_{idx:02d}_{name}.npz"
    save_arrays(path, **{f"bl_{k}": np.asarray(model[k], dtype=np.float64)
                         for k in PCS_KEYS})
    meta = {"stage": idx, "name": name, "relpath": str(path.relative_to(ctx["out"])),
            "sha256": file_sha(path), "keys": list(PCS_KEYS),
            "units": "SI: phi/cc/sw are PCS volume fractions", "shape": [100, 100],
            "pcs_bounds": [list(x) for x in PCS_LIMITS], "grid": grid_desc,
            "known_interfaces": False, "extra": extra or {}}
    mp = folder / f"stage_{idx:02d}_{name}.json"
    save_json(mp, meta)
    return path, meta


def load_chain_stage(ctx, idx, name):
    folder = ctx["out"] / "chain"
    path = folder / f"stage_{idx:02d}_{name}.npz"
    mp = folder / f"stage_{idx:02d}_{name}.json"
    meta = json.loads(mp.read_text(encoding="utf-8"))
    if file_sha(path) != meta["sha256"]:
        raise ValueError(f"chain checkpoint hash mismatch for {path}")
    model, prov = load_model_checkpoint(path, expected_shape=(100, 100),
                                        allow_known=False)
    prov.update({"stage": idx, "name": name, "sha256_checked": meta["sha256"],
                 "units": meta["units"], "pcs_bounds": meta["pcs_bounds"],
                 "shape_checked": True, "bounds_checked": True,
                 "projection_required_after_load": True})
    return model, prov


class _CtxView:
    def __init__(self, ctx):
        self.wave = ctx["wave"]
        self.obs = ctx["obs"]
        self.start = ctx["start"]
        self.truth = ctx["truth"]
        self.out = ctx["out"]


def _calibrate_lateral_penalty(grid, obj, model, ratio):
    """Set r-penalty coefficient so its gradient is ratio * data gradient on a
    deterministic lateral cosine probe (never truth)."""
    y = grid.project(model)
    try:
        _, g_data, _ = obj.fg(y)
        gnorm = float(np.linalg.norm(g_data))
    except FloatingPointError:
        gnorm = 1.0
    if not np.isfinite(gnorm) or gnorm <= 0:
        gnorm = 1.0
    probe = {}
    for i, k in enumerate(PCS_KEYS):
        m = np.asarray(model[k], dtype=np.float64)
        lo, hi = PCS_LIMITS[i]
        x = np.arange(100, dtype=np.float64)
        pat = np.cos(2.0 * np.pi * (x + 0.5) / 100.0)[None, :]
        m2 = np.clip(m + 0.03 * (hi - lo) * pat, lo + 1e-5, hi - 1e-5)
        probe[k] = m2
    def pen_mat(m, coeff=1.0):
        U = np.stack([np.asarray(m[k], dtype=np.float64) for k in PCS_KEYS], axis=0)
        r = U - U.mean(axis=-1, keepdims=True)
        N = len(PCS_KEYS) * 100 * 100
        val = 0.5 * coeff * float(np.sum(r * r)) / N
        gm = coeff * r / N
        return val, {k: gm[i] for i, k in enumerate(PCS_KEYS)}
    _, gm = pen_mat(probe, coeff=1.0)
    gpen_y = grid.transpose(gm)
    pnorm = float(np.linalg.norm(gpen_y))
    coeff = float(ratio) * gnorm / max(pnorm, 1e-30)
    return float(coeff), {"data_gradient_l2": gnorm, "unit_r_penalty_gradient_l2": pnorm,
                          "target_ratio": float(ratio), "coefficient": float(coeff)}


def combo1(args, ctx):
    t0 = perf_counter()
    stages = []
    provenance = []
    model = {k: ctx["start"][k].copy() for k in PCS_KEYS}
    cur_stage = 0
    if args.variant in ("full", "drop_adaptive", "drop_bglat", "drop_gn_and_adaptive"):
        if args.variant == "drop_gn_and_adaptive":
            pass
        else:
            # Stage 1: small-dim bounded GN on 1x5 linear grid
            grid = make_grid_from_token("1x5", "linear", args.xi, args.beta)
            y = grid.project(model)
            op = standard_operator(ctx["wave"], ctx["obs"], args.cutoff0)
            obj = Objective6(grid, ctx["wave"], ctx["obs"], args.cutoff0, op,
                             tikhonov_x=args.tikhonov_x)
            s0 = perf_counter()
            f0 = float(obj.value(y))
            y, nit, hist, _ = solve_gn_generic(
                obj, y, args.gn_iterations, h=args.fd_step,
                trust_fraction=args.gn_trust, damp_list=(1e-7, 1e-5, 1e-3, .1, 10.))
            model = grid.expand_dict(y)
            row = {"stage": "small_gn_1x5", "grid": "1x5", "variables": 15,
                   "cutoff_Hz": float(args.cutoff0), "iterations": int(nit),
                   "history": hist, "objective_initial": f0,
                   "objective_final": float(obj.value(y)),
                   "forward": obj.nf, "adjoint": obj.na,
                   "seconds": float(perf_counter() - s0),
                   "metrics": model_metrics(model, ctx["truth"])}
            stages.append(row)
            cur_stage += 1
            path, meta = save_chain_stage(ctx, cur_stage, "small_gn_1x5", model,
                                          {"type": "1x5", "basis": "linear"}, row)
            model, prov = load_chain_stage(ctx, cur_stage, "small_gn_1x5")
            provenance.append(prov)
            print(f"combo1 GN nit={nit} J={row['objective_final']:.5e} sec={row['seconds']:.1f}", flush=True)

    # Stage 2: adaptive blocks, starting from verified checkpoint
    if args.variant in ("full", "drop_gn", "drop_bglat"):
        splits = []
        edges = _adaptive_split(ctx, model, list(np.linspace(0, 100, 6).astype(int)),
                                args.adaptive_blocks, args.cutoff1, args, splits)
        grid = Grid6({k: __import__("round6_core").block_edges_matrix(edges) for k in PCS_KEYS},
                     {k: np.ones((100, 1)) for k in PCS_KEYS}, args.xi, args.beta)
        y = grid.project(model)
        transfer = float(np.sqrt(np.mean((grid.expand(y) - np.stack(
            [model[k] for k in PCS_KEYS])) ** 2)))
        op = standard_operator(ctx["wave"], ctx["obs"], args.cutoff1)
        obj = Objective6(grid, ctx["wave"], ctx["obs"], args.cutoff1, op,
                         tikhonov_x=args.tikhonov_x)
        s0 = perf_counter()
        f0 = float(obj.value(y))
        y, nit, msg, hist = solve_lbfgs(obj, y, args.iterations)
        model = grid.expand_dict(y)
        row = {"stage": "adaptive_blocks", "grid": f"1x{len(edges)-1}",
               "edges": list(edges), "cutoff_Hz": float(args.cutoff1),
               "transfer_rms": transfer, "splits": splits, "iterations": int(nit),
               "message": msg, "objective_initial": f0,
               "objective_final": float(obj.value(y)), "forward": obj.nf,
               "adjoint": obj.na, "seconds": float(perf_counter() - s0),
               "metrics": model_metrics(model, ctx["truth"])}
        stages.append(row)
        cur_stage += 1
        save_chain_stage(ctx, cur_stage, "adaptive_blocks", model,
                         {"type": "adaptive_block", "edges": list(edges)}, row)
        model, prov = load_chain_stage(ctx, cur_stage, "adaptive_blocks")
        provenance.append(prov)
        print(f"combo1 adaptive blocks={len(edges)-1} J={row['objective_final']:.5e} sec={row['seconds']:.1f}", flush=True)
    elif args.variant == "drop_adaptive" and provenance:
        model, prov = load_chain_stage(ctx, cur_stage, "small_gn_1x5")

    # Stage 3: background profile + zero-mean lateral residual with strong->weak penalty
    if args.variant in ("full", "drop_gn", "drop_adaptive"):
        grid = AdditiveGrid6(args.bg_nzb, args.bg_nzr, args.bg_modes, kind="linear",
                             xi=args.xi, beta=args.beta,
                             r_bound_frac=args.r_bound_frac, residual_basis="linear")
        y = grid.project(model)
        transfer = float(np.sqrt(np.mean((grid.expand(y) - np.stack(
            [model[k] for k in PCS_KEYS])) ** 2)))
        op = standard_operator(ctx["wave"], ctx["obs"], args.cutoff2)
        sub_rows = []
        s0 = perf_counter()
        # calibrate on a deterministic lateral cosine probe around current model
        base_model = grid.expand_dict(y)
        def make_extra(rr):
            def extra_pen(m):
                U = np.stack([np.asarray(m[k], dtype=np.float64) for k in PCS_KEYS], axis=0)
                r = U - U.mean(axis=-1, keepdims=True)
                N = len(PCS_KEYS) * 100 * 100
                val = 0.5 * rr * float(np.sum(r * r)) / N
                gm = rr * r / N
                return val, {k: gm[i] for i, k in enumerate(PCS_KEYS)}
            return extra_pen
        cal_probe = Objective6(grid, ctx["wave"], ctx["obs"], args.cutoff2, op,
                               tikhonov_x=args.tikhonov_x)
        coeff_strong, cal_strong = _calibrate_lateral_penalty(
            grid, cal_probe, base_model, args.reg_r_strong)
        coeff_weak, cal_weak = _calibrate_lateral_penalty(
            grid, cal_probe, base_model, args.reg_r_weak)
        for reg_txt, reg_r, n_it in (("strong", coeff_strong, 3),
                                     ("weak", coeff_weak, max(0, args.iterations - 3))):
            if n_it <= 0:
                continue
            obj = Objective6(grid, ctx["wave"], ctx["obs"], args.cutoff2, op,
                             tikhonov_x=args.tikhonov_x, extra_penalty=make_extra(reg_r))
            f0 = float(obj.value(y))
            y, nit, msg, hist = solve_lbfgs(obj, y, n_it)
            obj_end = float(obj.value(y))
            raw_model = grid.expand_dict(y)
            raw_viol = 0.0
            clip_fracs = []
            clipped = {}
            for i, k in enumerate(PCS_KEYS):
                lo, hi = PCS_LIMITS[i]
                arr = np.asarray(raw_model[k], dtype=np.float64)
                raw_viol = max(raw_viol, float(max(lo - arr.min(), arr.max() - hi, 0.0)))
                frac = float(np.mean((arr < lo) | (arr > hi)))
                clip_fracs.append(frac)
                clipped[k] = np.clip(arr, lo, hi)
            # re-project the clipped physical model; keep re-clipped field as truth
            for _ in range(3):
                y_re = grid.project(clipped)
                exp_re = grid.expand_dict(y_re)
                if max(float(max(PCS_LIMITS[i][0] - exp_re[k].min(),
                                  exp_re[k].max() - PCS_LIMITS[i][1], 0.0))
                       for i, k in enumerate(PCS_KEYS)) <= 1e-8:
                    break
                clipped = {k: np.clip(exp_re[k], *PCS_LIMITS[i])
                           for i, k in enumerate(PCS_KEYS)}
            model_stage = {k: clipped[k].copy() for k in PCS_KEYS}
            y = grid.project(model_stage)
            sub_rows.append({"penalty": reg_txt, "r_l2_coeff": float(reg_r),
                             "calibration": cal_strong if reg_txt == "strong" else cal_weak,
                             "iterations": int(nit), "message": msg,
                             "objective_initial": f0,
                             "objective_final": obj_end,
                             "raw_max_bound_violation": raw_viol,
                             "pcs_clip_fraction_max": float(max(clip_fracs)),
                             "forward": obj.nf, "adjoint": obj.na,
                             "history": hist})
        model = {k: np.asarray(model_stage[k], dtype=np.float64).copy() for k in PCS_KEYS}
        row = {"stage": "background_lateral", "grid": f"bg{args.bg_nzb}+r{args.bg_nzr}x{args.bg_modes}",
               "cutoff_Hz": float(args.cutoff2), "transfer_rms": transfer,
               "substages": sub_rows, "forward": obj.nf, "adjoint": obj.na,
               "seconds": float(perf_counter() - s0),
               "lateral_constraint_max_abs_rowmean": float(max(
                   float(np.max(np.abs(np.asarray(model[k]).mean(axis=-1, keepdims=True))))
                   for k in PCS_KEYS)),
               "lateral_residual_rms": float(np.sqrt(np.mean([
                   float(np.mean((np.asarray(model[k]) - np.asarray(model[k]).mean(
                       axis=-1, keepdims=True)) ** 2)) for k in PCS_KEYS]))),
               "metrics": model_metrics(model, ctx["truth"])}
        stages.append(row)
        cur_stage += 1
        save_chain_stage(ctx, cur_stage, "background_lateral", model,
                         {"type": "additive_bg_lateral", "nzb": args.bg_nzb,
                          "nzr": args.bg_nzr, "nxmodes": args.bg_modes}, row)
        model, prov = load_chain_stage(ctx, cur_stage, "background_lateral")
        provenance.append(prov)
        print(f"combo1 bg+lateral J={sub_rows[-1]['objective_final']:.5e} sec={row['seconds']:.1f}", flush=True)

    # Stage 4: full 2-D release
    grid = make_grid_from_token("100x100", "linear", args.xi, args.beta)
    y = grid.project(model)
    transfer = float(np.sqrt(np.mean((grid.expand(y) - np.stack(
        [model[k] for k in PCS_KEYS])) ** 2)))
    op = standard_operator(ctx["wave"], ctx["obs"], args.cutoff3)
    obj = Objective6(grid, ctx["wave"], ctx["obs"], args.cutoff3, op,
                     tikhonov_x=args.tikhonov_x)
    s0 = perf_counter()
    f0 = float(obj.value(y))
    y, nit, msg, hist = solve_lbfgs(obj, y, args.iterations)
    model = grid.expand_dict(y)
    row = {"stage": "release_2d", "grid": "100x100", "cutoff_Hz": float(args.cutoff3),
           "transfer_rms": transfer, "iterations": int(nit), "message": msg,
           "objective_initial": f0, "objective_final": float(obj.value(y)),
           "forward": obj.nf, "adjoint": obj.na,
           "seconds": float(perf_counter() - s0),
           "metrics": model_metrics(model, ctx["truth"])}
    stages.append(row)
    cur_stage += 1
    save_chain_stage(ctx, cur_stage, "release_2d", model, {"type": "full_2d"}, row)
    model, prov = load_chain_stage(ctx, cur_stage, "release_2d")
    provenance.append(prov)
    print(f"combo1 release2d J={row['objective_final']:.5e} "
          f"sw_mid={row['metrics']['sw']['layers']['middle']['rmse']:.4f} "
          f"sw_deep={row['metrics']['sw']['layers']['deep']['rmse']:.4f}", flush=True)
    save_json(ctx["out"] / "combo_summary.json", {
        "combo": "combo1_gn_adaptive_bglat_2d", "variant": args.variant,
        "cutoffs_Hz": [float(x) for x in (args.cutoff0, args.cutoff1, args.cutoff2, args.cutoff3)],
        "stages": stages, "provenance": provenance,
        "metrics": model_metrics(model, ctx["truth"]),
    })
    finish(ctx, model, extra={"method": "combo1", "variant": args.variant,
                              "chain_provenance": provenance},
           plot=args.plot, args=args)
    print(json.dumps({"combo": "combo1", "done": True, "variant": args.variant}), flush=True)


def combo2(args, ctx):
    t0 = perf_counter()
    grid = make_grid_from_token(args.grid, args.basis, args.xi, args.beta)
    groups = trace_group_ids(288, 7)[:ctx["obs"].shape[1]]
    shots, mask = training_mask_traces(ns=7, nr=288)
    w_raw, info_raw = group_normalized_weights(ctx["obs"], args.cutoff, groups, mask=mask,
                                                mode="raw")
    w_eq, info_eq = group_normalized_weights(ctx["obs"], args.cutoff, groups, mask=mask,
                                              mode="equal3", floor_ratio=args.floor_ratio)
    stages = []
    provenance = []
    model = {k: ctx["start"][k].copy() for k in PCS_KEYS}
    cur = 0
    if args.variant in ("full", "drop_schur"):
        op = QuadraticOperator(ctx["wave"], ctx["obs"], args.cutoff, trace_weights=w_eq)
        obj = Objective6(grid, ctx["wave"], ctx["obs"], args.cutoff, op,
                         tikhonov_x=args.tikhonov_x)
        y = grid.project(model)
        s0 = perf_counter()
        f0 = float(obj.value(y))
        y, nit, msg, hist = solve_lbfgs(obj, y, args.group_iterations)
        model = grid.expand_dict(y)
        row = {"stage": "group_equal3", "grid": args.grid, "cutoff_Hz": float(args.cutoff),
               "iterations": int(nit), "message": msg, "objective_initial": f0,
               "objective_final": float(obj.value(y)), "forward": obj.nf,
               "adjoint": obj.na, "seconds": float(perf_counter() - s0),
               "metrics": model_metrics(model, ctx["truth"])}
        stages.append(row)
        cur += 1
        save_chain_stage(ctx, cur, "group_equal3", model,
                         {"type": "receiver_group_weights_equal3"}, row)
        model, prov = load_chain_stage(ctx, cur, "group_equal3")
        provenance.append(prov)
        print(f"combo2 group J={row['objective_final']:.5e} sec={row['seconds']:.1f}", flush=True)
    if args.variant in ("full", "drop_group"):
        op = standard_operator(ctx["wave"], ctx["obs"], args.cutoff)
        obj = Objective6(grid, ctx["wave"], ctx["obs"], args.cutoff, op,
                         tikhonov_x=args.tikhonov_x)
        y = grid.project(model)
        idx = np.concatenate([np.arange(y.size)[grid.offsets[k]] for k in PCS_KEYS])
        nuis = np.concatenate([np.arange(y.size)[grid.offsets["phi"]],
                               np.arange(y.size)[grid.offsets["cc"]]])
        targ = np.arange(y.size)[grid.offsets["sw"]]
        s0 = perf_counter()
        f0 = float(obj.value(y))
        y, nit, hist, _ = solve_gn_generic(
            obj, y, args.schur_iterations, h=args.fd_step,
            trust_fraction=args.trust_fraction,
            block_schur={"nuisance": nuis, "target": targ,
                         "lam_nuis": args.lam_nuis, "lam_targ": args.lam_targ})
        model = grid.expand_dict(y)
        row = {"stage": "schur", "grid": args.grid, "cutoff_Hz": float(args.cutoff),
               "iterations": int(nit), "history": hist, "objective_initial": f0,
               "objective_final": float(obj.value(y)), "forward": obj.nf,
               "adjoint": obj.na, "seconds": float(perf_counter() - s0),
               "metrics": model_metrics(model, ctx["truth"])}
        stages.append(row)
        cur += 1
        save_chain_stage(ctx, cur, "schur", model, {"type": "schur_block_elimination"}, row)
        model, prov = load_chain_stage(ctx, cur, "schur")
        provenance.append(prov)
        print(f"combo2 schur nit={nit} J={row['objective_final']:.5e} sec={row['seconds']:.1f}", flush=True)
    if args.variant in ("full", "drop_group", "drop_schur"):
        op = standard_operator(ctx["wave"], ctx["obs"], args.cutoff)
        obj = Objective6(grid, ctx["wave"], ctx["obs"], args.cutoff, op,
                         tikhonov_x=args.tikhonov_x)
        y = grid.project(model)
        s0 = perf_counter()
        f0 = float(obj.value(y))
        y, nit, msg, hist = solve_lbfgs(obj, y, args.raw_iterations)
        model = grid.expand_dict(y)
        row = {"stage": "raw_joint", "grid": args.grid, "cutoff_Hz": float(args.cutoff),
               "iterations": int(nit), "message": msg, "objective_initial": f0,
               "objective_final": float(obj.value(y)), "forward": obj.nf,
               "adjoint": obj.na, "seconds": float(perf_counter() - s0),
               "metrics": model_metrics(model, ctx["truth"])}
        stages.append(row)
        cur += 1
        save_chain_stage(ctx, cur, "raw_joint", model, {"type": "raw_l2_joint"}, row)
        model, prov = load_chain_stage(ctx, cur, "raw_joint")
        provenance.append(prov)
        print(f"combo2 raw J={row['objective_final']:.5e} "
              f"sw_mid={row['metrics']['sw']['layers']['middle']['rmse']:.4f} "
              f"sw_deep={row['metrics']['sw']['layers']['deep']['rmse']:.4f}", flush=True)
    # common raw objective evaluation at final model (and start)
    op_raw = standard_operator(ctx["wave"], ctx["obs"], args.cutoff)
    obj_raw = Objective6(grid, ctx["wave"], ctx["obs"], args.cutoff, op_raw,
                         tikhonov_x=args.tikhonov_x)
    common_final = float(obj_raw.value(grid.project(model)))
    common_start = float(obj_raw.value(grid.project(ctx["start"])))
    save_json(ctx["out"] / "combo_summary.json", {
        "combo": "combo2_groups_schur_raw", "variant": args.variant,
        "grid": args.grid, "cutoff_Hz": float(args.cutoff),
        "group_iterations": int(args.group_iterations),
        "schur_iterations": int(args.schur_iterations),
        "raw_iterations": int(args.raw_iterations),
        "weights_info": {"raw": info_raw, "equal3": info_eq},
        "common_raw_objective_start": common_start,
        "common_raw_objective_final": common_final,
        "stages": stages, "provenance": provenance,
        "metrics": model_metrics(model, ctx["truth"]),
    })
    finish(ctx, model, extra={"method": "combo2", "variant": args.variant,
                              "common_raw_objective": common_final},
           plot=args.plot, args=args)
    print(json.dumps({"combo": "combo2", "done": True, "variant": args.variant}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combo", required=True, choices=["combo1", "combo2"])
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
    ap.add_argument("--variant", default="full")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--cache-dir", type=Path,
                    default=REPO / "runs" / "round6-main" / "cache")
    # combo1 settings
    ap.add_argument("--min-cells", type=int, default=5)
    ap.add_argument("--gn-iterations", type=int, default=2)
    ap.add_argument("--gn-trust", type=float, default=0.2)
    ap.add_argument("--adaptive-blocks", type=int, default=12)
    ap.add_argument("--cutoff0", type=float, default=10.0)
    ap.add_argument("--cutoff1", type=float, default=20.0)
    ap.add_argument("--cutoff2", type=float, default=35.0)
    ap.add_argument("--cutoff3", type=float, default=55.0)
    ap.add_argument("--bg-nzb", type=int, default=50)
    ap.add_argument("--bg-nzr", type=int, default=20)
    ap.add_argument("--bg-modes", type=int, default=4)
    ap.add_argument("--r-bound-frac", type=float, default=0.25)
    ap.add_argument("--reg-r-strong", type=float, default=1e-1)
    ap.add_argument("--reg-r-weak", type=float, default=1e-3)
    # combo2 settings
    ap.add_argument("--group-iterations", type=int, default=3)
    ap.add_argument("--schur-iterations", type=int, default=2)
    ap.add_argument("--raw-iterations", type=int, default=4)
    ap.add_argument("--lam-nuis", type=float, default=1e-2)
    ap.add_argument("--lam-targ", type=float, default=1e-5)
    ap.add_argument("--trust-fraction", type=float, default=0.1)
    ap.add_argument("--floor-ratio", type=float, default=1e-4)
    args = ap.parse_args()
    t0 = perf_counter()
    ctx = build_context(args)
    ctx["args"] = args
    if args.combo == "combo1":
        combo1(args, ctx)
    else:
        combo2(args, ctx)
    ctx["elapsed_s"] = float(perf_counter() - t0)
    rp = ctx["out"] / "run.json"
    meta = json.loads(rp.read_text(encoding="utf-8"))
    meta["elapsed_s"] = ctx["elapsed_s"]
    save_json(rp, meta)
    sp = ctx["out"] / "summary.json"
    if sp.exists():
        sm = json.loads(sp.read_text(encoding="utf-8"))
        sm["elapsed_s"] = ctx["elapsed_s"]
        save_json(sp, sm)


if __name__ == "__main__":
    main()
