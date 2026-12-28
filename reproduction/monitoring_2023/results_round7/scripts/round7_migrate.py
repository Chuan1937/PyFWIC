#!/usr/bin/env python3
"""Round 7 uniform-M0 / low-dimensional warm-start migration experiments.

Sources are restricted to uniform-M0 results or a low-dimensional stage from
uniform M0 (never C-I truth-assisted models).  Records checkpoint hashes,
provenance, optional background transforms, extra-low-frequency observations,
and full 2-D 30 Hz 30/25/35/40/55 cutoffs with resume support.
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

from case import DV_KEYS, PCS_KEYS, PCS_LIMITS, layered_models, pcs_to_dv, save_arrays  # noqa: E402
from round5_common import build_wave, sha256_file  # noqa: E402
from round7_common import (C_MAIN, CUTOFFS_DEFAULT, Round7Objective, coeff_label,  # noqa: E402
                           compare_init_final, completed_run, config_hash,
                           evaluate_unified, flat_metrics, get_observations7,
                           init_run_metadata, load_json, model_metrics, model_sha,
                           parse_float_list, resolve_initial_spec, save_csv,
                           save_json, solve_lbfgs7, truth_models, validate_or_resume,
                           write_matrix_run_outputs)


def load_checkpoint_validated(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as z:
        model = {k: np.asarray(z[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}
    for i, k in enumerate(PCS_KEYS):
        lo, hi = PCS_LIMITS[i]
        a = model[k]
        if a.shape != (100, 100) or not np.isfinite(a).all() or \
                a.min() < lo - 1e-7 or a.max() > hi + 1e-7:
            raise ValueError(f"invalid checkpoint model {k}")
    meta = load_json(path.parent.parent / "run.json") if \
        (path.parent.parent / "run.json").is_file() else load_json(path.parent / "run.json")
    cfg = meta.get("config", {})
    known = bool(cfg.get("known_interfaces", False) or meta.get("known_interfaces", False) or
                 "known" in str(path))
    if known:
        raise ValueError(f"refusing known-interface checkpoint: {path}")
    # Uniform-M0 provenance: accept old round6_reduced config (initial uniform M0)
    source_ok = True
    reason = []
    if cfg.get("mode") == "round7_matrix_full2d":
        init_spec = cfg.get("initial_spec", {})
        if init_spec.get("preset") not in ("M0", "uniform"):
            source_ok = False
            reason.append(f"initial_spec={init_spec}")
    elif cfg:
        # round6 reduced config has no 'initial' key; its runner always starts uniform M0
        if cfg.get("initial", "uniform_M0") not in ("uniform_M0", "M0", "uniform"):
            source_ok = False
            reason.append(f"initial={cfg.get('initial')}")
    if not source_ok:
        raise ValueError(f"checkpoint is not uniform-M0 provenance: {reason}")
    prov = {
        "path": str(path), "sha256": sha256_file(path),
        "model_sha256": model_sha(model),
        "source_run_config": {k: cfg.get(k) for k in
                              ("mode", "schedule", "basis", "solver", "iterations",
                               "fdom", "known_interfaces", "initial") if k in cfg},
        "source_commit": meta.get("commit"),
        "known_interface": False,
        "uniform_m0_provenance_check": True,
        "source_metrics_summary": model_metrics(model, truth_models()[0], C_MAIN)["summary"],
    }
    return model, prov


def run_lowdim_stage(args, wave, source, truth_base, cache_dir):
    """Low-dimensional uniform-M0 stage: 1xN L-BFGS-B or bounded FD GN."""
    from round6_core import (Objective6, check_directional, make_grid_from_token,
                             model_metrics as r6_metrics, solve_gn_generic, solve_lbfgs)
    from round6_methods import standard_operator
    grid = make_grid_from_token(args.lowdim_grid, args.lowdim_basis, args.xi, args.beta)
    source.Ricker(args.lowdim_fdom)
    obs, obs_meta = get_observations7(
        wave, source, truth_base, float(args.lowdim_fdom), float(args.duration),
        C_MAIN, cache_dir, verify=True)
    op = standard_operator(wave, obs, float(args.lowdim_cutoff))
    obj = Objective6(grid, wave, obs, float(args.lowdim_cutoff), op,
                     tikhonov_x=args.tikhonov_x)
    y = grid.project(truth_models()[2])
    t0 = perf_counter()
    f0 = float(obj.value(y))
    if args.lowdim_solver == "lbfgs":
        y, nit, msg, hist = solve_lbfgs(obj, y, int(args.lowdim_iterations))
        solver_hist = {"nit": int(nit), "message": msg, "history": hist}
    elif args.lowdim_solver == "gn":
        y, n_hist, hist, _ = solve_gn_generic(
            obj, y, int(args.lowdim_iterations), h=float(args.lowdim_fd_step),
            trust_fraction=float(args.lowdim_gn_trust))
        solver_hist = {"iterations": int(n_hist), "history": hist}
    else:
        raise ValueError(args.lowdim_solver)
    model = grid.expand_dict(y)
    bm = r6_metrics(model, truth_base)
    cost = {
        "solver": args.lowdim_solver, "grid": args.lowdim_grid,
        "basis": args.lowdim_basis, "iterations": int(args.lowdim_iterations),
        "fdom_Hz": float(args.lowdim_fdom), "cutoff_Hz": float(args.lowdim_cutoff),
        "objective_initial": f0, "objective_final": float(obj.value(y)),
        "forward": int(obj.nf), "adjoint": int(obj.na),
        "seconds": float(perf_counter() - t0),
        "vp_mu_coeff_forward": float(C_MAIN),
        "vp_mu_coeff_gradient": float(C_MAIN),
        "observation_vp_mu_coeff": float(C_MAIN),
        "observation": obs_meta,
        "metrics_r6_keys": bm,
        "metrics_summary": model_metrics(model, truth_base, C_MAIN)["summary"],
        "solver_history_summary": {k: v for k, v in solver_hist.items() if k != "history"},
        "radius_from_m0_rms": float(np.sqrt(np.mean(np.stack(
            [model[k] - truth_models()[2][k] for k in PCS_KEYS]) ** 2))),
        "uses_extra_lowfreq_observations": bool(
            abs(float(args.lowdim_fdom) - float(args.fdom)) > 1e-12),
    }
    save_json(Path(args.out) / "lowdim_summary.json", cost)
    save_arrays(Path(args.out) / "lowdim_model.npz",
                **{f"bl_{k}": model[k] for k in PCS_KEYS})
    return model, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--category", default="paper_uniform_migration")
    ap.add_argument("--device", default="0:0")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--checkpoint-smooth-sigma", type=float, default=0.0)
    ap.add_argument("--reset-sw", action="store_true")
    ap.add_argument("--lowdim-stage", action="store_true")
    ap.add_argument("--lowdim-solver", choices=["lbfgs", "gn"], default="lbfgs")
    ap.add_argument("--lowdim-grid", default="1x10")
    ap.add_argument("--lowdim-basis", default="linear")
    ap.add_argument("--lowdim-iterations", type=int, default=100)
    ap.add_argument("--lowdim-fdom", type=float, default=30.0)
    ap.add_argument("--lowdim-cutoff", type=float, default=10.0)
    ap.add_argument("--lowdim-fd-step", type=float, default=3e-4)
    ap.add_argument("--lowdim-gn-trust", type=float, default=0.2)
    ap.add_argument("--fdom", type=float, default=30.0)
    ap.add_argument("--duration", type=float, default=0.8)
    ap.add_argument("--cutoffs", default=",".join(str(x) for x in CUTOFFS_DEFAULT))
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--xi", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tikhonov-x", type=float, default=0.01)
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs" / "round7" / "cache")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if not args.label:
        args.label = args.out.name
    if args.checkpoint is None and not args.lowdim_stage:
        raise ValueError("provide --checkpoint or --lowdim-stage")
    out = args.out.resolve()
    t0 = perf_counter()
    truth_base, truth_mon, m0 = truth_models()

    # Resolve source model / provenance before building config (CPU only).
    lowdim_info = {}
    if args.checkpoint is not None:
        source_model, source_prov = load_checkpoint_validated(args.checkpoint)
    else:
        source_model, source_prov = None, None
        lowdim_saved = out / "lowdim_model.npz"
        if lowdim_saved.is_file() and args.resume:
            with np.load(lowdim_saved) as z:
                source_model = {k: np.asarray(z[f"bl_{k}"], dtype=np.float64)
                                for k in PCS_KEYS}
            lowdim_info = load_json(out / "lowdim_summary.json")
            source_prov = {"path": str(lowdim_saved), "sha256": sha256_file(lowdim_saved),
                           "model_sha256": model_sha(source_model),
                           "uniform_m0_provenance_check": True,
                           "source": "round7 lowdim stage from uniform M0"}
    if source_model is not None:
        init_model = {k: source_model[k].copy() for k in PCS_KEYS}
        transforms = []
        if args.checkpoint_smooth_sigma > 0:
            from round7_common import smooth_model_depth
            init_model = smooth_model_depth(init_model, args.checkpoint_smooth_sigma, "reflect")
            transforms.append(("smooth_depth_gaussian_reflect", args.checkpoint_smooth_sigma))
        if args.reset_sw:
            init_model["sw"] = m0["sw"].copy()
            transforms.append(("reset_sw_to_uniform_m0", 0.20))
        init_meta = {
            "preset": "warm_start_transformed",
            "description": "uniform-M0 derived source with transforms " + str(transforms),
            "spec": {"source_provenance": source_prov, "transforms": transforms},
            "transforms": transforms,
            "initial_model_sha256": model_sha(init_model),
            "source_model_sha256": model_sha(source_model),
            "uses_baseline_truth_smooth": False,
        }
    else:
        init_model = None
        init_meta = {}

    config = {
        "mode": "round7_migrate_full2d",
        "label": args.label, "category": args.category,
        "source": ("checkpoint" if args.checkpoint is not None else "lowdim_stage"),
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "checkpoint_sha256": source_prov.get("sha256") if source_prov else None,
        "checkpoint_transform": {
            "smooth_sigma": float(args.checkpoint_smooth_sigma),
            "reset_sw": bool(args.reset_sw),
        },
        "lowdim_stage": bool(args.lowdim_stage),
        "lowdim_config": {
            "solver": args.lowdim_solver, "grid": args.lowdim_grid,
            "basis": args.lowdim_basis, "iterations": int(args.lowdim_iterations),
            "fdom_Hz": float(args.lowdim_fdom), "cutoff_Hz": float(args.lowdim_cutoff),
        } if args.lowdim_stage else None,
        "initial_model_sha256": init_meta.get("initial_model_sha256"),
        "known_interfaces": False,
        "vp_mu_coeff_inversion_forward": float(C_MAIN),
        "vp_mu_coeff_inversion_gradient": float(C_MAIN),
        "vp_mu_coeff_observation": float(C_MAIN),
        "vp_mu_coeff_evaluation": float(C_MAIN),
        "vp_mu_coeff_plot": float(C_MAIN),
        "cutoffs_Hz": parse_float_list(args.cutoffs),
        "fdom_Hz": float(args.fdom), "duration_s": float(args.duration),
        "iterations_per_block": [["all", int(args.iterations)]],
        "solver_mode": "joint",
        "xi": float(args.xi), "beta": float(args.beta),
        "tikhonov_x": float(args.tikhonov_x),
        "extra_low_frequency_observations": bool(args.lowdim_stage and
                                                 abs(args.lowdim_fdom - args.fdom) > 1e-12),
    }
    if args.lowdim_stage and not args.resume:
        # config hash must be known for resume; write once after lowdim computed.
        pass
    prev_meta, is_resume = validate_or_resume(out, config, args.resume)
    if is_resume and completed_run(out):
        print(f"already complete {out}", flush=True)
        return
    (out / "pcs_staged").mkdir(parents=True, exist_ok=True)
    (out / "pcs_baseline").mkdir(parents=True, exist_ok=True)
    wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
        build_wave(args.device, fdom=args.fdom, duration=args.duration)
    meta = init_run_metadata(out, config, Path(__file__), wave, args.device)
    meta["source_provenance"] = source_prov
    meta["initial_meta"] = init_meta
    save_json(out / "run.json", meta)

    if args.lowdim_stage:
        lowdim_saved = out / "lowdim_model.npz"
        if lowdim_saved.is_file() and args.resume:
            with np.load(lowdim_saved) as z:
                source_model = {k: np.asarray(z[f"bl_{k}"], dtype=np.float64)
                                for k in PCS_KEYS}
            lowdim_info = load_json(out / "lowdim_summary.json")
            source_prov = {"path": str(lowdim_saved), "sha256": sha256_file(lowdim_saved),
                           "model_sha256": model_sha(source_model),
                           "uniform_m0_provenance_check": True,
                           "source": "round7 lowdim stage from uniform M0"}
            init_model = {k: source_model[k].copy() for k in PCS_KEYS}
            transforms = []
            if args.checkpoint_smooth_sigma > 0:
                from round7_common import smooth_model_depth
                init_model = smooth_model_depth(init_model, args.checkpoint_smooth_sigma, "reflect")
                transforms.append(("smooth_depth_gaussian_reflect", args.checkpoint_smooth_sigma))
            if args.reset_sw:
                init_model["sw"] = m0["sw"].copy()
                transforms.append(("reset_sw_to_uniform_m0", 0.20))
            init_meta = {
                "preset": "lowdim_then_full2d", "description": "1-N stage from uniform M0",
                "spec": {"source_provenance": source_prov, "transforms": transforms},
                "transforms": transforms,
                "initial_model_sha256": model_sha(init_model),
                "source_model_sha256": model_sha(source_model),
                "uses_baseline_truth_smooth": False,
            }
            config["initial_model_sha256"] = init_meta["initial_model_sha256"]
            # config hash already validated; lowdim stage deterministic
        else:
            print(f"running lowdim stage {args.lowdim_solver} {args.lowdim_grid} "
                  f"iters={args.lowdim_iterations} fdom={args.lowdim_fdom}", flush=True)
            source_model, lowdim_info = run_lowdim_stage(args, wave, source, truth_base,
                                                         args.cache_dir)
            source_prov = {"path": str(out / "lowdim_model.npz"),
                           "sha256": sha256_file(out / "lowdim_model.npz"),
                           "model_sha256": model_sha(source_model),
                           "uniform_m0_provenance_check": True,
                           "source": "round7 lowdim stage from uniform M0",
                           "lowdim_summary": lowdim_info}
            init_model = {k: source_model[k].copy() for k in PCS_KEYS}
            transforms = []
            if args.checkpoint_smooth_sigma > 0:
                from round7_common import smooth_model_depth
                init_model = smooth_model_depth(init_model, args.checkpoint_smooth_sigma, "reflect")
                transforms.append(("smooth_depth_gaussian_reflect", args.checkpoint_smooth_sigma))
            if args.reset_sw:
                init_model["sw"] = m0["sw"].copy()
                transforms.append(("reset_sw_to_uniform_m0", 0.20))
            init_meta = {
                "preset": "lowdim_then_full2d",
                "description": f"lowdim {args.lowdim_solver} {args.lowdim_grid} "
                               f"{args.lowdim_iterations} iters fdom={args.lowdim_fdom}",
                "spec": {"source_provenance": source_prov, "transforms": transforms},
                "transforms": transforms,
                "initial_model_sha256": model_sha(init_model),
                "source_model_sha256": model_sha(source_model),
                "uses_baseline_truth_smooth": False,
            }
            config["initial_model_sha256"] = init_meta["initial_model_sha256"]
            meta["source_provenance"] = source_prov
            meta["initial_meta"] = init_meta
            meta["config"] = config
            meta["config_hash"] = config_hash(config)
            save_json(out / "run.json", meta)

    if init_model is None:
        raise RuntimeError("no source model resolved")
    source_metrics = model_metrics(init_model, truth_base, C_MAIN)
    models_path = out / "models.npz"
    if not models_path.exists():
        from round7_common import pcs_to_dv_coeff
        save_arrays(models_path, **{
            **{f"pcs_bl_{k}": truth_base[k] for k in PCS_KEYS},
            **{f"pcs_ml_{k}": truth_mon[k] for k in PCS_KEYS},
            **{f"dv_bl_{k}": pcs_to_dv_coeff(truth_base, C_MAIN)[k] for k in DV_KEYS},
            **{f"dv_ml_{k}": pcs_to_dv_coeff(truth_mon, C_MAIN)[k] for k in DV_KEYS},
            **{f"initial_pcs_{k}": init_model[k] for k in PCS_KEYS},
            **{f"uniform_pcs_{k}": m0[k] for k in PCS_KEYS},
            **{f"start_pcs_{k}": init_model[k] for k in PCS_KEYS},
        })
    source.Ricker(float(args.fdom))
    obs43, meta43 = get_observations7(wave, source, truth_base, args.fdom,
                                      args.duration, C_MAIN, args.cache_dir,
                                      verify=True)
    cutoffs = parse_float_list(args.cutoffs)
    summary_path = out / "summary.json"
    if summary_path.is_file():
        summary = load_json(summary_path)
    else:
        zero_eval = evaluate_unified(wave, init_model, obs43, cutoffs, C_MAIN,
                                     args.tikhonov_x)
        summary = {
            "label": args.label, "category": args.category,
            "config": config, "config_hash": config_hash(config),
            "initial_model": init_meta, "source_provenance": source_prov,
            "lowdim_stage": lowdim_info,
            "initial_metrics": source_metrics,
            "zero_iteration": {
                "label": args.label, "initial_model": init_meta,
                "metrics": source_metrics, "flat_metrics": flat_metrics(source_metrics),
                "unified_common_30hz": zero_eval,
            },
            "vp_mu_coeff_summary": {
                "forward": float(C_MAIN), "gradient": float(C_MAIN),
                "observation": float(C_MAIN), "evaluation": float(C_MAIN),
                "plot": float(C_MAIN),
                "labels": {"forward": "4/3", "observation": "4/3",
                           "evaluation": "4/3", "plot": "4/3"},
            },
            "observation_common_4_3": meta43,
            "observation_training": meta43,
            "extra_low_frequency_observations": bool(config["extra_low_frequency_observations"]),
            "bands": [], "complete": False,
        }
        save_json(summary_path, summary)

    bands_done = sorted(int(b["band"]) for b in summary.get("bands", []))
    current_model = {k: init_model[k].copy() for k in PCS_KEYS}
    if bands_done:
        last = bands_done[-1]
        bp = out / "pcs_staged" / f"band_{last:02d}.npz"
        if not bp.is_file():
            raise RuntimeError(f"missing band checkpoint {bp}")
        with np.load(bp) as z:
            current_model = {k: np.asarray(z[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}
        print(f"resume {args.label}: skip bands {bands_done}", flush=True)

    for bi, cutoff in enumerate(cutoffs, 1):
        if bi in bands_done:
            continue
        tband = perf_counter()
        obj = Round7Objective(wave, obs43, cutoff, coeff=C_MAIN, xi=args.xi,
                              beta=args.beta, tikhonov_x=args.tikhonov_x,
                              trace_weight_mode="raw")
        y = obj.pack(current_model)
        nf0, na0 = obj.nf, obj.na
        y, h = solve_lbfgs7(obj, y, args.iterations, active_keys=None,
                            time_prefix=f"{args.label} b{bi}")
        new_model = obj.unpack(y)
        end_loss, end_det = obj.loss_value(y)
        stage_metrics = model_metrics(new_model, truth_base, C_MAIN)
        row = {
            "band": bi, "cutoff_Hz": float(cutoff), "grid": "100x100",
            "active": "all", "iterations": int(h["nit"]),
            "evaluations_nfev": int(h["nfev"]), "status": int(h["status"]),
            "message": h["message"],
            "objective_initial": h["objective_initial"],
            "objective_final": float(end_loss),
            "data_final": float(end_det["data"]),
            "penalty_final": float(end_det["penalty"]),
            "forward": int(obj.nf - nf0), "adjoint": int(obj.na - na0),
            "seconds": float(perf_counter() - tband),
            "metrics_summary": stage_metrics["summary"],
            "blocks": [{
                "block": 1, "active": "all", "iterations_budget": int(args.iterations),
                "iterations_nit": h["nit"], "evaluations_nfev": h["nfev"],
                "status": h["status"], "message": h["message"],
                "objective_initial": h["objective_initial"],
                "objective_final": h["objective_final"],
                "data_final": h["data_final"], "penalty_final": h["penalty_final"],
                "forward": int(obj.nf - nf0), "adjoint": int(obj.na - na0),
                "iterations_logged": h["iterations_logged"], "seconds": h["seconds"],
            }],
        }
        save_json(out / "pcs_staged" / f"band_{bi:02d}_history.json", h)
        save_arrays(out / "pcs_staged" / f"band_{bi:02d}.npz",
                    **{f"bl_{k}": new_model[k] for k in PCS_KEYS})
        summary["bands"].append(row)
        summary["bands"].sort(key=lambda b: int(b["band"]))
        save_json(summary_path, summary)
        print(f"{args.label} band {bi} cutoff={cutoff:g} J={end_loss:.6e} "
              f"sw_mid={stage_metrics['summary']['sw_middle_rmse']:.4f} "
              f"sw_deep={stage_metrics['summary']['sw_deep_rmse']:.4f} "
              f"{row['seconds']:.1f}s", flush=True)
        current_model = new_model

    final_metrics = model_metrics(current_model, truth_base, C_MAIN)
    cmp_rows = compare_init_final(init_model, current_model, truth_base)
    eval_start = evaluate_unified(wave, init_model, obs43, cutoffs, C_MAIN,
                                  args.tikhonov_x)
    eval_final = evaluate_unified(wave, current_model, obs43, cutoffs, C_MAIN,
                                  args.tikhonov_x)
    rel = []
    for a, b in zip(eval_start["bands"], eval_final["bands"]):
        rel.append({
            "cutoff_Hz": a["cutoff_Hz"], "start_unified": a["unified"],
            "final_unified": b["unified"], "start_data": a["data"],
            "final_data": b["data"],
            "ratio_final_start": b["unified"] / a["unified"] if a["unified"] else None,
            "relative_reduction": ((a["unified"] - b["unified"]) / a["unified"]
                                   if a["unified"] else None),
        })
    summary.update({
        "metrics": final_metrics, "final_metrics": final_metrics,
        "flat_metrics": flat_metrics(final_metrics),
        "step0_vs_final": cmp_rows,
        "source_provenance": source_prov,
        "lowdim_stage": lowdim_info,
        "unified_common_30hz": {
            "start": eval_start, "final": eval_final, "bands": rel,
            "sum_unified_start": eval_start["sum_unified"],
            "sum_unified_final": eval_final["sum_unified"],
            "sum_data_start": eval_start["sum_data"],
            "sum_data_final": eval_final["sum_data"],
            "sum_ratio_final_start": eval_final["sum_unified"] / eval_start["sum_unified"]
            if eval_start["sum_unified"] else None,
            "sum_relative_reduction": (eval_start["sum_unified"] - eval_final["sum_unified"]) /
            eval_start["sum_unified"] if eval_start["sum_unified"] else None,
        },
        "elapsed_s": float(perf_counter() - t0), "complete": True,
    })
    save_arrays(out / "pcs_staged" / "final.npz",
                **{f"bl_{k}": current_model[k] for k in PCS_KEYS})
    save_arrays(out / "pcs_baseline" / "final.npz",
                **{f"bl_{k}": current_model[k] for k in PCS_KEYS})
    save_json(out / "metrics.json", final_metrics)
    save_csv(out / "step0_vs_final.csv", cmp_rows)
    if args.plot:
        extra = write_matrix_run_outputs(
            out, current_model, truth_base, init_model, C_MAIN, C_MAIN,
            C_MAIN, C_MAIN, extra_summary=summary, plot=True)
        summary.update(extra)
    save_json(summary_path, summary)
    meta = load_json(out / "run.json")
    meta.update({"elapsed_s": float(perf_counter() - t0),
                 "source_provenance": source_prov, "initial_meta": init_meta,
                 "lowdim_stage": lowdim_info})
    save_json(out / "run.json", meta)
    print(f"done {args.label} sw_mid={final_metrics['summary']['sw_middle_rmse']:.4f} "
          f"sw_deep={final_metrics['summary']['sw_deep_rmse']:.4f} "
          f"elapsed={perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
