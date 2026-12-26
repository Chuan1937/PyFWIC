#!/usr/bin/env python3
"""Round 4 runner: staged inversion, initial-model diagnostics and preconditioners.

One configuration per invocation.  All bands use the fixed 7-shot Layered
geometry and trial01 weights (xi=0.1, beta=1, tikhonov_x=0.01).
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import pyopencl as cl
import scipy
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(MON))
sys.path.insert(0, str(HERE))

from case import (DT, DV_KEYS, DV_LIMITS, DV_SCALE, FDOM, PCS_KEYS, PCS_LIMITS,
                  PCS_SCALE, check_pcs_derivative, layered_models, pcs_to_dv,
                  save_arrays, save_json)
from invert import pressure
from round4_common import (BandObjective, build_wave, make_initial,
                           prepare_band_preconditioner, unified_objective_value)

FREQUENCIES = {
    "A": [10, 20, 25, 35, 40, 55],
    "B": [5, 10, 20, 25, 35, 40, 55],
    "C": [3, 5, 8, 10, 15, 20, 25, 35, 40, 55],
    "D": [2, 3, 5, 8, 10, 15, 20, 25, 35, 40, 55],
}


def parse_stages(text):
    stages = []
    for token in text.split(";"):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"bad stage token {token!r}, expected active:maxiter")
        act_s, it_s = token.rsplit(":", 1)
        active_raw = [k.strip() for k in act_s.split(",") if k.strip()]
        active = [k for k in PCS_KEYS if k in active_raw]
        if not active or len(active) != len(set(active)):
            raise ValueError(f"invalid active list {act_s!r}")
        maxiter = int(it_s)
        if maxiter < 1:
            raise ValueError("maxiter must be positive")
        stages.append({"active": active, "maxiter": maxiter})
    if not stages:
        raise ValueError("at least one stage required")
    return stages


def parse_initial(text):
    if text == "m0":
        return "m0", 0.0
    if text == "truth_phi_cc_uniform_sw":
        return "truth_phi_cc_uniform_sw", 1.0
    if text.startswith("alpha:"):
        return "alpha", float(text.split(":", 1)[1])
    if text.startswith("bg_alpha:"):
        return "bg_alpha", float(text.split(":", 1)[1])
    raise ValueError(f"unknown --initial {text!r}")


def stop_reason(status):
    return {0: "convergence", 1: "max_iterations", 2: "line_search_abnormal"}.get(
        status, f"status_{status}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--device", default="0:1")
    ap.add_argument("--frequencies", default="A", help="A/B/C/D or comma list (Hz)")
    ap.add_argument("--stages", default="phi,cc,sw:10",
                    help="semicolon separated active:maxiter stages per band")
    ap.add_argument("--initial", default="m0",
                    help="m0 | alpha:X | bg_alpha:X | truth_phi_cc_uniform_sw")
    ap.add_argument("--preconditioner", default="original",
                    help="original | illum | paramscale | hessian | combos with +")
    ap.add_argument("--xi", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tikhonov-x", type=float, default=0.01)
    args = ap.parse_args()
    if abs(args.xi - 0.1) > 1e-15 or abs(args.beta - 1.0) > 1e-15:
        raise SystemExit("Round 4 uses fixed xi=0.1 and beta=1")

    if args.frequencies in FREQUENCIES:
        frequencies = FREQUENCIES[args.frequencies]
    else:
        vals = [float(v) for v in args.frequencies.split(",") if v.strip()]
        frequencies = [int(v) if v.is_integer() else v for v in vals]
    stages = parse_stages(args.stages)
    init_mode, init_value = parse_initial(args.initial)
    variant = args.preconditioner.lower()
    valid_terms = {"original", "illum", "paramscale", "hessian"}
    terms = [t for t in variant.split("+") if t]
    if not terms or any(t not in valid_terms for t in terms):
        raise ValueError(f"invalid preconditioner {args.preconditioner!r}")
    if "original" in terms and len(terms) > 1:
        raise ValueError("original cannot be combined with other preconditioners")
    need_hessian_kernel = "hessian" in terms or any("hessian" in t for t in terms)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "run.json"
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                            capture_output=True, text=True).stdout.strip()
    wave, pcs, elastic, uniform_pcs, parameters, sources, receivers, nr_surface, nr_well, source = build_wave(
        args.device, energy_balancing_kernel=need_hessian_kernel)
    shape = pcs[0]["phi"].shape
    truth_pcs = {k: np.asarray(pcs[0][k], dtype=np.float64) for k in PCS_KEYS}
    start_model = make_initial(truth_pcs, uniform_pcs, init_mode, init_value)
    config = {
        "case": "layered", "mode": "round4_pcs",
        "label": args.label,
        "start_initial": args.initial,
        "initial_mode": init_mode, "initial_value": init_value,
        "stages": stages,
        "frequencies_Hz": frequencies,
        "preconditioner": variant,
        "xi": args.xi, "beta": args.beta, "tikhonov_x": args.tikhonov_x,
        "reg_scope": "unified",
        "energy_balancing_kernel": bool(need_hessian_kernel),
        "checkpoint_percentage": 100,
        "forward": parameters,
        "shape_zx": list(shape),
        "sources_xz_m": sources.tolist(),
        "receivers_xz_m": receivers.tolist(),
        "dv_scale": list(DV_SCALE), "pcs_scale": list(PCS_SCALE),
        "dv_bounds": [list(b) for b in DV_LIMITS],
        "pcs_bounds": [list(b) for b in PCS_LIMITS],
        "n_well_receivers_per_side": int(nr_well),
    }
    derivative_check = check_pcs_derivative(uniform_pcs)
    if manifest_path.exists():
        raise ValueError("output directory already has run.json; choose an empty directory")
    if any(out.iterdir()):
        raise ValueError("output directory must be empty")
    save_json(manifest_path, {
        "commit": commit, "config": config,
        "device": {"index": args.device, "name": wave.queue.device.name,
                   "platform": wave.queue.device.platform.name,
                   "driver": wave.queue.device.driver_version,
                   "memory_bytes": wave.queue.device.global_mem_size},
        "versions": {"python": sys.version, "numpy": np.__version__,
                     "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                     "pyopencl": cl.VERSION_TEXT},
        "samples": {"nt": wave.nt_ext, "internal_nt": wave.nt,
                    "internal_dt_s": float(wave.dt)},
        "pcs_derivative_relative_error": derivative_check,
    })
    save_arrays(out / "models.npz", **{
        f"{prefix}_{key}": values
        for prefix, model in zip(("pcs_bl", "pcs_ml", "dv_bl", "dv_ml",
                                  "start_pcs", "uniform_pcs"),
                                 (*pcs, *elastic, start_model, uniform_pcs))
        for key, values in model.items()
    })
    obs = pressure(wave, elastic[0])
    save_arrays(out / "observations.npz", pressure_bl=obs, pressure_delta=obs,
                source_xz_m=sources, receiver_xz_m=receivers,
                time_s=DT * np.arange(wave.nt_ext))

    print(f"commit {commit} device {args.device}:{wave.queue.device.name} "
          f"label={args.label} initial={args.initial} stages={stages} "
          f"precond={variant} bands={frequencies}", flush=True)
    started = time.perf_counter()
    stage_dir = out / "pcs_staged"
    stage_dir.mkdir(parents=True, exist_ok=True)
    combined_history = (stage_dir / "history.csv").open("w", newline="", encoding="utf-8")
    combined_writer = csv.writer(combined_history)
    combined_writer.writerow(("band", "cutoff_Hz", "stage", "active", "evaluation",
                              "stage_evaluation", "objective", "data", "penalty",
                              "gradient_l2_u", "gradient_l2_y", "seconds"))
    combined_history.flush()
    summary_bands = []
    precond_stats = []
    current_model = {k: v.copy() for k, v in start_model.items()}

    for bi, cutoff in enumerate(frequencies, 1):
        band_started = perf_counter()
        band_start_model = {k: v.copy() for k, v in current_model.items()}
        D_map, pstats = prepare_band_preconditioner(
            "original" if variant == "original" else variant, wave,
            band_start_model, obs, cutoff, need_hessian_kernel)
        pstats["band"] = bi
        precond_stats.append(pstats)
        save_arrays(stage_dir / f"precond_band_{bi:02d}.npz",
                    **{f"D_{k}": np.asarray(D_map[k], dtype=np.float64) for k in PCS_KEYS})
        band_entries = []
        for si, stage in enumerate(stages, 1):
            active = stage["active"]
            maxiter = stage["maxiter"]
            objective = BandObjective(wave, obs, current_model, active, D_map, cutoff,
                                      tikhonov_x=args.tikhonov_x, reg_scope="unified")
            y0 = objective.pack(current_model)
            lb, ub = objective.bounds()
            bounds = list(zip(lb.tolist(), ub.tolist()))
            history_path = stage_dir / f"band_{bi:02d}_stage_{si:02d}.csv"
            history_file = history_path.open("w", newline="", encoding="utf-8")
            history_writer = csv.writer(history_file)
            history_writer.writerow(("evaluation", "objective", "data", "penalty",
                                     "gradient_l2_u", "gradient_l2_y", "seconds"))
            started_stage = perf_counter()
            evaluations = []
            last = {"gradient": None, "loss": None}

            def rejected_step():
                g_prev, f_prev = last["gradient"], last["loss"]
                if g_prev is None or f_prev is None:
                    value, gradient = 1e30, np.zeros_like(y0)
                else:
                    value, gradient = 100.0 * f_prev, g_prev.copy()
                details = {"data": value, "penalty": 0.0,
                           "grad_u_l2": float("inf"), "grad_y_l2": float("inf")}
                evaluations.append((value, details))
                history_writer.writerow((len(evaluations), value, value, 0.0,
                                         float("inf"), float("inf"),
                                         perf_counter() - started_stage))
                combined_writer.writerow((bi, cutoff, si, ",".join(active),
                                          len(evaluations), len(evaluations), value,
                                          value, 0.0, float("inf"), float("inf"),
                                          perf_counter() - started_stage))
                history_file.flush(); combined_history.flush()
                return value, gradient

            def objective_fn(y):
                try:
                    loss, grad_y, details = objective.evaluate(y)
                except FloatingPointError:
                    return rejected_step()
                if not np.isfinite(loss) or not np.isfinite(grad_y).all():
                    return rejected_step()
                evaluations.append((loss, details))
                history_writer.writerow((len(evaluations), loss, details["data"],
                                         details["penalty"], details["grad_u_l2"],
                                         details["grad_y_l2"],
                                         perf_counter() - started_stage))
                combined_writer.writerow((bi, cutoff, si, ",".join(active),
                                          len(evaluations), len(evaluations), loss,
                                          details["data"], details["penalty"],
                                          details["grad_u_l2"], details["grad_y_l2"],
                                          perf_counter() - started_stage))
                history_file.flush(); combined_history.flush()
                last["gradient"], last["loss"] = grad_y, loss
                return loss, grad_y

            result = minimize(objective_fn, y0, method="L-BFGS-B", jac=True,
                              bounds=bounds,
                              options={"maxiter": maxiter, "maxls": 20,
                                       "ftol": 1e-10, "gtol": 1e-9})
            history_file.close()
            new_model, _ = objective.unpack(result.x)
            update_vec = np.concatenate([
                ((new_model[k] - current_model[k]) / PCS_SCALE[PCS_KEYS.index(k)]).ravel()
                for k in active])
            update_l2 = float(np.linalg.norm(update_vec))
            unified_end, unified_data, unified_penalty = unified_objective_value(
                wave, obs, new_model, cutoff, args.tikhonov_x)
            stage_seconds = perf_counter() - started_stage
            obj_vals = [e[0] for e in evaluations]
            grad_u_vals = [e[1]["grad_u_l2"] for e in evaluations]
            grad_y_vals = [e[1]["grad_y_l2"] for e in evaluations]
            entry = {
                "band": bi, "cutoff_Hz": float(cutoff), "stage": si,
                "active": ",".join(active), "maxiter": int(maxiter),
                "iterations_nit": int(result.nit),
                "evaluations_nfev": int(result.nfev),
                "evaluations_logged": len(evaluations),
                "status": int(result.status),
                "stop_reason": stop_reason(int(result.status)),
                "message": str(result.message),
                "seconds": float(stage_seconds),
                "objective_initial": float(obj_vals[0]) if obj_vals else None,
                "objective_final": float(result.fun),
                "data_final": float(evaluations[-1][1]["data"]) if evaluations else None,
                "penalty_final": float(evaluations[-1][1]["penalty"]) if evaluations else None,
                "unified_objective_end": unified_end,
                "unified_data_end": unified_data,
                "unified_penalty_end": unified_penalty,
                "gradient_l2_u_initial": float(grad_u_vals[0]) if grad_u_vals else None,
                "gradient_l2_u_final": float(grad_u_vals[-1]) if grad_u_vals else None,
                "gradient_l2_y_initial": float(grad_y_vals[0]) if grad_y_vals else None,
                "gradient_l2_y_final": float(grad_y_vals[-1]) if grad_y_vals else None,
                "update_l2": update_l2,
            }
            band_entries.append(entry)
            save_arrays(stage_dir / f"band_{bi:02d}_stage_{si:02d}.npz", **{
                **{f"bl_{k}": new_model[k] for k in PCS_KEYS},
                "cutoff": np.array(cutoff),
                "band": np.array(bi), "stage": np.array(si),
                "iterations": np.array(int(result.nit)),
                "evaluations": np.array(int(result.nfev)),
                "status": np.array(int(result.status)),
                "objective_final": np.array(float(result.fun)),
                "unified_objective_end": np.array(unified_end),
                "unified_data_end": np.array(unified_data),
                "unified_penalty_end": np.array(unified_penalty),
                "update_l2": np.array(update_l2),
            })
            print(f"{args.label} b{bi} {cutoff:g}Hz s{si} [{','.join(active)}] "
                  f"nit={result.nit} nfev={result.nfev} status={result.status} "
                  f"J={result.fun:.4e} U={unified_end:.4e} upd={update_l2:.3e} "
                  f"{stage_seconds:.1f}s", flush=True)
            current_model = new_model
        save_arrays(stage_dir / f"band_{bi:02d}.npz", **{
            **{f"bl_{k}": current_model[k] for k in PCS_KEYS},
            "cutoff": np.array(cutoff), "band": np.array(bi),
            "unified_objective_end": np.array(band_entries[-1]["unified_objective_end"]),
            "unified_data_end": np.array(band_entries[-1]["unified_data_end"]),
            "unified_penalty_end": np.array(band_entries[-1]["unified_penalty_end"]),
        })
        summary_bands.append({"band": bi, "cutoff_Hz": float(cutoff),
                              "band_seconds": float(perf_counter() - band_started),
                              "stages": band_entries})
    combined_history.close()
    save_arrays(stage_dir / "final.npz",
                **{f"bl_{k}": current_model[k] for k in PCS_KEYS})
    elapsed = time.perf_counter() - started
    summary = {
        "commit": commit, "label": args.label, "initial": args.initial,
        "stages": stages, "frequencies_Hz": frequencies,
        "preconditioner": variant, "elapsed_s": elapsed,
        "bands": summary_bands, "preconditioner_stats": precond_stats,
    }
    save_json(out / "summary.json", summary)
    save_json(out / "preconditioner_stats.json", precond_stats)
    print(f"完成 {out} 用时 {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
