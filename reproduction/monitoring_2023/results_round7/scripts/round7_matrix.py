#!/usr/bin/env python3
"""Round 7 full 2-D Layered PCS inversion runner.

One case per directory: explicit initial-model preset, explicit forward/adjoint
vp_mu_coeff, observation vp_mu_coeff, unified common 4/3 evaluation, stage
checkpoints and resumable bands.  Truth is used only for synthesized
observations, explicitly labelled smoothed/truth-assisted initial models and
post-hoc metrics.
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

from case import DV_KEYS, PCS_KEYS, PCS_LIMITS, save_arrays  # noqa: E402
from round5_common import build_wave  # noqa: E402
from round7_common import (C_LEGACY, C_MAIN, CUTOFFS_DEFAULT, Round7Objective,  # noqa: E402
                           coeff_label, compare_init_final, completed_run,
                           config_hash, evaluate_unified, flat_metrics,
                           get_observations7, init_run_metadata, load_json,
                           model_metrics, model_sha, parse_float_list, parse_shot_list,
                           resolve_initial_spec, rms, save_arrays as save_arrays7,
                           save_csv, save_json, solve_lbfgs7, truth_models,
                           validate_or_resume)


def parse_coeff(value):
    if value is None:
        return C_MAIN
    s = str(value).strip()
    if s in ("4/3", "4.0/3.0", "1.3333333333333333"):
        return C_MAIN
    if s in ("0.75", ".75", "3/4"):
        return C_LEGACY
    return float(s)


def build_init_spec(args):
    if args.init_spec:
        spec = json.loads(args.init_spec)
        return spec
    spec = {"preset": args.preset}
    if args.sigma is not None:
        spec["sigma"] = float(args.sigma)
    if args.smooth_mode is not None:
        spec["smooth_mode"] = args.smooth_mode
    if args.alpha is not None:
        spec["alpha"] = float(args.alpha)
    if args.const_sw is not None:
        spec["const_sw"] = args.const_sw if args.const_sw == "mean" else float(args.const_sw)
    if args.trend_scale is not None:
        spec["trend_scale"] = float(args.trend_scale)
    if args.trend_phicc_only:
        spec["trend_phicc_only"] = True
    if args.shift is not None:
        spec["shift"] = int(args.shift)
    if args.amp_scale is not None:
        spec["amp_scale"] = float(args.amp_scale)
    if args.extra_sigma is not None:
        spec["extra_sigma"] = float(args.extra_sigma)
    if args.pert_amp is not None:
        spec["pert_amp"] = float(args.pert_amp)
    if args.ky is not None:
        spec["ky"] = float(args.ky)
    if args.kx is not None:
        spec["kx"] = float(args.kx)
    return spec


def parse_blocks(args):
    if args.blocks:
        blocks = json.loads(args.blocks)
    elif args.mode == "joint":
        blocks = [["all", int(args.iterations)]]
    elif args.mode == "freeze_phicc":
        blocks = [["sw", int(args.iterations)]]
    elif args.mode == "freeze_sw":
        blocks = [["phi_cc", int(args.iterations)]]
    else:
        raise ValueError("provide --blocks for non-joinfree solver modes")
    out = []
    for item in blocks:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"invalid block spec {item}")
        active, nit = item
        if isinstance(active, (list, tuple)):
            active = [str(x) for x in active]
            for k in active:
                if k not in PCS_KEYS:
                    raise ValueError(f"invalid active key {k}")
            active = ",".join(active)
        else:
            active = str(active)
            if active not in ("all", "phi_cc", "phi", "cc", "sw"):
                raise ValueError(f"invalid active token {active}")
        nit = int(nit)
        if nit < 0:
            raise ValueError("negative iterations in block")
        if nit > 0:
            out.append([active, nit])
    if not out:
        raise ValueError("empty block schedule")
    return out


def run_config(args, init_meta, blocks, cutoffs, inv_coeff, obs_coeff):
    return {
        "mode": "round7_matrix_full2d",
        "label": args.label,
        "category": args.category,
        "initial_spec": init_meta["spec"],
        "initial_description": init_meta["description"],
        "initial_model_sha256": init_meta["initial_model_sha256"],
        "initial_uses_baseline_truth_smooth": init_meta["uses_baseline_truth_smooth"],
        "known_interfaces": False,
        "vp_mu_coeff_inversion_forward": float(inv_coeff),
        "vp_mu_coeff_inversion_gradient": float(inv_coeff),
        "vp_mu_coeff_observation": float(obs_coeff),
        "vp_mu_coeff_evaluation": float(C_MAIN),
        "vp_mu_coeff_plot": float(C_MAIN),
        "cutoffs_Hz": [float(x) for x in cutoffs],
        "fdom_Hz": float(args.fdom),
        "duration_s": float(args.duration),
        "iterations_per_block": blocks,
        "solver_mode": args.mode,
        "xi": float(args.xi), "beta": float(args.beta),
        "tikhonov_x": float(args.tikhonov_x),
        "trace_weight_mode": args.trace_weight_mode,
        "holdout_shots": parse_shot_list(args.holdout_shots),
        "grid": "100x100",
        "truth_usage": "observations, explicitly labelled initial smooth/truth diagnostic, posthoc metrics only",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--category", default="uncategorized")
    ap.add_argument("--device", default="0:0")
    ap.add_argument("--preset", default="M0")
    ap.add_argument("--init-spec", default=None, help="JSON dict initial spec")
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--smooth-mode", default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--const-sw", default=None)
    ap.add_argument("--trend-scale", type=float, default=None)
    ap.add_argument("--trend-phicc-only", action="store_true")
    ap.add_argument("--shift", type=int, default=None)
    ap.add_argument("--amp-scale", type=float, default=None)
    ap.add_argument("--extra-sigma", type=float, default=None)
    ap.add_argument("--pert-amp", type=float, default=None)
    ap.add_argument("--ky", type=float, default=None)
    ap.add_argument("--kx", type=float, default=None)
    ap.add_argument("--inv-coeff", default="4/3")
    ap.add_argument("--obs-coeff", default="4/3")
    ap.add_argument("--fdom", type=float, default=30.0)
    ap.add_argument("--duration", type=float, default=0.8)
    ap.add_argument("--cutoffs", default=",".join(str(x) for x in CUTOFFS_DEFAULT))
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--mode", choices=["joint", "blocks", "freeze_phicc", "freeze_sw"], default="joint")
    ap.add_argument("--blocks", default=None)
    ap.add_argument("--trace-weight-mode", choices=["raw", "equal3", "surface_wells"],
                    default="raw")
    ap.add_argument("--holdout-shots", default="")
    ap.add_argument("--xi", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tikhonov-x", type=float, default=0.01)
    ap.add_argument("--cache-dir", type=Path,
                    default=REPO / "runs" / "round7" / "cache")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    t0 = perf_counter()
    if not args.label:
        args.label = args.out.name
    inv_coeff = parse_coeff(args.inv_coeff)
    obs_coeff = parse_coeff(args.obs_coeff)
    cutoffs = parse_float_list(args.cutoffs)
    heldout = parse_shot_list(args.holdout_shots)
    blocks = parse_blocks(args)
    spec = build_init_spec(args)
    _, initial_model, init_meta = resolve_initial_spec(spec)
    config = run_config(args, init_meta, blocks, cutoffs, inv_coeff, obs_coeff)
    out = args.out.resolve()
    prev_meta, is_resume = validate_or_resume(out, config, args.resume)
    if is_resume and completed_run(out):
        print(f"already complete {out}", flush=True)
        return
    truth_base, truth_mon, m0 = truth_models()
    (out / "pcs_staged").mkdir(parents=True, exist_ok=True)
    (out / "pcs_baseline").mkdir(parents=True, exist_ok=True)
    wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
        build_wave(args.device, fdom=args.fdom, duration=args.duration)
    meta = init_run_metadata(out, config, Path(__file__), wave, args.device)
    meta["initial_meta"] = init_meta
    meta["initial_model_sha256"] = init_meta["initial_model_sha256"]
    save_json(out / "run.json", meta)

    # observations: common 4/3 (evaluation) and training branch coefficient
    source.Ricker(float(args.fdom))
    obs43, meta43 = get_observations7(wave, source, truth_base, args.fdom,
                                      args.duration, C_MAIN, args.cache_dir,
                                      verify=True)
    obs_train = obs43
    meta_train = meta43
    if abs(obs_coeff - C_MAIN) > 1e-12:
        source.Ricker(float(args.fdom))
        obs_train, meta_train = get_observations7(
            wave, source, truth_base, args.fdom, args.duration, obs_coeff,
            args.cache_dir, verify=True)

    models_path = out / "models.npz"
    if not models_path.exists():
        save_arrays(models_path, **{
            **{f"pcs_bl_{k}": truth_base[k] for k in PCS_KEYS},
            **{f"pcs_ml_{k}": truth_mon[k] for k in PCS_KEYS},
            **{f"dv_bl_{k}": __import__("round7_common").pcs_to_dv_coeff(truth_base, C_MAIN)[k]
               for k in DV_KEYS},
            **{f"dv_ml_{k}": __import__("round7_common").pcs_to_dv_coeff(truth_mon, C_MAIN)[k]
               for k in DV_KEYS},
            **{f"initial_pcs_{k}": initial_model[k] for k in PCS_KEYS},
            **{f"uniform_pcs_{k}": m0[k] for k in PCS_KEYS},
            **{f"start_pcs_{k}": initial_model[k] for k in PCS_KEYS},
        })

    summary_path = out / "summary.json"
    if summary_path.is_file():
        summary = load_json(summary_path)
    else:
        initial_metrics = model_metrics(initial_model, truth_base, C_MAIN)
        zero_eval = evaluate_unified(wave, initial_model, obs43, cutoffs, C_MAIN,
                                     args.tikhonov_x)
        summary = {
            "label": args.label, "category": args.category,
            "config": config, "config_hash": config_hash(config),
            "initial_model": init_meta,
            "initial_metrics": initial_metrics,
            "zero_iteration": {
                "label": args.label,
                "initial_model": init_meta,
                "metrics": initial_metrics,
                "flat_metrics": flat_metrics(initial_metrics),
                "unified_common_30hz": zero_eval,
                "note": "step-0 estimate before any iteration; truth posthoc only",
            },
            "vp_mu_coeff_summary": {
                "forward": float(inv_coeff), "gradient": float(inv_coeff),
                "observation": float(obs_coeff), "evaluation": float(C_MAIN),
                "plot": float(C_MAIN),
                "labels": {"forward": coeff_label(inv_coeff),
                           "observation": coeff_label(obs_coeff),
                           "evaluation": "4/3", "plot": "4/3"},
            },
            "observation_common_4_3": meta43,
            "observation_training": meta_train,
            "bands": [],
            "complete": False,
        }
        save_json(summary_path, summary)
    # on resume, bands may exist; rebuild current model from last completed band
    bands_done = sorted(int(b["band"]) for b in summary.get("bands", []))
    current_model = {k: initial_model[k].copy() for k in PCS_KEYS}
    if bands_done:
        last = bands_done[-1]
        bp = out / "pcs_staged" / f"band_{last:02d}.npz"
        if not bp.is_file():
            raise RuntimeError(f"missing band checkpoint {bp} on resume")
        with np.load(bp) as z:
            current_model = {k: np.asarray(z[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}
        print(f"resume {args.label}: skip bands {bands_done}", flush=True)
    for k in PCS_KEYS:
        if not np.isfinite(current_model[k]).all():
            raise ValueError("nonfinite current model")

    for bi, cutoff in enumerate(cutoffs, 1):
        if bi in bands_done:
            continue
        tband = perf_counter()
        obj = Round7Objective(
            wave, obs_train, cutoff, coeff=inv_coeff, xi=args.xi, beta=args.beta,
            tikhonov_x=args.tikhonov_x, trace_weight_mode=args.trace_weight_mode,
            heldout_shots=heldout)
        y = obj.pack(current_model)
        nf0, na0 = obj.nf, obj.na
        sub_rows = []
        stage_initial = None
        for si, (active, nit) in enumerate(blocks, 1):
            nf_b, na_b = obj.nf, obj.na
            y, h = solve_lbfgs7(obj, y, nit, active_keys=active,
                                time_prefix=f"{args.label} b{bi} blk{si}")
            sub_rows.append({
                "block": si, "active": active, "iterations_budget": int(nit),
                "iterations_nit": h["nit"], "evaluations_nfev": h["nfev"],
                "status": h["status"], "message": h["message"],
                "objective_initial": h["objective_initial"],
                "objective_final": h["objective_final"],
                "objective_minimize": h["objective_minimize"],
                "data_final": h["data_final"], "penalty_final": h["penalty_final"],
                "forward": int(obj.nf - nf_b), "adjoint": int(obj.na - na_b),
                "iterations_logged": h["iterations_logged"],
                "seconds": h["seconds"],
            })
            hist_path = out / "pcs_staged" / f"band_{bi:02d}_block_{si:02d}_history.json"
            save_json(hist_path, h)
            if stage_initial is None:
                stage_initial = h["objective_initial"]
            print(f"{args.label} b{bi} {cutoff:g}Hz blk{si} {active} "
                  f"nit={h['nit']} nfev={h['nfev']} st={h['status']} "
                  f"J {h['objective_initial']:.5e}->{h['objective_final']:.5e} "
                  f"{h['seconds']:.1f}s", flush=True)
        new_model = obj.unpack(y)
        end_loss, end_det = obj.loss_value(y)
        stage_metrics = model_metrics(new_model, truth_base, C_MAIN)
        row = {
            "band": bi, "cutoff_Hz": float(cutoff),
            "grid": "100x100", "active": "blocks", "blocks": sub_rows,
            "iterations": int(sum(r["iterations_nit"] for r in sub_rows)),
            "evaluations_nfev": int(sum(r["evaluations_nfev"] for r in sub_rows)),
            "objective_initial": stage_initial,
            "objective_final": float(end_loss),
            "data_final": float(end_det["data"]),
            "penalty_final": float(end_det["penalty"]),
            "forward": int(obj.nf - nf0), "adjoint": int(obj.na - na0),
            "seconds": float(perf_counter() - tband),
            "metrics_summary": stage_metrics["summary"],
            "vp_mu_coeff_inversion": float(inv_coeff),
            "vp_mu_coeff_observation": float(obs_coeff),
            "trace_weight_meta": obj.trace_meta,
        }
        save_arrays(out / "pcs_staged" / f"band_{bi:02d}.npz",
                    **{f"bl_{k}": new_model[k] for k in PCS_KEYS})
        summary["bands"].append(row)
        summary["bands"].sort(key=lambda b: int(b["band"]))
        save_json(summary_path, summary)
        print(f"{args.label} band {bi} cutoff={cutoff:g} J={end_loss:.6e} "
              f"sw_mid={stage_metrics['summary']['sw_middle_rmse']:.4f} "
              f"sw_deep={stage_metrics['summary']['sw_deep_rmse']:.4f} "
              f"fwd={row['forward']} adj={row['adjoint']} "
              f"{row['seconds']:.1f}s", flush=True)
        current_model = new_model

    # final outputs / metrics / common 4-3 evaluation
    final_metrics = model_metrics(current_model, truth_base, C_MAIN)
    cmp_rows = compare_init_final(initial_model, current_model, truth_base)
    eval_start = evaluate_unified(wave, initial_model, obs43, cutoffs, C_MAIN,
                                  args.tikhonov_x)
    eval_final = evaluate_unified(wave, current_model, obs43, cutoffs, C_MAIN,
                                  args.tikhonov_x)
    rel_eval = []
    for a, b in zip(eval_start["bands"], eval_final["bands"]):
        rel_eval.append({
            "cutoff_Hz": a["cutoff_Hz"],
            "start_unified": a["unified"], "final_unified": b["unified"],
            "start_data": a["data"], "final_data": b["data"],
            "ratio_final_start": (b["unified"] / a["unified"]
                                  if a["unified"] else None),
            "relative_reduction": ((a["unified"] - b["unified"]) / a["unified"]
                                   if a["unified"] else None),
        })
    summary.update({
        "metrics": final_metrics,
        "final_metrics": final_metrics,
        "flat_metrics": flat_metrics(final_metrics),
        "step0_vs_final": cmp_rows,
        "unified_common_30hz": {
            "vp_mu_coeff_evaluation": float(C_MAIN),
            "observation_vp_mu_coeff": float(C_MAIN),
            "start": eval_start, "final": eval_final,
            "bands": rel_eval,
            "sum_unified_start": eval_start["sum_unified"],
            "sum_unified_final": eval_final["sum_unified"],
            "sum_data_start": eval_start["sum_data"],
            "sum_data_final": eval_final["sum_data"],
            "sum_ratio_final_start": (eval_final["sum_unified"] /
                                      eval_start["sum_unified"]
                                      if eval_start["sum_unified"] else None),
            "sum_relative_reduction": ((eval_start["sum_unified"] - eval_final["sum_unified"]) /
                                       eval_start["sum_unified"]
                                       if eval_start["sum_unified"] else None),
        },
        "training_objective_sum": {
            "start": float(sum(b["blocks"][0]["objective_initial"] for b in summary["bands"])),
            "final": float(sum(b["objective_final"] for b in summary["bands"])),
        },
        "elapsed_s": float(perf_counter() - t0),
        "complete": True,
    })
    if heldout:
        held_rows = []
        pred = __import__("invert").pressure(
            wave, __import__("round7_common").pcs_to_dv_coeff(current_model, C_MAIN))
        from invert import Lowpass
        nr_here = obs43.shape[1] // 7
        shot_ids = np.repeat(np.arange(7), nr_here)
        val_mask = np.isin(shot_ids, heldout)
        train_mask = ~val_mask
        if train_mask.shape[0] != obs43.shape[1]:
            raise ValueError("heldout trace mask size mismatch")
        for cutoff in cutoffs:
            lp = Lowpass(obs43.shape[0], cutoff)
            o = lp.apply(obs43).astype(np.float64)
            r = lp.apply(pred - obs43).astype(np.float64)
            Etr = float(np.sum(o[:, train_mask] ** 2))
            Eva = float(np.sum(o[:, val_mask] ** 2))
            held_rows.append({
                "cutoff_Hz": float(cutoff),
                "train_misfit_norm": float(0.5 * np.sum(r[:, train_mask] ** 2) /
                                           max(Etr, 1e-30)),
                "holdout_misfit_norm": float(0.5 * np.sum(r[:, val_mask] ** 2) /
                                             max(Eva, 1e-30)),
                "train_traces": int(train_mask.sum()),
                "holdout_traces": int(val_mask.sum()),
            })
        summary["leave_shot_evaluation"] = {
            "heldout_shots": heldout, "bands": held_rows,
            "note": "validation shots actually removed from optimization and normalization recomputed on training traces",
        }
    save_arrays(out / "pcs_staged" / "final.npz",
                **{f"bl_{k}": current_model[k] for k in PCS_KEYS})
    save_arrays(out / "pcs_baseline" / "final.npz",
                **{f"bl_{k}": current_model[k] for k in PCS_KEYS})
    save_json(out / "metrics.json", final_metrics)
    save_csv(out / "step0_vs_final.csv", cmp_rows)
    save_csv(out / "center_profile.csv", [
        {"param": k, "iz": int(iz), "z_m": float(iz * 10.0),
         "estimate": float(current_model[k][iz, 50]),
         "truth": float(truth_base[k][iz, 50]),
         "initial": float(initial_model[k][iz, 50]),
         "error": float(current_model[k][iz, 50] - truth_base[k][iz, 50])}
        for k in PCS_KEYS for iz in range(100)])
    if args.plot:
        from round7_common import write_matrix_run_outputs
        extra = write_matrix_run_outputs(
            out, current_model, truth_base, initial_model, inv_coeff, obs_coeff,
            C_MAIN, C_MAIN, extra_summary=summary, plot=True)
        # extra_summary already contains summary; save carefully
        summary.update(extra)
    save_json(summary_path, summary)
    meta["elapsed_s"] = float(perf_counter() - t0)
    meta.update({
        "initial_meta": init_meta,
        "observation_common_4_3": meta43,
        "observation_training": meta_train,
        "vp_mu_coeff_summary": summary["vp_mu_coeff_summary"],
    })
    save_json(out / "run.json", meta)
    print(f"done {args.label} sw_mid={final_metrics['summary']['sw_middle_rmse']:.4f} "
          f"sw_deep={final_metrics['summary']['sw_deep_rmse']:.4f} "
          f"elapsed={time_elapsed(t0):.1f}s", flush=True)


def time_elapsed(t0):
    return perf_counter() - t0


if __name__ == "__main__":
    main()
