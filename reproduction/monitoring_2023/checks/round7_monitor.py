#!/usr/bin/env python3
"""Round 7 Layered Fig. 6-8 time-lapse monitoring experiment.

Given a validated unknown-interface baseline estimate (from A, C or E), use
the monitoring-period synthetic observations from the fixed monitor truth.
Compare:
  * frozen_phi_cc: 2-D Sw update only (phi/C frozen at baseline estimate)
  * joint: 2-D joint PCS update
  * dd_frozen_phi_cc / dd_joint: double-difference data objective
The true reservoir mask is never used in inversion, weighting, windows or
regularization; it is used only for post-hoc scores and figures.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import DH, DV_KEYS, PCS_KEYS, pcs_to_dv, save_arrays  # noqa: E402
from invert import pressure  # noqa: E402
from round5_common import build_wave, sha256_file  # noqa: E402
from round7_common import (C_MAIN, CUTOFFS_DEFAULT, Round7Objective, coeff_label,  # noqa: E402
                           completed_run, config_hash, evaluate_unified,
                           get_observations7, init_run_metadata, load_json,
                           model_metrics, model_sha, parse_float_list, parse_shot_list,
                           save_csv, save_json, solve_lbfgs7, truth_models,
                           validate_or_resume)
from round7_common import pcs_to_dv_coeff


def plot_maps(path, columns, params, extent, title, units, symmetric=True):
    """columns: list of (label, delta_dict). params: list of dict key/array keys."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nrow, ncol = len(params), len(columns)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.6 * nrow + .5),
                             squeeze=False, layout="constrained")
    audit = {}
    for r, key in enumerate(params):
        truth_arr = np.asarray(columns[0][1][key], dtype=np.float64)
        if symmetric:
            vmax = float(np.max(np.abs(truth_arr)))
            vmax = max(vmax, 1e-12)
            lo, hi = -vmax, vmax
            cmap = "RdBu_r"
        else:
            stack = np.stack([np.asarray(c[1][key], dtype=np.float64) for c in columns])
            lo, hi = float(stack.min()), float(stack.max())
            if hi <= lo:
                hi = lo + 1e-12
            cmap = "viridis"
        for c, (label, d) in enumerate(columns):
            arr = np.asarray(d[key], dtype=np.float64)
            ax = axes[r, c]
            im = ax.imshow(arr, extent=extent, cmap=cmap, aspect="auto",
                           interpolation="nearest", vmin=lo, vmax=hi)
            unit = units.get(key, "")
            ax.set_title(f"{label}\nΔ{key}" + (f" ({unit})" if unit else ""), fontsize=8.5)
            if r == len(params) - 1:
                ax.set_xlabel("X (km)")
            if c == 0:
                ax.set_ylabel("Z (km)")
            audit[f"{path.stem}_r{r}_c{c}_{key}"] = {
                "param": key, "column": label,
                "actual_min": float(arr.min()), "actual_max": float(arr.max()),
                "limit_lo": float(lo), "limit_hi": float(hi),
                "clipped_fraction": float(np.mean((arr < lo - 1e-12) | (arr > hi + 1e-12))),
            }
            cb = fig.colorbar(im, ax=ax, shrink=.78)
            cb.ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=10)
    fig.savefig(path.with_suffix(".png"), dpi=170)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return audit


def plot_profiles(path, profiles, title):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(profiles.keys())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    axes = axes.ravel()
    colors = {"True": "k", "frozen_phi_cc": "C1", "joint": "C0",
              "dd_frozen_phi_cc": "C2", "dd_joint": "C4"}
    for ax, key in zip(axes, keys):
        p = profiles[key]
        for label, vals in p["series"].items():
            ax.plot(vals, p["depth_m"], label=label,
                    color=colors.get(label), lw=1.5,
                    ls="-" if label == "True" else ("--" if "dd" in label else "-."))
        ax.invert_yaxis()
        ax.grid(alpha=.3)
        ax.set_title(f"Δ{key} at x=0.50 km")
        ax.set_xlabel(f"Δ{key}")
        ax.set_ylabel("Depth (m)")
        ax.legend(fontsize=7)
    fig.suptitle(title, fontsize=11)
    fig.savefig(path.with_suffix(".png"), dpi=170)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def anomaly_stats(delta, truth_delta, reservoir, threshold_frac=0.5):
    """Peak, location, half-max area, centroid and outside artifacts."""
    d = np.asarray(delta, dtype=np.float64)
    t = np.asarray(truth_delta, dtype=np.float64)
    peak_val = float(t[np.unravel_index(np.argmax(np.abs(t)), t.shape)])
    t_peak = float(np.max(np.abs(t)))
    # For positive monitor anomaly focus on signed max; abs works for either sign.
    est_abs = np.abs(d)
    est_peak = float(est_abs.max())
    loc = np.unravel_index(int(np.argmax(est_abs)), d.shape)
    t_loc = np.unravel_index(int(np.argmax(np.abs(t))), t.shape)
    area_t = int(np.sum(np.abs(t) >= threshold_frac * max(t_peak, 1e-30)))
    area_e = int(np.sum(est_abs >= threshold_frac * max(est_peak, 1e-30)))
    # Centroid weighted by absolute change inside whole grid
    z = np.arange(100)[:, None]
    x = np.arange(100)[None, :]
    sw = float(est_abs.sum())
    if sw > 0:
        cz = float((z * est_abs).sum() / sw)
        cx = float((x * est_abs).sum() / sw)
    else:
        cz = cx = None
    tw = float(np.abs(t).sum())
    tcz = float((z * np.abs(t)).sum() / tw) if tw > 0 else None
    tcx = float((x * np.abs(t)).sum() / tw) if tw > 0 else None
    return {
        "truth_peak_abs": float(t_peak), "truth_peak_signed": peak_val,
        "truth_peak_row": int(t_loc[0]), "truth_peak_col": int(t_loc[1]),
        "estimate_peak_abs": float(est_peak),
        "estimate_peak_signed": float(d[loc]),
        "estimate_peak_row": int(loc[0]), "estimate_peak_col": int(loc[1]),
        "peak_position_error_cells": float(np.hypot(loc[0] - t_loc[0], loc[1] - t_loc[1])),
        "peak_value_error": float(d[loc] - t[t_loc]),
        "truth_half_max_area_cells": area_t,
        "estimate_half_max_area_cells": area_e,
        "area_ratio_estimate_over_truth": float(area_e / max(area_t, 1)),
        "estimate_centroid_zx_cells": [cz, cx],
        "truth_centroid_zx_cells": [tcz, tcx],
        "outside_reservoir_max_abs": float(np.max(np.abs(d[~reservoir]))),
        "outside_reservoir_rms": float(np.sqrt(np.mean(d[~reservoir] ** 2))),
        "reservoir_peak_abs": float(np.max(np.abs(d[reservoir]))),
        "center_peak_abs": float(np.max(np.abs(d[:, 50]))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--baseline-checkpoint", type=Path, required=True)
    ap.add_argument("--baseline-label", default="baseline")
    ap.add_argument("--category", default="time_lapse_monitor")
    ap.add_argument("--device", default="0:0")
    ap.add_argument("--variants", default="frozen_phi_cc,joint,dd_frozen_phi_cc")
    ap.add_argument("--fdom", type=float, default=30.0)
    ap.add_argument("--duration", type=float, default=0.8)
    ap.add_argument("--cutoffs", default=",".join(str(x) for x in CUTOFFS_DEFAULT))
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--xi", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tikhonov-x", type=float, default=0.01)
    ap.add_argument("--cache-dir", type=Path,
                    default=REPO / "runs" / "round7" / "cache")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    out = args.out.resolve()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    allowed = {"frozen_phi_cc", "joint", "dd_frozen_phi_cc", "dd_joint"}
    for v in variants:
        if v not in allowed:
            raise ValueError(f"unknown monitor variant {v}")
    cutoffs = parse_float_list(args.cutoffs)
    config = {
        "mode": "round7_monitor", "label": out.name, "category": args.category,
        "baseline_checkpoint": str(args.baseline_checkpoint),
        "baseline_label": args.baseline_label,
        "variants": variants, "cutoffs_Hz": cutoffs,
        "fdom_Hz": float(args.fdom), "duration_s": float(args.duration),
        "iterations": int(args.iterations),
        "xi": float(args.xi), "beta": float(args.beta),
        "tikhonov_x": float(args.tikhonov_x),
        "vp_mu_coeff_inversion_forward": float(C_MAIN),
        "vp_mu_coeff_inversion_gradient": float(C_MAIN),
        "vp_mu_coeff_observation": float(C_MAIN),
        "vp_mu_coeff_evaluation": float(C_MAIN),
        "vp_mu_coeff_plot": float(C_MAIN),
        "known_interfaces": False,
        "monitor_truth_uses_true_reservoir_mask": True,
        "note": "true reservoir mask only for synthetic monitor truth and posthoc metrics/figures",
    }
    prev, is_resume = validate_or_resume(out, config, args.resume)
    if is_resume and (out / "summary.json").is_file() and \
            load_json(out / "summary.json").get("complete") and \
            (out / "monitor_summary.json").is_file():
        print(f"already complete {out}", flush=True)
        return
    t0 = perf_counter()
    truth_base, truth_mon, m0 = truth_models()
    wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
        build_wave(args.device, fdom=args.fdom, duration=args.duration)
    meta = init_run_metadata(out, config, Path(__file__), wave, args.device)
    from round6_core import load_model_checkpoint
    baseline_est, prov = load_model_checkpoint(
        args.baseline_checkpoint, expected_shape=(100, 100), allow_known=False)
    prov["sha256_rechecked"] = sha256_file(args.baseline_checkpoint)
    prov["model_sha256"] = model_sha(baseline_est)
    base_metrics = model_metrics(baseline_est, truth_base, C_MAIN)
    source.Ricker(float(args.fdom))
    obs_base, meta_base = get_observations7(wave, source, truth_base, args.fdom,
                                            args.duration, C_MAIN, args.cache_dir,
                                            verify=True)
    obs_mon, meta_mon = get_observations7(wave, source, truth_mon, args.fdom,
                                          args.duration, C_MAIN, args.cache_dir,
                                          verify=True)
    obs_diff = (np.asarray(obs_mon, dtype=np.float32) -
                np.asarray(obs_base, dtype=np.float32)).astype(np.float32)
    pred_base = pressure(wave, pcs_to_dv_coeff(baseline_est, C_MAIN)).copy()
    save_arrays(out / "models.npz", **{
        **{f"pcs_bl_{k}": truth_base[k] for k in PCS_KEYS},
        **{f"pcs_ml_{k}": truth_mon[k] for k in PCS_KEYS},
        **{f"dv_bl_{k}": pcs_to_dv_coeff(truth_base, C_MAIN)[k] for k in DV_KEYS},
        **{f"dv_ml_{k}": pcs_to_dv_coeff(truth_mon, C_MAIN)[k] for k in DV_KEYS},
        **{f"baseline_est_{k}": baseline_est[k] for k in PCS_KEYS},
    })
    # posthoc truth mask
    zz, xx = np.ogrid[:100, :100]
    reservoir = (zz >= 37) & ((zz - 37) ** 2 + (xx - 50) ** 2 < 8 ** 2)
    true_delta_pcs = {k: truth_mon[k] - truth_base[k] for k in PCS_KEYS}
    true_delta_dv = {k: pcs_to_dv_coeff(truth_mon, C_MAIN)[k] -
                        pcs_to_dv_coeff(truth_base, C_MAIN)[k] for k in DV_KEYS}
    dv_base_est = pcs_to_dv_coeff(baseline_est, C_MAIN)

    results = {}
    for variant in variants:
        tv = perf_counter()
        model = {k: baseline_est[k].copy() for k in PCS_KEYS}
        is_dd = variant.startswith("dd_")
        active = ["sw"] if "frozen_phi_cc" in variant else None
        rows = []
        for si, cutoff in enumerate(cutoffs, 1):
            if is_dd:
                obj = Round7Objective(
                    wave, obs_diff, cutoff, coeff=C_MAIN, xi=args.xi, beta=args.beta,
                    tikhonov_x=args.tikhonov_x, trace_weight_mode="raw",
                    pred_offset=pred_base, obs_diff=obs_diff)
            else:
                obj = Round7Objective(
                    wave, obs_mon, cutoff, coeff=C_MAIN, xi=args.xi, beta=args.beta,
                    tikhonov_x=args.tikhonov_x, trace_weight_mode="raw")
            y = obj.pack(model)
            nf0, na0 = obj.nf, obj.na
            s0 = perf_counter()
            y, h = solve_lbfgs7(obj, y, args.iterations, active_keys=active,
                                time_prefix=f"{args.baseline_label}/{variant} b{si}")
            model = obj.unpack(y)
            loss_end, det_end = obj.loss_value(y)
            mm = model_metrics(model, truth_mon, C_MAIN)
            rows.append({
                "stage": si, "cutoff_Hz": float(cutoff),
                "iterations": int(h["nit"]), "evaluations_nfev": int(h["nfev"]),
                "status": int(h["status"]), "message": h["message"],
                "objective_initial": h["objective_initial"],
                "objective_final": float(loss_end),
                "data_final": det_end["data"], "penalty_final": det_end["penalty"],
                "forward": int(obj.nf - nf0), "adjoint": int(obj.na - na0),
                "seconds": float(perf_counter() - s0),
                "metrics_vs_monitor_truth_summary": mm["summary"],
            })
            print(f"{args.baseline_label}/{variant} stage {si}/{len(cutoffs)} "
                  f"cutoff={cutoff:g} J={loss_end:.5e} "
                  f"sw_rmse={mm['summary']['sw_rmse']:.4f} "
                  f"{rows[-1]['seconds']:.1f}s", flush=True)
        save_arrays(out / f"monitor_{variant}.npz",
                    **{f"bl_{k}": model[k] for k in PCS_KEYS})
        results[variant] = {"model": model, "stages": rows,
                            "seconds": float(perf_counter() - tv)}
        save_json(out / "progress.json", {
            "completed_variants": list(results.keys()),
            "elapsed_s": float(perf_counter() - t0)})

    # deltas, metrics, figures
    delta_pcs = {}
    delta_dv = {}
    variant_metrics = {}
    for variant in variants:
        model = results[variant]["model"]
        d_pcs = {k: model[k] - baseline_est[k] for k in PCS_KEYS}
        dv = pcs_to_dv_coeff(model, C_MAIN)
        d_dv = {k: dv[k] - dv_base_est[k] for k in DV_KEYS}
        delta_pcs[variant] = d_pcs
        delta_dv[variant] = d_dv
        save_arrays(out / f"change_{variant}.npz",
                    **{f"d_{k}": d_pcs[k] for k in PCS_KEYS},
                    **{f"d_{k}": d_dv[k] for k in DV_KEYS})
        vm = {}
        for key, td, ed in [(k, true_delta_pcs[k], d_pcs[k]) for k in PCS_KEYS] + \
                           [(k, true_delta_dv[k], d_dv[k]) for k in DV_KEYS]:
            err = ed - td
            vm[key] = {
                "whole_rmse": float(np.sqrt(np.mean(err ** 2))),
                "reservoir_rmse": float(np.sqrt(np.mean(err[reservoir] ** 2))),
                "outside_reservoir_rmse": float(np.sqrt(np.mean(err[~reservoir] ** 2))),
                "truth_reservoir_rms": float(np.sqrt(np.mean(td[reservoir] ** 2))),
                "estimate_reservoir_mean": float(np.mean(ed[reservoir])),
                "truth_reservoir_mean": float(np.mean(td[reservoir])),
                "relative_l2_whole": float(np.linalg.norm(err) /
                                           max(np.linalg.norm(td), 1e-30)),
                "relative_l2_reservoir": float(np.linalg.norm(err[reservoir]) /
                                               max(np.linalg.norm(td[reservoir]), 1e-30)),
                "outside_reservoir_max_abs": float(np.max(np.abs(ed[~reservoir]))),
            }
        vm["phi_cc_unchanged"] = bool(np.allclose(d_pcs["phi"], 0.0) and
                                      np.allclose(d_pcs["cc"], 0.0))
        vm["sw_anomaly"] = anomaly_stats(d_pcs["sw"], true_delta_pcs["sw"], reservoir)
        vm["vp_anomaly"] = anomaly_stats(d_dv["vp"], true_delta_dv["vp"], reservoir)
        vm["stages"] = results[variant]["stages"]
        vm["seconds"] = results[variant]["seconds"]
        variant_metrics[variant] = vm

    # figures
    audit = {}
    extent = (0, DH * 100 / 1000.0, DH * 100 / 1000.0, 0)
    sw_cols = [("True", {"sw": true_delta_pcs["sw"]})]
    for v in variants:
        label = {"frozen_phi_cc": "PCS Sw-only", "joint": "PCS joint",
                 "dd_frozen_phi_cc": "DD Sw-only", "dd_joint": "DD joint"}[v]
        sw_cols.append((label, {"sw": delta_pcs[v]["sw"]}))
    audit.update(plot_maps(out / "figures" / "Fig06", sw_cols, ["sw"], extent,
                           "Layered time-lapse ΔSw (30 Hz monitor, unknown interfaces)",
                           {"sw": "fraction"}, symmetric=True))
    dv_scale = {"vp": 1000.0, "vs": 1000.0, "rho": 1.0}
    units_dv = {"vp": "km/s", "vs": "km/s", "rho": "g/cm^3"}
    el_cols = []
    for v in variants:
        label = {"frozen_phi_cc": "PCS Sw-only", "joint": "PCS joint",
                 "dd_frozen_phi_cc": "DD Sw-only", "dd_joint": "DD joint"}[v]
        el_cols.append((label, {k: delta_dv[v][k] / dv_scale[k] for k in DV_KEYS}))
    true_el = {k: true_delta_dv[k] / dv_scale[k] for k in DV_KEYS}
    audit.update(plot_maps(out / "figures" / "Fig07",
                           [("True", true_el)] + el_cols, list(DV_KEYS), extent,
                           "Layered time-lapse elastic Δ (monitor - baseline)",
                           units_dv, symmetric=True))
    profiles = {}
    for key in ("sw", "vp", "vs", "rho"):
        if key in PCS_KEYS:
            series = {"True": true_delta_pcs[key][:, 50]}
            for v in variants:
                label = {"frozen_phi_cc": "frozen_phi_cc", "joint": "joint",
                         "dd_frozen_phi_cc": "dd_frozen_phi_cc",
                         "dd_joint": "dd_joint"}[v]
                series[label] = delta_pcs[v][key][:, 50]
        else:
            scale = dv_scale[key]
            series = {"True": true_delta_dv[key][:, 50] / scale}
            for v in variants:
                label = {"frozen_phi_cc": "frozen_phi_cc", "joint": "joint",
                         "dd_frozen_phi_cc": "dd_frozen_phi_cc",
                         "dd_joint": "dd_joint"}[v]
                series[label] = delta_dv[v][key][:, 50] / scale
        profiles[key] = {"depth_m": (np.arange(100) * DH).tolist(),
                         "series": {k: np.asarray(v, float).tolist()
                                    for k, v in series.items()}}
    plot_profiles(out / "figures" / "Fig08", profiles,
                  f"Layered time-lapse profiles at x=0.5 km ({args.baseline_label})")
    save_csv(out / "reservoir_profiles.csv", [
        {"param": k, "z_m": profiles[k]["depth_m"][i],
         **{lab: vals[i] for lab, vals in profiles[k]["series"].items()}}
        for k in profiles for i in range(100)])
    save_json(out / "figures" / "monitor_audit.json", audit)
    summary = {
        "method": "monitor_figs_6_7_8",
        "label": out.name, "category": args.category,
        "baseline_checkpoint": str(args.baseline_checkpoint),
        "baseline_label": args.baseline_label,
        "baseline_provenance": prov,
        "baseline_metrics": base_metrics,
        "cutoffs_Hz": cutoffs, "iterations": int(args.iterations),
        "variants_order": variants,
        "variants": variant_metrics,
        "observations": {"baseline": meta_base, "monitor": meta_mon},
        "config": config, "config_hash": config_hash(config),
        "vp_mu_coeff_summary": {
            "forward": float(C_MAIN), "gradient": float(C_MAIN),
            "observation": float(C_MAIN), "evaluation": float(C_MAIN),
            "plot": float(C_MAIN)},
        "monitor_truth": {
            "definition": "baseline PCS with Sw*1.25 inside reservoir z>=37 & (z-37)^2+(x-50)^2<8^2",
            "reservoir_cells": int(reservoir.sum()),
            "reservoir_mask_used_in_inversion": False,
            "true_reservoir_delta_sw_rms": float(np.sqrt(
                np.mean(true_delta_pcs["sw"][reservoir] ** 2))),
        },
        "elapsed_s": float(perf_counter() - t0),
        "complete": True,
    }
    save_json(out / "monitor_summary.json", summary)
    save_json(out / "summary.json", {"complete": True, "method": "round7_monitor",
                                     "monitor_summary": "monitor_summary.json",
                                     "elapsed_s": summary["elapsed_s"]})
    meta.update({"baseline_provenance": prov, "elapsed_s": summary["elapsed_s"],
                 "baseline_metrics_summary": base_metrics["summary"]})
    save_json(out / "run.json", meta)
    print(f"monitor done {out.name}: " + ", ".join(
        f"{v} sw_whole={variant_metrics[v]['sw']['whole_rmse']:.4f} "
        f"out={variant_metrics[v]['sw']['outside_reservoir_rmse']:.4f}"
        for v in variants), flush=True)


if __name__ == "__main__":
    main()
