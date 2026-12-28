#!/usr/bin/env python3
"""Simplified monitoring diagnostics: two-layer background and a shallow local
anomaly with single-parameter phi or Sw inversion.

Clearly labelled simplified tests:
  * two-layer true baseline is used to initialize the monitor update (no
    baseline inversion here; truth-assisted geometry assumption),
  * other two PCS parameters are frozen,
  * the true Gaussian anomaly support is used only for post-hoc scores/plots.
"""
import argparse
import json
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

from case import DH, PCS_KEYS, PCS_LIMITS, save_arrays  # noqa: E402
from round5_common import build_wave  # noqa: E402
from round7_common import (C_MAIN, CUTOFFS_DEFAULT, Round7Objective, completed_run,  # noqa: E402
                           get_observations7, init_run_metadata, model_metrics,
                           parse_float_list, save_csv, save_json, solve_lbfgs7,
                           validate_or_resume)
from round7_monitor import anomaly_stats


def build_simplified(spec="phi"):
    shape = (100, 100)
    base = {
        "phi": np.full(shape, 0.28), "cc": np.full(shape, 0.06),
        "sw": np.full(shape, 0.20),
    }
    base["phi"][50:] = 0.18
    base["cc"][50:] = 0.10
    base["sw"][50:] = 0.50
    z, x = np.ogrid[:100, :100]
    r2 = (z - 25) ** 2 + (x - 50) ** 2
    g = np.exp(-r2 / (2.0 * 4.0 ** 2))
    mon = {k: v.copy() for k, v in base.items()}
    if spec == "phi":
        mon["phi"] = np.clip(mon["phi"] + 0.06 * g, *PCS_LIMITS[0])
    elif spec == "sw":
        mon["sw"] = np.clip(mon["sw"] + 0.25 * g, *PCS_LIMITS[2])
    else:
        raise ValueError(spec)
    support = r2 < 8 ** 2
    core = r2 < 6 ** 2
    return base, mon, g, support, core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="simple_phi")
    ap.add_argument("--param", choices=["phi", "sw"], required=True)
    ap.add_argument("--device", default="0:0")
    ap.add_argument("--fdom", type=float, default=30.0)
    ap.add_argument("--duration", type=float, default=0.8)
    ap.add_argument("--cutoffs", default=",".join(str(x) for x in CUTOFFS_DEFAULT))
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs" / "round7" / "cache")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    out = args.out.resolve()
    cutoffs = parse_float_list(args.cutoffs)
    baseline, monitor, gain, support, core = build_simplified(args.param)
    config = {
        "mode": "round7_monitor_simple", "label": args.label,
        "category": "simplified_example", "param": args.param,
        "geometry_assumption": "two-layer true baseline used as monitor start; truth-assisted simplified diagnostic",
        "anomaly": "Gaussian centre z=25,x=50 sigma=4 cells amplitude phi=0.06 or sw=0.25",
        "support_radius_cells": 8, "core_radius_cells": 6,
        "frozen_params": [k for k in PCS_KEYS if k != args.param],
        "cutoffs_Hz": cutoffs, "iterations": int(args.iterations),
        "vp_mu_coeff_inversion_forward": float(C_MAIN),
        "vp_mu_coeff_inversion_gradient": float(C_MAIN),
        "vp_mu_coeff_observation": float(C_MAIN),
        "vp_mu_coeff_evaluation": float(C_MAIN),
        "known_interfaces": False,
        "true_anomaly_mask_used_in_inversion": False,
    }
    prev, is_resume = validate_or_resume(out, config, args.resume)
    if is_resume and (out / "simple_summary.json").is_file() and \
            json.loads((out / "summary.json").read_text()).get("complete"):
        print("already complete", out, flush=True)
        return
    t0 = perf_counter()
    wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
        build_wave(args.device, fdom=args.fdom, duration=args.duration)
    meta = init_run_metadata(out, config, Path(__file__), wave, args.device)
    obs_base, obs_b_meta = get_observations7(wave, source, baseline, args.fdom,
                                             args.duration, C_MAIN, args.cache_dir,
                                             verify=True)
    obs_mon, obs_m_meta = get_observations7(wave, source, monitor, args.fdom,
                                            args.duration, C_MAIN, args.cache_dir,
                                            verify=False)
    save_arrays(out / "models.npz", **{
        **{f"pcs_bl_{k}": baseline[k] for k in PCS_KEYS},
        **{f"pcs_ml_{k}": monitor[k] for k in PCS_KEYS},
    })
    model = {k: baseline[k].copy() for k in PCS_KEYS}
    rows = []
    for si, cutoff in enumerate(cutoffs, 1):
        obj = Round7Objective(wave, obs_mon, cutoff, coeff=C_MAIN,
                              tikhonov_x=0.01, trace_weight_mode="raw")
        y = obj.pack(model)
        nf0, na0 = obj.nf, obj.na
        s0 = perf_counter()
        y, h = solve_lbfgs7(obj, y, args.iterations, active_keys=[args.param],
                            time_prefix=f"{args.label} b{si}")
        model = obj.unpack(y)
        loss_end, det = obj.loss_value(y)
        rows.append({
            "stage": si, "cutoff_Hz": float(cutoff), "iterations": int(h["nit"]),
            "evaluations_nfev": int(h["nfev"]), "status": int(h["status"]),
            "message": h["message"], "objective_initial": h["objective_initial"],
            "objective_final": float(loss_end), "data_final": det["data"],
            "penalty_final": det["penalty"], "forward": int(obj.nf - nf0),
            "adjoint": int(obj.na - na0), "seconds": float(perf_counter() - s0),
            "metrics_summary": model_metrics(model, monitor, C_MAIN)["summary"],
        })
        print(f"{args.label} b{si} cutoff={cutoff:g} J={loss_end:.5e} "
              f"{rows[-1]['seconds']:.1f}s", flush=True)
    true_delta = {k: monitor[k] - baseline[k] for k in PCS_KEYS}
    est_delta = {k: model[k] - baseline[k] for k in PCS_KEYS}
    anomaly = anomaly_stats(est_delta[args.param], true_delta[args.param], core)
    outside_support = ~support
    err = est_delta[args.param] - true_delta[args.param]
    summary = {
        "label": args.label, "category": "simplified_example",
        "param": args.param, "config": config,
        "stages": rows,
        "metrics_vs_monitor_truth": model_metrics(model, monitor, C_MAIN)["summary"],
        "true_anomaly_peak": float(np.max(true_delta[args.param])),
        "estimated_anomaly_peak": float(np.max(est_delta[args.param])),
        "anomaly": anomaly,
        "delta_whole_rmse": float(np.sqrt(np.mean(err ** 2))),
        "delta_support_rmse": float(np.sqrt(np.mean(err[support] ** 2))),
        "delta_outside_support_rmse": float(np.sqrt(np.mean(err[outside_support] ** 2))),
        "delta_outside_support_max_abs": float(np.max(np.abs(err[outside_support]))),
        "other_params_frozen": bool(all(np.allclose(est_delta[k], 0.0)
                                        for k in PCS_KEYS if k != args.param)),
        "geometry_notes": "two-layer true baseline used as monitor update start; shallow Gaussian anomaly test is simplified and truth-assisted",
        "elapsed_s": float(perf_counter() - t0), "complete": True,
    }
    save_arrays(out / "monitor_model.npz",
                **{f"bl_{k}": model[k] for k in PCS_KEYS})
    save_csv(out / "center_profile.csv", [
        {"z_m": float(i * DH), "truth_delta": float(true_delta[args.param][i, 50]),
         "estimate_delta": float(est_delta[args.param][i, 50]),
         "initial": float(baseline[args.param][i, 50]),
         "truth": float(monitor[args.param][i, 50])}
        for i in range(100)])
    # plot truth/estimate delta maps + centered profile
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    extent = (0, 1.0, 1.0, 0)
    vmax = max(float(np.max(np.abs(true_delta[args.param]))),
               float(np.max(np.abs(est_delta[args.param]))), 1e-12)
    for ax, title, arr in ((axes[0], "True", true_delta[args.param]),
                           (axes[1], "Estimated", est_delta[args.param]),
                           (axes[2], "Error", est_delta[args.param] - true_delta[args.param])):
        im = ax.imshow(arr, extent=extent, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       aspect="auto", interpolation="nearest")
        ax.set_title(f"{title} Δ{args.param}")
        ax.set_xlabel("X (km)")
        ax.set_ylabel("Z (km)")
        fig.colorbar(im, ax=ax, shrink=.8)
    fig.suptitle(f"Simplified shallow anomaly single-parameter {args.param} test")
    fig.savefig(out / "simple_delta_maps.png", dpi=170)
    fig.savefig(out / "simple_delta_maps.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4.2), layout="constrained")
    z = np.arange(100) * DH
    ax.plot(true_delta[args.param][:, 50], z, "k-", label="True")
    ax.plot(est_delta[args.param][:, 50], z, "C0--", label="Estimated")
    ax.invert_yaxis()
    ax.grid(alpha=.3)
    ax.set_xlabel(f"Δ{args.param}")
    ax.set_ylabel("Depth (m)")
    ax.legend()
    fig.savefig(out / "simple_center_profile.png", dpi=170)
    fig.savefig(out / "simple_center_profile.pdf")
    plt.close(fig)
    save_json(out / "simple_summary.json", summary)
    save_json(out / "summary.json", {"complete": True, "method": "round7_monitor_simple",
                                     "elapsed_s": summary["elapsed_s"]})
    save_json(out / "run.json", meta)
    print("simple done", args.label, "peak", anomaly["estimate_peak_signed"],
          "true peak", anomaly["truth_peak_signed"], flush=True)


if __name__ == "__main__":
    main()
