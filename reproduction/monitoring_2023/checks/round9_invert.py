#!/usr/bin/env python3
"""Round 9 flexible spectral-compensated PCS inversion runner.

Features
--------
* exact sequential pipeline L then S with reverse-order adjoint, optional
  demean + endpoint cosine taper and configurable FFT zero-padding;
* raw/sqrt/deconv/wiener/invsqrt spectral gains and mixed normalized losses
  lambda*J_comp + (1-lambda)*J_raw with L-BFGS history reset per target stage;
* 5/2 shot holdout masks applied to normalization, weights, adjoint source and
  optimization; raw unweighted held-out waveform selection metric;
* independent white/coloured per-shot noise injection with fixed seeds;
* same-trajectory checkpoint saves at requested iterations;
* optional blind synthetic geometry truth (used only for data synthesis and
  post-hoc scoring; method never reads it).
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

from case import DH, DV_KEYS, PCS_KEYS, PCS_LIMITS, save_arrays  # noqa: E402
from invert import pressure  # noqa: E402
from round5_common import build_wave  # noqa: E402
from round6_core import check_directional  # noqa: E402
from round7_common import (C_MAIN, get_observations7, save_csv, save_json,  # noqa: E402
                           truth_models)
from round9_core import (Round9Objective, add_noise_to_obs, build_gain,  # noqa: E402
                         default_nfft, make_grid_any, make_trace_mask,
                         raw_validation_error, solve_lbfgs_traj)
from round9_metrics import full_metrics, load_model_npz  # noqa: E402


def blind_truth_model(kind="blind_geometry"):
    """Independent synthetic test model; never used by the inversion method."""
    nz, nx = 100, 100
    z = np.arange(nz, dtype=np.float64)[:, None]
    x = np.arange(nx, dtype=np.float64)[None, :]
    if kind == "blind_geometry":
        # Different layer depths (~30, 70) with gentle lateral dipping and
        # different top/middle/deep values than the main benchmark.
        if1 = 30.0 + 4.0 * np.sin(2.0 * np.pi * x / nx)
        if2 = 70.0 + 3.0 * np.cos(2.0 * np.pi * x / nx)
        upper = z < if1
        middle = (z >= if1) & (z < if2)
        deep = z >= if2
        vals = {
            "phi": (0.27, 0.22, 0.12),
            "cc": (0.04, 0.08, 0.14),
            "sw": (0.22, 0.45, 0.65),
        }
        m = {}
        for k, (a, b, c) in vals.items():
            arr = np.where(upper, a, np.where(middle, b, c)).astype(np.float64)
            # small smooth 2-D heterogeneity (noise-free truth, method blind)
            arr += 0.006 * np.sin(2.0 * np.pi * z / 55.0) * np.cos(2.0 * np.pi * x / 80.0)
            m[k] = np.clip(arr, *PCS_LIMITS[PCS_KEYS.index(k)])
        return m
    if kind == "blind_four_layer":
        # Four-layer alternative geometry.
        rows = [0, 24, 48, 76, 100]
        vals = {"phi": (0.30, 0.24, 0.18, 0.11),
                "cc": (0.03, 0.07, 0.12, 0.16),
                "sw": (0.18, 0.40, 0.62, 0.35)}
        m = {}
        for k, seq in vals.items():
            arr = np.zeros((nz, nx), dtype=np.float64)
            for i in range(4):
                arr[rows[i]:rows[i + 1]] = seq[i]
            m[k] = np.clip(arr, *PCS_LIMITS[PCS_KEYS.index(k)])
        return m
    raise ValueError(kind)


def parse_schedule(text):
    """tokens cutoff:iters[:mix_lambda]"""
    out = []
    for tok in str(text).split(","):
        tok = tok.strip()
        if not tok:
            continue
        parts = tok.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(f"bad schedule token {tok}")
        cutoff = float(parts[0]); iters = int(parts[1])
        lam = None if len(parts) == 2 else float(parts[2])
        out.append((cutoff, iters, lam))
    return out


def parse_int_list(text):
    if text is None or str(text).strip() == "":
        return []
    return [int(x) for x in str(text).replace(";", ",").split(",") if x.strip() != ""]


def parse_shot_list(text):
    if text is None or str(text).strip() == "":
        return []
    return sorted(set(int(x) for x in str(text).replace(";", ",").split(",") if x.strip() != ""))


def make_initial_model(args, grid, truth, m0):
    if args.init_model is not None:
        full = load_model_npz(args.init_model)
        src = f"checkpoint:{args.init_model}"
        return full, src
    if args.init_spec == "M0" or args.init_spec == "uniform":
        return m0, "uniform_M0"
    if args.init_spec == "trend_small":
        # Hand-set linear trend from M0 (no truth values read).
        from round7_common import linear_trend_model
        m = linear_trend_model(scale=0.2)
        return m, "hand_set_trend_scale_0.2"
    if args.init_spec.startswith("perturb"):
        # deterministic low-amplitude perturbation around M0 (no truth)
        amp = 0.02
        z = np.arange(100, dtype=np.float64)[:, None]
        xx = np.arange(100, dtype=np.float64)[None, :]
        pat = np.sin(2 * np.pi * z / 70.0) * np.cos(2 * np.pi * xx / 100.0)
        m = {}
        for i, k in enumerate(PCS_KEYS):
            lo, hi = PCS_LIMITS[i]
            m[k] = np.clip(m0[k] + amp * (hi - lo) * pat, lo, hi)
        return m, f"perturbed_M0_amp_{amp}"
    raise ValueError(args.init_spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--device", default="0:1")
    ap.add_argument("--grid", default="1x10")
    ap.add_argument("--basis", default="linear")
    ap.add_argument("--xi", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--schedule", default="10:100")
    ap.add_argument("--variant", default="deconv",
                    choices=["raw", "sqrt", "deconv", "wiener", "invsqrt"])
    ap.add_argument("--eps", type=float, default=0.01)
    ap.add_argument("--floor", type=float, default=0.01)
    ap.add_argument("--cap", type=float, default=100.0)
    ap.add_argument("--fmin", type=float, default=2.0)
    ap.add_argument("--fmax-extra", type=float, default=2.0)
    ap.add_argument("--taper-frac", type=float, default=0.0)
    ap.add_argument("--demean", action="store_true")
    ap.add_argument("--nfft", type=int, default=0)
    ap.add_argument("--reg", "--tikhonov-x", dest="reg", type=float, default=0.01)
    ap.add_argument("--active-keys", default="all")
    ap.add_argument("--init-model", type=Path, default=None)
    ap.add_argument("--init-spec", default="M0")
    ap.add_argument("--holdout-shots", default="")
    ap.add_argument("--noise-mode", default="clean", choices=["clean", "white", "colored"])
    ap.add_argument("--snr-db", type=float, default=30.0)
    ap.add_argument("--noise-seed", type=int, default=9000)
    ap.add_argument("--truth-model", default="default",
                    choices=["default", "blind_geometry", "blind_four_layer"])
    ap.add_argument("--save-steps", default="")
    ap.add_argument("--fd-check", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs/round7/cache")
    ap.add_argument("--fdom", type=float, default=30.0)
    ap.add_argument("--duration", type=float, default=0.8)
    args = ap.parse_args()
    if not args.label:
        args.label = args.out.name
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    sched = parse_schedule(args.schedule)
    heldout = parse_shot_list(args.holdout_shots)
    save_steps = parse_int_list(args.save_steps)
    truth_default, truth_mon, m0 = truth_models()
    truth = truth_default if args.truth_model == "default" else \
        blind_truth_model(args.truth_model)

    wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
        build_wave(args.device, fdom=args.fdom, duration=args.duration)
    source.Ricker(float(args.fdom))
    clean_obs, clean_meta = get_observations7(
        wave, source, truth, args.fdom, args.duration, C_MAIN,
        args.cache_dir, verify=True)
    mask, shot_ids = make_trace_mask(heldout)
    obs, noise_meta = add_noise_to_obs(
        clean_obs, shot_ids, mode=args.noise_mode, snr_db=args.snr_db,
        seed=args.noise_seed, holdout_shots=heldout)
    # Save exact noisy observation for audit (keyed by metadata).
    save_arrays(out / "observation_used.npz", obs=obs.astype(np.float32))

    grid = make_grid_any(args.grid, args.basis, args.xi, args.beta)
    init_full, init_source = make_initial_model(args, grid, truth, m0)
    y = grid.project(init_full)
    model = grid.expand_dict(y)
    init_metrics = full_metrics(model, truth)
    nfft = int(args.nfft) if args.nfft > 0 else default_nfft(obs.shape[0])
    summary = {
        "label": args.label, "round": 9, "truth_model": args.truth_model,
        "truth_used_for": "synthetic observations and explicit post-hoc metrics only",
        "grid": args.grid, "basis": args.basis, "xi": args.xi, "beta": args.beta,
        "reg_tikhonov_x": args.reg, "active_keys": args.active_keys,
        "variant": args.variant, "eps": args.eps, "floor": args.floor,
        "cap": args.cap, "fmin": args.fmin, "fmax_extra": args.fmax_extra,
        "taper_frac": args.taper_frac, "demean": bool(args.demean),
        "nfft": nfft, "schedule": [list(x) for x in sched],
        "holdout_shots": heldout, "noise": noise_meta,
        "observation_cache_meta": {k: clean_meta.get(k) for k in
                                   ("fdom_Hz", "duration_s", "vp_mu_coeff_observation",
                                    "obs_sha256", "cache_path")},
        "source_geometry": {"sources": np.asarray(sources, dtype=float).tolist(),
                            "receivers_count": int(len(receivers))},
        "init_source": init_source,
        "initial_metrics_r9": init_metrics["summary"],
        "stages": [], "complete": False,
    }
    save_json(out / "r9_summary.json", summary)
    total_fwd = total_adj = 0
    stage_cost = []
    for si, (cutoff, iters, lam) in enumerate(sched, 1):
        ts = perf_counter()
        g_comp, m_comp = build_gain(source, nfft, cutoff, args.variant, args.eps,
                                    args.floor, args.cap, args.fmin, args.fmax_extra)
        g_raw, m_raw = build_gain(source, nfft, cutoff, "raw", args.eps,
                                  args.floor, args.cap, args.fmin, args.fmax_extra)
        obj = Round9Objective(grid, wave, obs, [cutoff, cutoff], mask=mask,
                              tikhonov_x=args.reg, heldout_shots=heldout)
        if lam is None:
            if args.variant == "raw":
                combs = ([cutoff], [1.0], [g_raw], ["raw"], [m_raw])
            else:
                combs = ([cutoff], [1.0], [g_comp], [args.variant], [m_comp])
        else:
            lam = float(lam)
            if abs(lam - 1.0) < 1e-12:
                combs = ([cutoff], [1.0], [g_comp], [args.variant], [m_comp])
            elif abs(lam) < 1e-12:
                combs = ([cutoff], [1.0], [g_raw], ["raw"], [m_raw])
            else:
                combs = ([cutoff, cutoff], [lam, 1.0 - lam],
                         [g_comp, g_raw], [args.variant, "raw"], [m_comp, m_raw])
        obj.set_linear(combs[0], combs[1], combs[2], combs[3], combs[4],
                       taper_frac=args.taper_frac, demean=args.demean, nfft=nfft)
        y0 = y.copy()
        directional = None
        if args.fd_check and si == 1:
            directional = check_directional(obj, y0, h_values=(3e-4, 1e-4),
                                            seed=901 + si)
        f0 = float(obj.value(y0))
        nf0, na0 = obj.nf, obj.na
        stage_out = out / f"stage_{si:02d}"
        stage_out.mkdir(parents=True, exist_ok=True)
        print(f"{args.label} stage {si} cutoff={cutoff:g} iters={iters} lam={lam} "
              f"variant={args.variant} J0={f0:.6e} gain_max={m_comp['gain_max']:.2f}",
              flush=True)
        y, hist = solve_lbfgs_traj(obj, y0, iters, active_keys=args.active_keys,
                                   save_steps=save_steps, out=stage_out,
                                   step_prefix="iter", time_prefix=args.label, log=False)
        model = grid.expand_dict(y)
        met = full_metrics(model, truth)
        val = raw_validation_error(wave, model, obs, heldout, shot_ids) if heldout else \
            {"available": False}
        row = {
            "stage": si, "cutoff_Hz": float(cutoff), "iterations_requested": int(iters),
            "mix_lambda": lam, "variant": args.variant,
            "grid": args.grid, "solver": "L-BFGS-B",
            "iterations_nit": hist["nit"], "evaluations_nfev": hist["nfev"],
            "status": hist["status"], "message": hist["message"],
            "objective_initial": f0, "objective_final": hist["objective_final"],
            "data_final": hist["data_final"], "penalty_final": hist["penalty_final"],
            "components": [{
                "variant": c["variant"], "cutoff_Hz": c["cutoff"],
                "weight": c["weight"], "E_train": c["E_train"],
                "gain_meta": c["meta"],
            } for c in obj.comps],
            "objective_forward": int(obj.nf - nf0), "objective_adjoint": int(obj.na - na0),
            "validation_forward": int(val.get("available", False)),
            "seconds": float(perf_counter() - ts),
            "validation_raw": val,
            "metrics_r9": met["summary"],
            "directional_check": directional,
        }
        summary["stages"].append(row)
        summary["complete"] = bool(si == len(sched))
        save_arrays(out / f"stage_{si:02d}_model.npz",
                    **{f"bl_{k}": model[k] for k in PCS_KEYS})
        save_arrays(out / f"stage_{si:02d}_controls.npz", y=np.asarray(y, dtype=np.float64))
        save_arrays(out / "final_model.npz",
                    **{f"bl_{k}": model[k] for k in PCS_KEYS})
        save_arrays(out / "models.npz",
                    **{f"pcs_bl_{k}": truth[k] for k in PCS_KEYS})
        summary["final_metrics_r9"] = met["summary"]
        summary["final_metrics_detail"] = met["layers"]
        summary["final_validation_raw"] = val
        summary["cost"] = {
            "objective_forward": int(sum(r["objective_forward"] for r in summary["stages"])),
            "objective_adjoint": int(sum(r["objective_adjoint"] for r in summary["stages"])),
            "validation_forward": int(sum(r["validation_forward"] for r in summary["stages"])),
            "total_forward": int(sum(r["objective_forward"] + r["validation_forward"]
                                     for r in summary["stages"])),
            "seconds_objective": float(sum(r["seconds"] for r in summary["stages"])),
            "seconds_total": float(perf_counter() - t0),
        }
        save_json(out / "r9_summary.json", summary)
        print(f"{args.label} stage {si} done J={hist['objective_final']:.6e} "
              f"nit={hist['nit']} sw_mid={met['summary']['sw_middle_mean']:.4f} "
              f"sw_deep={met['summary']['sw_deep_mean']:.4f} "
              f"contrast={met['summary']['sw_signed_contrast_recovery']:.3f} "
              f"val_raw={val.get('val_raw_norm_l2')} "
              f"fwd={row['objective_forward']} adj={row['objective_adjoint']} "
              f"sec={row['seconds']:.1f}", flush=True)
    summary["complete"] = True
    summary["cost"]["seconds_total"] = float(perf_counter() - t0)
    save_json(out / "r9_summary.json", summary)
    save_arrays(out / "final_model.npz",
                **{f"bl_{k}": model[k] for k in PCS_KEYS})
    # save final metrics json for reporting convenience
    save_json(out / "metrics_r9.json", full_metrics(model, truth))
    print("done", args.label, flush=True)


if __name__ == "__main__":
    main()
