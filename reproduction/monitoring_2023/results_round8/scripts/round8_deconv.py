#!/usr/bin/env python3
"""Round-8 exploratory source-spectrum-weighted (deconvolution-like) 30 Hz PCS inversion.

This is a diagnostic experiment on the same 30 Hz Ricker observations used in
Round 7.  It does not add observations or lower the source frequency.  Instead
of plain low-pass waveform L2, the residual is filtered by a zero-phase
frequency gain derived from the known 30 Hz Ricker spectrum (or a band boost),
which compensates for the weak low-frequency tail of the Ricker wavelet.  The
filter is symmetric, so its adjoint is the same filter and the objective is
still a valid weighted L2 on the original 30 Hz data.

Truth models are used only to synthesize observations and for post-hoc
metrics.  Every run starts from uniform M0 unless an explicitly labelled
checkpoint is provided.
"""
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

from case import DT, PCS_KEYS, save_arrays  # noqa: E402
from invert import Lowpass  # noqa: E402
from round5_common import build_wave  # noqa: E402
from round6_core import (Objective6, SpectralWhiteningOperator, check_directional,  # noqa: E402
                         make_grid_from_token, solve_lbfgs)
from round7_common import (C_MAIN, get_observations7, model_metrics, save_json,  # noqa: E402
                           truth_models)


def build_gain(source, nfft, cutoff, variant, floor, cap, fmin, fmax_extra, band_lo, band_hi,
               band_boost):
    w = np.asarray(source.w, dtype=np.float64)
    spec = np.abs(np.fft.rfft(w, n=nfft))
    spec = spec / max(float(spec.max()), 1e-30)
    freq = np.fft.rfftfreq(nfft, DT)
    gain = np.zeros_like(freq)
    if variant == "raw":
        gain[:] = 1.0
    elif variant in ("deconv", "sqrt"):
        active = freq >= float(fmin)
        denom = np.maximum(spec, float(floor))
        if variant == "deconv":
            raw = 1.0 / denom
        else:
            raw = 1.0 / np.sqrt(denom)
        raw = np.clip(raw, 0.0, float(cap))
        ramp = np.clip((freq - float(fmin)) / max(0.5 * float(fmin), 1e-12), 0.0, 1.0)
        gain[:] = raw * ramp
    elif variant == "band":
        gain[:] = 1.0
        sel = (freq >= float(band_lo)) & (freq <= float(band_hi))
        gain[sel] = float(band_boost)
    else:
        raise ValueError(variant)
    # Smooth cutoff above the requested low-pass; Lowpass is applied first, but
    # avoid multiplying its numerical stop-band tail by a huge gain.
    if fmax_extra > 0:
        f_hi = float(cutoff) + float(fmax_extra)
        w_t = np.clip((f_hi - freq) / max(f_hi - float(cutoff), 1e-12), 0.0, 1.0)
        # cosine taper between cutoff and cutoff+fmax_extra
        gain *= 0.5 - 0.5 * np.cos(np.pi * w_t)
    return gain[:, None], {
        "variant": variant, "floor": floor, "cap": cap, "fmin": fmin,
        "fmax_extra": fmax_extra, "band_lo": band_lo, "band_hi": band_hi,
        "band_boost": band_boost, "gain_min": float(gain.min()),
        "gain_max": float(gain.max()), "gain_median": float(np.median(gain)),
        "freq_at_max_gain": float(freq[int(np.argmax(gain))]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--device", default="0:1")
    ap.add_argument("--grid", default="1x10")
    ap.add_argument("--basis", default="linear")
    ap.add_argument("--variant", choices=["raw", "deconv", "sqrt", "band"], default="deconv")
    ap.add_argument("--schedule", default="10:100", help="cutoff_Hz:iterations,...")
    ap.add_argument("--fdom", type=float, default=30.0)
    ap.add_argument("--duration", type=float, default=0.8)
    ap.add_argument("--xi", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--reg", type=float, default=0.01)
    ap.add_argument("--floor", type=float, default=0.01)
    ap.add_argument("--cap", type=float, default=100.0)
    ap.add_argument("--fmin", type=float, default=2.0)
    ap.add_argument("--fmax-extra", type=float, default=2.0)
    ap.add_argument("--band-lo", type=float, default=2.0)
    ap.add_argument("--band-hi", type=float, default=8.0)
    ap.add_argument("--band-boost", type=float, default=10.0)
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs" / "round7" / "cache")
    ap.add_argument("--init-model", type=Path, default=None,
                    help="optional PCS checkpoint npz with bl_phi/bl_cc/bl_sw")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if not args.label:
        args.label = args.out.name
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "r8_summary.json"
    schedule = []
    for tok in args.schedule.split(","):
        if not tok.strip():
            continue
        c, n = tok.split(":")
        schedule.append((float(c), int(n)))

    truth_base, truth_mon, m0 = truth_models()
    wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
        build_wave(args.device, fdom=args.fdom, duration=args.duration)
    source.Ricker(float(args.fdom))
    obs, obs_meta = get_observations7(wave, source, truth_base, args.fdom,
                                      args.duration, C_MAIN, args.cache_dir,
                                      verify=True)
    grid = make_grid_from_token(args.grid, args.basis, args.xi, args.beta)
    if args.init_model is not None:
        with np.load(args.init_model) as z:
            init_full = {k: np.asarray(z[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}
        init_source = f"checkpoint:{args.init_model}"
        y = grid.project(init_full)
    else:
        init_full = m0
        init_source = "uniform_M0"
        y = grid.project(m0)
    model = grid.expand_dict(y)
    init_metrics = model_metrics(model, truth_base, C_MAIN)
    summary = {
        "label": args.label, "grid": args.grid, "basis": args.basis,
        "variant": args.variant, "fdom_Hz": float(args.fdom),
        "duration_s": float(args.duration), "schedule": schedule,
        "floor": args.floor, "cap": args.cap, "fmin": args.fmin,
        "fmax_extra": args.fmax_extra, "xi": args.xi, "beta": args.beta,
        "reg": args.reg, "observation": obs_meta,
        "init_source": init_source,
        "init_metrics": init_metrics["summary"], "stages": [],
        "complete": False,
    }
    save_json(summary_path, summary)
    for si, (cutoff, iters) in enumerate(schedule, 1):
        t0 = perf_counter()
        nt = obs.shape[0]
        nfft = Lowpass(nt, cutoff).nfft
        gain, gain_meta = build_gain(source, nfft, cutoff, args.variant, args.floor,
                                     args.cap, args.fmin, args.fmax_extra,
                                     args.band_lo, args.band_hi, args.band_boost)
        lp = Lowpass(nt, cutoff)
        tmp = SpectralWhiteningOperator(wave, obs, cutoff,
                                        np.ones(obs.shape[1]), gain)
        z_obs = tmp.apply(lp.apply(obs)).astype(np.float64)
        Ew = float(np.sum(z_obs ** 2))
        tw = np.ones(obs.shape[1]) / max(Ew, 1e-30)
        op = SpectralWhiteningOperator(wave, obs, cutoff, tw, gain)
        obj = Objective6(grid, wave, obs, cutoff, op, tikhonov_x=args.reg)
        f0 = float(obj.value(y))
        directional = None
        if not args.no_check:
            directional = check_directional(obj, y, h_values=(3e-4, 1e-4), seed=8000 + si)
        print(f"{args.label} stage {si} cutoff={cutoff:g} variant={args.variant} "
              f"J0={f0:.6e} gain_max={gain_meta['gain_max']:.2f}", flush=True)
        y, nit, msg, hist = solve_lbfgs(obj, y, iters)
        model = grid.expand_dict(y)
        f1 = float(obj.value(y))
        met = model_metrics(model, truth_base, C_MAIN)["summary"]
        row = {
            "stage": si, "cutoff_Hz": float(cutoff), "iterations_requested": int(iters),
            "iterations_nit": int(nit), "message": str(msg),
            "objective_initial": f0, "objective_final": f1,
            "forward": int(obj.nf), "adjoint": int(obj.na),
            "seconds": float(perf_counter() - t0),
            "gain": gain_meta, "weighted_obs_energy": Ew,
            "directional_check": directional, "metrics_summary": met,
            "history": hist,
        }
        summary["stages"].append(row)
        summary["complete"] = bool(si == len(schedule))
        save_arrays(out / f"stage_{si:02d}_model.npz",
                    **{f"bl_{k}": model[k] for k in PCS_KEYS})
        save_arrays(out / f"stage_{si:02d}_controls.npz", y=np.asarray(y, dtype=np.float64))
        save_arrays(out / "final_model.npz", **{f"bl_{k}": model[k] for k in PCS_KEYS})
        save_arrays(out / "models.npz", **{f"pcs_bl_{k}": truth_base[k] for k in PCS_KEYS},
                    **{f"pcs_ml_{k}": truth_mon[k] for k in PCS_KEYS})
        summary["final_metrics"] = met
        save_json(summary_path, summary)
        print(f"{args.label} stage {si} done J={f1:.6e} nit={nit} "
              f"sw_mean={met['sw_middle_mean']:.3f}/{met['sw_deep_mean']:.3f} "
              f"sw_rmse={met['sw_middle_rmse']:.3f}/{met['sw_deep_rmse']:.3f} "
              f"sixNRMSE={met['mean_six_nrmse']:.3f} "
              f"DVn={met['nrmse_vp']:.3f}/{met['nrmse_vs']:.3f}/{met['nrmse_rho']:.3f} "
              f"sec={row['seconds']:.1f}", flush=True)
    print("done", args.label, flush=True)


if __name__ == "__main__":
    main()
