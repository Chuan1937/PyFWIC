#!/usr/bin/env python3
"""Round 9 synthetic-noise spectrum audit and gain-cap diagnostic.

For each completed noisy run, reads the exact observation used and the clean
synthetic observation cache, estimates the per-shot noise PSD from TRAINING
shots only (held-out shot noise is kept separate for validation), computes
the selected spectral gain response, band fractions, and the frequency-wise
gain cap that would keep amplified filtered noise below a fraction of filtered
signal.  This is a synthetic diagnostic; the inversion itself never reads the
noise realization or truth.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import fft

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import DT  # noqa: E402
from round7_common import save_csv, save_json  # noqa: E402
from round9_core import build_gain, default_nfft  # noqa: E402


def ricker_w(fdom, dt=DT):
    t = np.arange(-1.0 / fdom, 1.0 / fdom + dt / 3, dt)
    return ((1.0 - 2.0 * (np.pi * fdom * t) ** 2) *
            np.exp(-(np.pi * fdom * t) ** 2))


def analyze_run(label, run_dir):
    run_dir = Path(run_dir)
    sp = run_dir / "r9_summary.json"
    d = json.loads(sp.read_text())
    obs_used = np.load(run_dir / "observation_used.npz")["obs"].astype(np.float64)
    cache_path = Path(d["observation_cache_meta"]["cache_path"])
    with np.load(cache_path) as z:
        clean = np.asarray(z["pressure_bl"], dtype=np.float64)
    if obs_used.shape != clean.shape:
        raise ValueError("noise/clean shape mismatch")
    noise = obs_used - clean
    nt, ntr = clean.shape
    nfft = default_nfft(nt)
    freq = fft.rfftfreq(nfft, DT)
    heldout = set(int(x) for x in d.get("holdout_shots", []))
    nshot = ntr // 288
    train_shots = [s for s in range(nshot) if s not in heldout]
    val_shots = sorted(heldout)
    # average PSD over training shots (all traces)
    sig_power = np.zeros(freq.size)
    noise_power = np.zeros(freq.size)
    val_noise_power = np.zeros(freq.size)
    for s in range(nshot):
        sel = np.arange(s * 288, (s + 1) * 288)
        nf = fft.rfft(noise[:, sel], n=nfft, axis=0)
        sf = fft.rfft(clean[:, sel], n=nfft, axis=0)
        if s in train_shots:
            noise_power += np.mean(np.abs(nf) ** 2, axis=1)
            sig_power += np.mean(np.abs(sf) ** 2, axis=1)
        else:
            val_noise_power += np.mean(np.abs(nf) ** 2, axis=1)
    noise_power /= max(len(train_shots), 1)
    sig_power /= max(len(train_shots), 1)
    val_noise_power /= max(len(val_shots), 1) if val_shots else 1.0
    # gain
    cutoff = float(d["schedule"][-1][0]) if d.get("schedule") else 10.0
    source = SimpleNamespace(w=ricker_w(30.0))
    gain, gm = build_gain(source, nfft, cutoff, d.get("variant", "deconv"),
                          d.get("eps", 0.01), d.get("floor", 0.01),
                          d.get("cap", 100.0), d.get("fmin", 2.0),
                          d.get("fmax_extra", 2.0))
    g = gain[:, 0]
    sig_f = g * g * sig_power
    noise_f = g * g * noise_power
    val_noise_f = g * g * val_noise_power
    active = (g > 0.05 * max(float(g.max()), 1e-30)) & (freq >= 1.0)
    # cap = sqrt(delta*sig_power/noise_power) so filtered noise <= delta*signal
    delta_frac = 0.1
    with np.errstate(divide="ignore", invalid="ignore"):
        cap = np.sqrt(delta_frac * sig_power / np.maximum(noise_power, 1e-300))
    finite = np.isfinite(cap) & active
    cap_vals = cap[finite]
    cap_p10 = float(np.quantile(cap_vals, 0.1)) if cap_vals.size else None
    cap_p50 = float(np.quantile(cap_vals, 0.5)) if cap_vals.size else None
    overshoot = np.where(finite, np.maximum(g / np.maximum(cap, 1e-300), 0.0), 0.0)
    # bands
    bands = [(0, 2.5), (2.5, 5), (5, 7.5), (7.5, 10), (10, 15), (15, 20),
             (20, 30), (30, 40), (40, 55), (55, 100)]
    sf = {}
    nf = {}
    for lo, hi in bands:
        sel = (freq >= lo) & (freq < hi)
        sf[f"{lo:g}-{hi:g}Hz"] = float(sig_f[sel].sum() / max(sig_f.sum(), 1e-300))
        nf[f"{lo:g}-{hi:g}Hz"] = float(noise_f[sel].sum() / max(noise_f.sum(), 1e-300))
    final_val = d.get("final_validation_raw", {}) or {}
    per = final_val.get("per_shot", []) or []
    val_mean = float(np.mean([x["raw_norm_l2"] for x in per])) if per else None
    fm = d.get("final_metrics_r9", {}) or {}
    return {
        "label": label, "run_dir": str(run_dir),
        "variant": d.get("variant"), "eps": d.get("eps"),
        "floor": d.get("floor"), "fmin": d.get("fmin"),
        "noise": d.get("noise", {}),
        "training_shots": train_shots, "validation_shots": val_shots,
        "gain_max": float(g.max()), "gain_cap_p10_delta0.1": cap_p10,
        "gain_cap_p50_delta0.1": cap_p50,
        "gain_over_cap_max": float(overshoot.max()),
        "fraction_active_freq_exceeding_cap": float(np.mean(overshoot[finite] > 1.0))
        if finite.any() else None,
        "freq_at_max_overshoot_Hz": float(freq[int(np.argmax(overshoot))]),
        "filtered_signal_energy_ratio_noise_over_signal_train": float(
            noise_f.sum() / max(sig_f.sum(), 1e-300)),
        "filtered_signal_energy_ratio_noise_over_signal_val": float(
            val_noise_f.sum() / max(sig_f.sum(), 1e-300)),
        "filtered_signal_band_fraction": sf,
        "filtered_noise_band_fraction": nf,
        "val_raw_mean_shot": val_mean,
        "final_sw_middle_mean": fm.get("sw_middle_mean"),
        "final_sw_deep_mean": fm.get("sw_deep_mean"),
        "final_sw_contrast_recovery": fm.get("sw_signed_contrast_recovery"),
        "final_sw_nrmse": fm.get("sw_nrmse_global"),
        "final_six_nrmse": fm.get("mean_six_nrmse_global"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", required=True,
                    help="semicolon-separated label=run_dir pairs")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, all_out = [], {}
    for tok in args.runs.split(";"):
        tok = tok.strip()
        if not tok:
            continue
        label, path = tok.split("=", 1)
        if not (Path(path) / "r9_summary.json").is_file():
            continue
        r = analyze_run(label, path)
        all_out[label] = r
        rows.append({k: v for k, v in r.items()
                     if not isinstance(v, (dict, list))})
    save_json(args.out / "noise_audit.json", all_out)
    if rows:
        save_csv(args.out / "noise_audit.csv", rows)
    for r in rows:
        nz = all_out[r['label']].get('noise', {})
        print(f"{r['label']:22s} noise={nz.get('mode')} "
              f"snr={nz.get('snr_db')} gmax={r['gain_max']:.1f} "
              f"capP50={r['gain_cap_p50_delta0.1']} "
              f"overshoot={r['gain_over_cap_max']:.2f} "
              f"sw_mid={r['final_sw_middle_mean']} sw_deep={r['final_sw_deep_mean']} "
              f"contrast={r['final_sw_contrast_recovery']}")


if __name__ == "__main__":
    main()
