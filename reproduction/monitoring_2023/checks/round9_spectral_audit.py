#!/usr/bin/env python3
"""Round 9 P0-A spectral/low-frequency signal audit.

Produces:
  * source.w / injection sequence, DT and internal substep audit
  * actual FFT sampling, zero-padding vs independent record resolution
  * source / observation / residual band energies and per-shot contributions
  * filter gain response and filtered-normalised energies for raw/deconv/wiener
  * window-taper (0/5/10%), demean and FFT-padding sensitivity of the fixed R2
    model residual objective (no re-inversion; inversion screen is separate)
  * exact pipeline adjoint dot-product test and full objective directional FD
    check including preprocessing/filter reverse-order adjoint
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import fft

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import DT, PCS_KEYS, save_arrays  # noqa: E402
from invert import Lowpass, pressure  # noqa: E402
from round5_common import build_wave, wavelet_diagnostics  # noqa: E402
from round6_core import check_directional, make_grid_from_token  # noqa: E402
from round7_common import C_MAIN, get_observations7, save_csv, save_json, truth_models  # noqa: E402
from round9_core import (Pipeline, Round9Objective, build_gain, default_nfft,  # noqa: E402
                         make_trace_mask)
from round9_metrics import load_model_npz  # noqa: E402

BANDS = [(0, 2.5), (2.5, 5), (5, 7.5), (7.5, 10), (10, 15), (15, 20),
         (20, 30), (30, 40), (40, 55), (55, 100), (100, 500)]


def band_fractions(power, freq):
    total = max(float(power.sum()), 1e-300)
    out = {}
    for lo, hi in BANDS:
        sel = (freq >= lo) & (freq < hi)
        out[f"{lo:g}-{hi:g}Hz"] = float(power[sel].sum() / total)
    return out


def pipeline_adjoint_check(ntr=12, nt=801, seed=1234):
    rng = np.random.default_rng(seed)
    rows = []
    for cfg in [
        {"variant": "raw", "taper": 0.0, "demean": False, "nfft": default_nfft(nt)},
        {"variant": "deconv", "taper": 0.05, "demean": True, "nfft": default_nfft(nt)},
        {"variant": "wiener", "taper": 0.10, "demean": True, "nfft": 2048},
        {"variant": "invsqrt", "taper": 0.0, "demean": True, "nfft": 1024},
    ]:
        # synthetic source-like gain, no GPU needed
        nfft = cfg["nfft"]
        freq = fft.rfftfreq(nfft, DT)
        gain = np.ones_like(freq)
        if cfg["variant"] != "raw":
            gain = np.clip(1.0 / np.maximum(np.abs(np.sinc(freq / 30.0)), 0.02), 0, 100)
            gain = gain * (freq >= 2.0)
        pipe = Pipeline(nt, 10.0, gain[:, None], variant=cfg["variant"],
                        taper_frac=cfg["taper"], demean=cfg["demean"], nfft=nfft)
        x = rng.standard_normal((nt, ntr)).astype(np.float32)
        y = rng.standard_normal((nt, ntr)).astype(np.float32)
        dx = pipe.forward(x).astype(np.float64)
        dty = pipe.adjoint(y).astype(np.float64)
        lhs = float(np.sum(dx * y.astype(np.float64)))
        rhs = float(np.sum(x.astype(np.float64) * dty))
        rows.append({"config": cfg, "dot_forward_y": lhs, "dot_x_adjoint": rhs,
                     "relative_error": abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="0:1")
    ap.add_argument("--model", type=Path,
                    default=REPO / "runs/round8/rel_raw_d1_2d/final_model.npz")
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs/round7/cache")
    ap.add_argument("--fd-check", action="store_true")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = __import__("time").perf_counter()

    truth, _, m0 = truth_models()
    wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
        build_wave(args.device, fdom=30.0, duration=0.8)
    source.Ricker(30.0)
    wdiag = wavelet_diagnostics(source, 30.0, 0.8, wave.nt_ext)
    w = np.asarray(source.w, dtype=np.float64)
    dt_ext = float(wave.dt_ext)
    dt_sub = float(wave.dt)
    dt_scale = float(wave.dt_scale)
    nt_ext = int(wave.nt_ext)
    # Actual injection sequence at external sample interval dt_ext:
    inj = np.zeros(nt_ext, dtype=np.float64)
    inj[:min(len(w), nt_ext)] = w[:min(len(w), nt_ext)]
    kpeak = int(np.argmax(np.abs(w)))
    source_info = {
        "wavelet_diagnostics": wdiag,
        "external_dt_s": dt_ext, "internal_substep_dt_s": dt_sub,
        "internal_substeps_per_external_sample": dt_scale,
        "source_w_length": int(len(w)), "source_w_peak_abs": float(np.max(np.abs(w))),
        "source_w_peak_sample": kpeak,
        "source_w_peak_injection_time_s": float(kpeak * dt_ext),
        "source_w_energy_sum_w2": float(np.sum(w * w)),
        "actual_injection_sequence_nonzero_samples": int(np.sum(np.abs(inj) > 1e-12)),
        "actual_injection_sequence_last_nonzero_time_s": float(
            (np.where(np.abs(inj) > 1e-12)[0][-1]) * dt_ext) if np.any(np.abs(inj) > 1e-12) else 0.0,
        "source_w_signed_sum": float(np.sum(w)),
        "source_w_first_last": [float(w[0]), float(w[-1])],
        "record_samples": int(nt_ext),
        "nominal_independent_record_resolution_Hz": float(1.0 / 0.8),
        "source_wavelet_duration_s": float((len(w) - 1) * dt_ext),
        "note": "Injection uses source.w[index] once per external sample (2 internal "
                "substeps of 0.5 ms); record length 0.8 s samples frequency at 1.25 Hz "
                "independent bins; zero padding only interpolates the spectrum.",
    }

    obs, obs_meta = get_observations7(wave, source, truth, 30.0, 0.8, C_MAIN,
                                      args.cache_dir, verify=False)
    obs = np.asarray(obs, dtype=np.float32)
    model = load_model_npz(args.model)
    pred = pressure(wave, __import__("round5_pcs_chain").pcs_to_dv_coeff(model, C_MAIN)).copy()
    resid = pred - obs

    # spectra on default FFT padding and on raw record grid
    nfft_def = default_nfft(obs.shape[0])
    freq_def = fft.rfftfreq(nfft_def, DT)
    power_obs = np.mean(np.abs(fft.rfft(obs.astype(np.float64), n=nfft_def, axis=0)) ** 2, axis=1)
    power_res = np.mean(np.abs(fft.rfft(resid.astype(np.float64), n=nfft_def, axis=0)) ** 2, axis=1)
    spec_src = np.abs(fft.rfft(w, n=nfft_def)) / max(np.max(np.abs(fft.rfft(w, n=nfft_def))), 1e-30)
    power_src = spec_src ** 2
    freq_raw = fft.rfftfreq(obs.shape[0], DT)
    power_obs_raw = np.mean(np.abs(fft.rfft(obs.astype(np.float64), axis=0)) ** 2, axis=1)
    band_info = {
        "raw_record_fft_bins": int(len(freq_raw)),
        "raw_df_Hz": float(1.0 / (obs.shape[0] * DT)),
        "default_nfft": int(nfft_def),
        "default_df_Hz": float(freq_def[1] - freq_def[0]),
        "zero_padding_note": "zero padding increases bin count only; independent "
                             "resolution remains 1/0.8s = 1.25 Hz",
        "source_amplitude_spectrum_band_power_fraction": band_fractions(power_src, freq_def),
        "observation_spectrum_band_power_fraction": band_fractions(power_obs, freq_def),
        "residual_R2_spectrum_band_power_fraction": band_fractions(power_res, freq_def),
        "observation_raw_record_band_power_fraction": band_fractions(power_obs_raw, freq_raw),
        "source_amplitude_at_diagnostic_freqs": {
            f"{f:g}Hz": float(spec_src[int(np.argmin(np.abs(freq_def - f)))])
            for f in [1.25, 2.5, 3.75, 5, 7.5, 10, 12.5, 15, 20, 25, 30, 40, 55]},
    }

    # per-shot spectrum/energy audit raw and filtered candidates
    shot_ids = np.repeat(np.arange(7), 288)
    per_shot = []
    for s in range(7):
        sel = shot_ids == s
        eo = float(np.sum(obs[:, sel].astype(np.float64) ** 2))
        er = float(np.sum(resid[:, sel].astype(np.float64) ** 2))
        rs = fft.rfft(obs[:, sel].astype(np.float64), n=nfft_def, axis=0)
        rr = fft.rfft(resid[:, sel].astype(np.float64), n=nfft_def, axis=0)
        low_obs = float(np.sum(np.mean(np.abs(rs)**2, axis=1)[freq_def <= 10] *
                               len(rs)) if False else 0.0)
        # energy below 10 Hz via parseval on padded FFT (approximate; report fractions)
        po = np.mean(np.abs(rs)**2, axis=1); pr = np.mean(np.abs(rr)**2, axis=1)
        per_shot.append({
            "shot": s, "obs_energy": eo, "residual_energy_R2": er,
            "obs_energy_fraction_below_5Hz": float(po[freq_def <= 5].sum() / max(po.sum(), 1e-30)),
            "obs_energy_fraction_below_10Hz": float(po[freq_def <= 10].sum() / max(po.sum(), 1e-30)),
            "residual_energy_fraction_below_10Hz": float(pr[freq_def <= 10].sum() / max(pr.sum(), 1e-30)),
            "source_shot_x_m": float(sources[s, 0]),
        })

    # gain / filter configurations on fixed R2 residual and obs
    gain_rows = []
    configs = []
    for cutoff in (8.0, 10.0, 12.0, 20.0, 25.0, 35.0, 40.0, 55.0):
        for variant, eps, floor in [
            ("raw", 0.01, 0.01),
            ("sqrt", 0.01, 0.01),
            ("deconv", 0.01, 0.01),
            ("wiener", 0.01, 0.01),
            ("wiener", 0.03, 0.01),
            ("wiener", 0.1, 0.01),
            ("invsqrt", 0.01, 0.01),
            ("invsqrt", 0.03, 0.01),
            ("invsqrt", 0.1, 0.01),
        ]:
            configs.append((cutoff, variant, eps, floor, 2.0, 2.0))
    # focused sweep on fmin/cutoff at deconv
    for fmin in (2.0, 3.0, 4.0):
        configs.append((10.0, "deconv", 0.01, 0.01, fmin, 2.0))
    for cutoff in (8.0, 10.0, 12.0):
        configs.append((cutoff, "deconv", 0.01, 0.01, 2.0, 2.0))
    seen = set()
    for cutoff, variant, eps, floor, fmin, fx in configs:
        key = (cutoff, variant, eps, floor, fmin, fx)
        if key in seen:
            continue
        seen.add(key)
        gain, gmeta = build_gain(source, nfft_def, cutoff, variant, eps, floor,
                                 100.0, fmin, fx)
        pipe = Pipeline(obs.shape[0], cutoff, gain, variant=variant,
                        eps=eps, floor=floor, nfft=nfft_def)
        z_obs = pipe.forward(obs).astype(np.float64)
        z_res = pipe.forward(resid).astype(np.float64)
        E = float(np.sum(z_obs ** 2))
        Eres = float(np.sum(z_res ** 2))
        per_shot_e = []
        for s in range(7):
            sel = shot_ids == s
            es = float(np.sum(z_obs[:, sel] ** 2))
            rs = float(np.sum(z_res[:, sel] ** 2))
            per_shot_e.append({"shot": s, "filtered_obs_energy": es,
                               "filtered_res_energy": rs,
                               "norm_residual": float(0.5 * rs / max(es, 1e-30))})
        # separate LP-only energy for normalisation reference
        rows = {
            "cutoff_Hz": cutoff, "variant": variant, "eps": eps, "floor": floor,
            "fmin_Hz": fmin, "fmax_extra_Hz": fx,
            "gain_max": gmeta["gain_max"], "gain_median": gmeta["gain_median"],
            "filtered_obs_energy": E, "unfiltered_obs_energy": float(np.sum(obs.astype(np.float64)**2)),
            "filtered_residual_energy_R2": Eres,
            "normalized_data_loss_R2": float(0.5 * Eres / max(E, 1e-30)),
            "normalized_data_loss_raw_all_shots": float(0.5 * np.sum(resid.astype(np.float64)**2) /
                                                         max(np.sum(obs.astype(np.float64)**2), 1e-30)),
        }
        rows["per_shot"] = per_shot_e
        gain_rows.append(rows)

    # window/pad/demean sensitivity on fixed R2 residual, same cutoff 10 deconv
    sensitivity = []
    for nfft in sorted(set([int(obs.shape[0]), default_nfft(obs.shape[0]), 2048, 4096])):
        for taper in (0.0, 0.05, 0.10):
            for demean in (False, True):
                for variant, eps in [("deconv", 0.01), ("wiener", 0.03), ("raw", 0.01)]:
                    gain, gm = build_gain(source, nfft, 10.0, variant, eps, 0.01, 100.0, 2.0, 2.0)
                    pipe = Pipeline(obs.shape[0], 10.0, gain, variant=variant,
                                    eps=eps, floor=0.01, taper_frac=taper,
                                    demean=demean, nfft=nfft)
                    zo = pipe.forward(obs).astype(np.float64)
                    zr = pipe.forward(resid).astype(np.float64)
                    E = float(np.sum(zo ** 2)); Er = float(np.sum(zr ** 2))
                    # endpoint residual energy fraction near first/last 5%
                    nedge = max(1, int(0.05 * obs.shape[0]))
                    edge_energy = float(np.sum(zr[:nedge] ** 2) + np.sum(zr[-nedge:] ** 2))
                    sensitivity.append({
                        "nfft": int(nfft), "df_Hz": float(1.0 / (nfft * DT)),
                        "taper_frac": taper, "demean": demean,
                        "variant": variant, "eps": eps, "gain_max": gm["gain_max"],
                        "filtered_obs_energy": E, "filtered_residual_energy_R2": Er,
                        "normalized_data_loss_R2": float(0.5 * Er / max(E, 1e-30)),
                        "filtered_residual_edge5pct_energy_fraction": float(edge_energy / max(Er, 1e-30)),
                    })

    # pipeline adjoint dot tests and full objective directional checks
    adj_checks = pipeline_adjoint_check()
    fd_checks = []
    if args.fd_check:
        grid = make_grid_from_token("1x10", "linear", 0.1, 1.0)
        mask, _ = make_trace_mask(())
        for variant, eps, taper, demean, nfft in [
            ("deconv", 0.01, 0.0, False, nfft_def),
            ("wiener", 0.03, 0.05, True, nfft_def),
            ("invsqrt", 0.03, 0.10, True, 2048),
        ]:
            gain, gm = build_gain(source, nfft, 10.0, variant, eps, 0.01, 100.0, 2.0, 2.0)
            obj = Round9Objective(grid, wave, obs, [10.0], mask=mask)
            obj.set_linear([10.0], [1.0], [gain], [variant], [gm],
                           taper_frac=taper, demean=demean, nfft=nfft)
            y = grid.project(m0)
            chk = check_directional(obj, y, h_values=(3e-4, 1e-4), seed=901)
            fd_checks.append({
                "variant": variant, "eps": eps, "taper_frac": taper,
                "demean": demean, "nfft": int(nfft), "check": chk,
                "max_relative": float(max((r["relative"] for r in chk["checks"]), default=0.0)),
                "all_sign_agree": bool(all(r["sign_agree"] for r in chk["checks"])),
                "normalized_data_loss_M0": float(obj.value(y)),
            })

    # spectra CSV (subset of frequencies for plotting/audit)
    spec_rows = []
    for i in range(0, len(freq_def), max(1, len(freq_def) // 250)):
        spec_rows.append({"freq_Hz": float(freq_def[i]),
                          "source_amp_norm": float(spec_src[i]),
                          "source_power_norm": float(power_src[i]),
                          "obs_power_mean": float(power_obs[i]),
                          "residual_R2_power_mean": float(power_res[i])})
    save_csv(out / "spectra.csv", spec_rows)
    summary = {
        "source_injection_audit": source_info,
        "observation_meta": {k: v for k, v in obs_meta.items()
                             if k in ("fdom_Hz", "duration_s", "vp_mu_coeff_observation",
                                      "obs_sha256", "wavelet", "gather")},
        "band_energy_audit": band_info,
        "per_shot_R2_audit": per_shot,
        "filter_gain_and_energy_audit": gain_rows,
        "window_pad_demean_fixed_R2_sensitivity": sensitivity,
        "pipeline_adjoint_dot_tests": adj_checks,
        "objective_directional_checks": fd_checks,
        "model_used_for_residual": str(args.model),
        "elapsed_s": float(__import__("time").perf_counter() - t0),
        "complete": True,
    }
    save_json(out / "spectral_audit.json", summary)
    print(f"spectral audit done: {len(gain_rows)} gain rows, {len(sensitivity)} "
          f"window/pad/demean rows, {len(fd_checks)} FD checks", flush=True)
    for row in adj_checks:
        print("adjoint dot", row["config"], "rel", f"{row['relative_error']:.3e}")
    if fd_checks:
        for r in fd_checks:
            print("FD", r["variant"], r["taper_frac"], r["demean"],
                  "max_rel", f"{r.get('max_relative', 0.0):.3e}",
                  "signs", r.get("all_sign_agree"))


if __name__ == "__main__":
    main()
