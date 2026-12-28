#!/usr/bin/env python3
"""Round 3-1 low-frequency / cycle-skipping diagnostics for layered PCS baseline.

Computes and plots:
  * actual 30 Hz Ricker wavelet spectrum and shot-gather spectrum,
  * exact low-pass-filtered energy fractions for each Butterworth cutoff,
  * effective dominant frequency and half-period of filtered wavelets,
  * initial-model vs observed representative traces and cross-correlation lags
    for surface / left-well / right-well receivers,
  * 2--5 Hz information content (energy fraction, record-length resolution).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import correlate, correlation_lags

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(MON))

from PyFWI import acquisition  # noqa: E402
from case import DT, PCS_KEYS, layered_models, pcs_to_dv  # noqa: E402
from invert import Lowpass, pressure  # noqa: E402
from round3_run import build_wave  # noqa: E402

CUTOFFS = [2, 3, 5, 8, 10, 15, 20, 25, 35, 40, 55]


def spectrum_stats(x, dt, nfft=16384, fmin=0.05):
    """Return frequencies, power spectrum and effective frequency metrics."""
    x = np.asarray(x, dtype=np.float64).ravel()
    spec = np.fft.rfft(x, n=nfft)
    power = np.abs(spec) ** 2
    freq = np.fft.rfftfreq(nfft, dt)
    mask = freq >= fmin
    peak = float(freq[mask][np.argmax(power[mask])]) if np.any(mask) else 0.0
    total = float(power.sum())
    centroid = float((freq * power).sum() / total) if total > 0 else 0.0
    rms = float(np.sqrt((freq**2 * power).sum() / total)) if total > 0 else 0.0
    return freq, power, {"peak_hz": peak, "centroid_hz": centroid,
                         "rms_hz": rms, "total_power": total}


def filtered_energy_fraction(data, cutoff, nt):
    """Energy ratio after the exact zero-phase Butterworth operator in invert.py."""
    if cutoff is None:
        return 1.0
    lp = Lowpass(nt, cutoff)
    filtered = lp.apply(data)
    denom = float(np.sum(np.asarray(data, dtype=np.float64) ** 2))
    numer = float(np.sum(np.asarray(filtered, dtype=np.float64) ** 2))
    return numer / denom if denom > 0 else 0.0


def band_fraction(freq, power, lo, hi):
    total = float(power[(freq >= 0) & (freq <= 500)].sum())
    mask = (freq >= lo) & (freq < hi)
    return float(power[mask].sum() / total) if total > 0 else 0.0


def trace_metrics(initial, observed, dt, max_lag_s=None):
    """Peak arrival times and cross-correlation lag.

    lag > 0 means observed is delayed relative to initial (same sign convention
    as t_peak_obs - t_peak_init).
    """
    initial = np.asarray(initial, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    ni, no = float(np.linalg.norm(initial)), float(np.linalg.norm(observed))
    t_peak_init = float(np.argmax(np.abs(initial)) * dt)
    t_peak_obs = float(np.argmax(np.abs(observed)) * dt)
    if ni == 0 or no == 0:
        return {"t_peak_init_s": t_peak_init, "t_peak_obs_s": t_peak_obs,
                "peak_time_diff_s": t_peak_obs - t_peak_init,
                "xcorr_lag_s": float("nan"), "xcorr_max": 0.0}
    corr = correlate(observed, initial, mode="full", method="fft")
    lags = correlation_lags(len(observed), len(initial), mode="full") * dt
    if max_lag_s is not None:
        keep = np.abs(lags) <= max_lag_s
        corr, lags = corr[keep], lags[keep]
    k = int(np.argmax(corr))
    return {"t_peak_init_s": t_peak_init, "t_peak_obs_s": t_peak_obs,
            "peak_time_diff_s": t_peak_obs - t_peak_init,
            "xcorr_lag_s": float(lags[k]),
            "xcorr_max": float(corr[k] / (ni * no))}


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0}
    return {"n": int(values.size), "median": float(np.median(values)),
            "mean": float(np.mean(values)),
            "p05": float(np.percentile(values, 5)),
            "p95": float(np.percentile(values, 95)),
            "min": float(np.min(values)), "max": float(np.max(values))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=MON / "results_round3" / "lowfreq")
    ap.add_argument("--device", default="0:1")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    wave, pcs, elastic, initial_pcs, parameters, sources, receivers, nr_surface, nr_well, source = build_wave(args.device)
    nt = wave.nt_ext
    shape = pcs[0]["phi"].shape
    nr, ns = wave.nr, 7
    obs = pressure(wave, pcs_to_dv(pcs[0]))
    init_obs = pressure(wave, pcs_to_dv(initial_pcs))
    obs3 = np.reshape(obs, (nt, nr, ns), order="F")
    init3 = np.reshape(init_obs, (nt, nr, ns), order="F")

    # --- actual wavelet ---
    wt = np.asarray(source.t, dtype=np.float64)
    ww = np.asarray(source.w, dtype=np.float64)
    # Embed wavelet in a 0.8 s trace so the exact Lowpass operator is used.
    wpad = np.zeros((nt, 1), dtype=np.float64)
    start = 100
    wpad[start:start + len(ww), 0] = ww
    wfreq, wpower, wstats = spectrum_stats(wpad[:, 0], DT)

    # --- shot gather spectrum (all traces, zero padded) ---
    nfft = 16384
    G = np.fft.rfft(obs, n=nfft, axis=0)
    gfreq = np.fft.rfftfreq(nfft, DT)
    gpower = np.mean(np.abs(G) ** 2, axis=1)
    gstats = spectrum_stats(obs[:, 0], DT, nfft=nfft)  # only for signature
    gtotal = float(gpower.sum())

    # Receiver blocks in acquisition order.
    blocks = {
        "surface": slice(nr_well, nr_well + nr_surface),
        "left_well": slice(0, nr_well),
        "right_well": slice(nr_well + nr_surface, nr_well + nr_surface + nr_well),
    }
    # Energy fractions by exact Lowpass operator.
    cut_rows = []
    for cutoff in CUTOFFS:
        lp_w = Lowpass(nt, cutoff).apply(wpad)[:, 0]
        wf, wp, ws = spectrum_stats(lp_w, DT)
        # observed gather filtered energy / total
        obs_fraction = filtered_energy_fraction(obs, cutoff, nt)
        # wavelet filtered peak/effective frequency
        w_fraction = filtered_energy_fraction(wpad, cutoff, nt)
        # gather filtered peak/centroid
        _, gp, gs = spectrum_stats(np.asarray(Lowpass(nt, cutoff).apply(obs)[:, 0], dtype=np.float64), DT)
        cut_rows.append({
            "cutoff_Hz": cutoff,
            "wavelet_spectral_le_cutoff": float(wpower[wfreq <= cutoff].sum() / wstats["total_power"]),
            "gather_spectral_le_cutoff": float(gpower[gfreq <= cutoff].sum() / gtotal),
            "wavelet_filtered_energy_fraction": w_fraction,
            "gather_filtered_energy_fraction": obs_fraction,
            "wavelet_filtered_peak_hz": ws["peak_hz"],
            "wavelet_filtered_centroid_hz": ws["centroid_hz"],
            "wavelet_filtered_rms_hz": ws["rms_hz"],
            "gather_filtered_first_trace_peak_hz": gs["peak_hz"],
            "half_period_from_filtered_peak_s": 0.5 / ws["peak_hz"] if ws["peak_hz"] > 0 else None,
        })

    # Incremental bands between successive cutoffs (energy fraction of gather).
    band_rows = []
    prev = 0.0
    for row in cut_rows:
        c = row["cutoff_Hz"]
        band_rows.append({
            "band_Hz": f"{prev:g}-{c:g}",
            "spectral_fraction_gather": float(gpower[(gfreq >= prev) & (gfreq < c)].sum() / gtotal),
            "spectral_fraction_wavelet": float(wpower[(wfreq >= prev) & (wfreq < c)].sum() / wstats["total_power"]),
            "cumulative_filtered_gather_energy": row["gather_filtered_energy_fraction"],
        })
        prev = c

    # --- representative traces ---
    # central shot index 3 (source x=480 m)
    shot = 3
    # surface receiver with moderate offset (x=730 m) and wells nearest z=500 m
    def surface_index():
        x = receivers[blocks["surface"], 0]
        return int(nr_well + np.argmin(np.abs(x - 730.0)))
    def well_index(sl):
        idx = np.arange(nr)[sl]
        z = receivers[idx, 1]
        return int(idx[np.argmin(np.abs(z - 500.0))])

    rep = {
        "surface": surface_index(),
        "left_well": well_index(blocks["left_well"]),
        "right_well": well_index(blocks["right_well"]),
    }

    # Per-trace lag metrics for all traces and representative traces, with and
    # without low-pass filtering.
    trace_summary = []
    rep_rows = []
    all_cutoffs = [None] + CUTOFFS
    eff_peak = {None: wstats["peak_hz"]}
    for row in cut_rows:
        eff_peak[row["cutoff_Hz"]] = row["wavelet_filtered_peak_hz"]

    for cutoff in all_cutoffs:
        if cutoff is None:
            ini = init3
            ob = obs3
            f_eff = wstats["peak_hz"]
        else:
            lp = Lowpass(nt, cutoff)
            ini = np.reshape(lp.apply(init_obs), (nt, nr, ns), order="F")
            ob = np.reshape(lp.apply(obs), (nt, nr, ns), order="F")
            f_eff = float(eff_peak[cutoff])
        half = 0.5 / f_eff if f_eff > 0 else float("inf")
        for name, sl in blocks.items():
            idx = np.arange(nr)[sl]
            lags, peak_diffs, xmax = [], [], []
            for s in range(ns):
                for r in idx:
                    m = trace_metrics(ini[:, r, s], ob[:, r, s], DT)
                    lags.append(m["xcorr_lag_s"])
                    peak_diffs.append(m["peak_time_diff_s"])
                    xmax.append(m["xcorr_max"])
            lags_arr = np.asarray(lags, dtype=np.float64)
            peak_arr = np.asarray(peak_diffs, dtype=np.float64)
            # Only traces with meaningful correlation energy should count for risk.
            valid = np.isfinite(lags_arr)
            ring = {
                "cutoff_Hz": "unfiltered" if cutoff is None else cutoff,
                "category": name,
                "n_traces": int(lags_arr.size),
                "effective_peak_hz": f_eff,
                "half_period_s": half,
                "abs_lag_s": summarize(np.abs(lags_arr[valid])),
                "peak_time_diff_s": summarize(peak_arr[valid]),
                "xcorr_max": summarize(np.asarray(xmax)[valid]),
                "fraction_abs_lag_gt_half_period": float(
                    np.mean(np.abs(lags_arr[valid]) > half)) if np.any(valid) else None,
            }
            trace_summary.append(ring)
        if cutoff is not None:
            for name, idx in rep.items():
                r = idx
                # representative trace metrics for this cutoff
                pass

    # Representative trace rows (all cutoffs, central shot)
    rep_details = []
    for cutoff in all_cutoffs:
        if cutoff is None:
            ini = init3
            ob = obs3
            f_eff = wstats["peak_hz"]
        else:
            lp = Lowpass(nt, cutoff)
            ini = np.reshape(lp.apply(init_obs), (nt, nr, ns), order="F")
            ob = np.reshape(lp.apply(obs), (nt, nr, ns), order="F")
            f_eff = float(eff_peak[cutoff])
        half = 0.5 / f_eff if f_eff > 0 else float("inf")
        for name, r in rep.items():
            x = receivers[r]
            m = trace_metrics(ini[:, r, shot], ob[:, r, shot], DT)
            m.update({"cutoff_Hz": "unfiltered" if cutoff is None else cutoff,
                      "category": name, "shot": shot, "receiver_index": int(r),
                      "x_m": float(x[0]), "z_m": float(x[1]),
                      "effective_peak_hz": f_eff, "half_period_s": half,
                      "abs_lag_gt_half_period": bool(abs(m["xcorr_lag_s"]) > half)})
            rep_details.append(m)

    # --- 2-5 Hz information audit ---
    lo_hi = {
        "record_length_s": float((nt - 1) * DT),
        "frequency_resolution_hz": float(1.0 / ((nt - 1) * DT)),
        "wavelet_duration_s": float(wt[-1] - wt[0]),
        "wavelet_samples": int(len(wt)),
        "wavelet_peak_hz": wstats["peak_hz"],
        "wavelet_centroid_hz": wstats["centroid_hz"],
        "wavelet_rms_hz": wstats["rms_hz"],
        "wavelet_spectral_fraction_2_5Hz": band_fraction(wfreq, wpower, 2.0, 5.0),
        "wavelet_spectral_fraction_le_5Hz": float(wpower[wfreq <= 5].sum() / wstats["total_power"]),
        "gather_spectral_fraction_2_5Hz": band_fraction(gfreq, gpower, 2.0, 5.0),
        "gather_spectral_fraction_le_5Hz": float(gpower[gfreq <= 5].sum() / gtotal),
        "gather_filtered_energy_fraction_2Hz": next(r["gather_filtered_energy_fraction"] for r in cut_rows if r["cutoff_Hz"] == 2),
        "gather_filtered_energy_fraction_5Hz": next(r["gather_filtered_energy_fraction"] for r in cut_rows if r["cutoff_Hz"] == 5),
        "wavelet_filtered_energy_fraction_2Hz": next(r["wavelet_filtered_energy_fraction"] for r in cut_rows if r["cutoff_Hz"] == 2),
        "wavelet_filtered_energy_fraction_5Hz": next(r["wavelet_filtered_energy_fraction"] for r in cut_rows if r["cutoff_Hz"] == 5),
        "filtered_gather_peak_hz_2Hz": next(r["gather_filtered_first_trace_peak_hz"] for r in cut_rows if r["cutoff_Hz"] == 2),
        "filtered_gather_peak_hz_5Hz": next(r["gather_filtered_first_trace_peak_hz"] for r in cut_rows if r["cutoff_Hz"] == 5),
    }

    # Save CSVs / JSON.
    with (out / "lowpass_energy.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cut_rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(cut_rows)
    with (out / "band_energy.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(band_rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(band_rows)
    with (out / "trace_lag_summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["cutoff_Hz", "category", "n_traces", "effective_peak_hz", "half_period_s",
                  "fraction_abs_lag_gt_half_period", "median_abs_lag_s", "p95_abs_lag_s",
                  "median_peak_diff_s", "median_xcorr_max"]
        w = csv.writer(f, lineterminator="\n"); w.writerow(fields)
        for row in trace_summary:
            w.writerow([row["cutoff_Hz"], row["category"], row["n_traces"],
                        row["effective_peak_hz"], row["half_period_s"],
                        row["fraction_abs_lag_gt_half_period"],
                        row["abs_lag_s"].get("median"), row["abs_lag_s"].get("p95"),
                        row["peak_time_diff_s"].get("median"),
                        row["xcorr_max"].get("median")])
    with (out / "representative_traces.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["cutoff_Hz", "category", "shot", "receiver_index", "x_m", "z_m",
                  "t_peak_init_s", "t_peak_obs_s", "peak_time_diff_s",
                  "xcorr_lag_s", "xcorr_max", "effective_peak_hz", "half_period_s",
                  "abs_lag_gt_half_period"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader(); w.writerows(rep_details)
    result = {
        "version": "round3_lowfreq_v1",
        "device": args.device,
        "wavelet_stats": wstats,
        "gather_stats": {"peak_hz": float(gfreq[np.argmax(gpower)]),
                         "centroid_hz": float((gfreq * gpower).sum() / gtotal),
                         "total_power": gtotal},
        "lowpass_table": cut_rows,
        "band_table": band_rows,
        "trace_summary": trace_summary,
        "representative": rep_details,
        "two_to_five_hz": lo_hi,
        "representative_receivers": {k: {"index": v, "x_m": float(receivers[v, 0]),
                                         "z_m": float(receivers[v, 1])}
                                     for k, v in rep.items()},
    }
    (out / "lowfreq_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")

    # --- Figure 1: wavelet and gather spectra + energy fractions ---
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2), layout="constrained")
    ax = axes[0, 0]
    ax.plot(wt * 1000, ww, "k-", lw=1.2)
    ax.set_title("Actual source wavelet (30 Hz Ricker)")
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Amplitude"); ax.grid(alpha=.3)
    ax = axes[0, 1]
    maskw = wfreq <= 100
    maskg = gfreq <= 100
    ax.semilogy(wfreq[maskw], wpower[maskw] / wpower.max(), "k-", label="Wavelet")
    ax.semilogy(gfreq[maskg], gpower[maskg] / gpower.max(), "C0-", lw=1.0, label="Gather (mean)")
    for c in CUTOFFS:
        ax.axvline(c, color=".7", lw=.5)
    ax.set_xlim(0, 100); ax.set_ylim(1e-8, 2)
    ax.set_title("Normalized power spectra and low-pass cutoffs")
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Normalized power"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax = axes[1, 0]
    cs = [r["cutoff_Hz"] for r in cut_rows]
    ax.semilogy(cs, [r["gather_filtered_energy_fraction"] for r in cut_rows], "o-", label="Gather (time-domain exact filter)")
    ax.semilogy(cs, [r["wavelet_filtered_energy_fraction"] for r in cut_rows], "s-", label="Wavelet (time-domain exact filter)")
    ax.semilogy(cs, [max(r["wavelet_spectral_le_cutoff"], 1e-29) for r in cut_rows], "d--", label="Wavelet spectral ≤ cutoff")
    ax.semilogy(cs, [max(r["gather_spectral_le_cutoff"], 1e-29) for r in cut_rows], "v--", label="Gather spectral ≤ cutoff")
    ax.set_title("Low-pass energy fraction"); ax.set_xlabel("Cutoff (Hz)"); ax.set_ylabel("Energy fraction")
    ax.set_ylim(1e-8, 2); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7)
    ax = axes[1, 1]
    ax.plot(cs, [r["wavelet_filtered_peak_hz"] for r in cut_rows], "o-", label="Filtered wavelet peak")
    ax.plot(cs, [r["wavelet_filtered_centroid_hz"] for r in cut_rows], "s--", label="Filtered wavelet centroid")
    ax.plot(cs, [r["gather_filtered_first_trace_peak_hz"] for r in cut_rows], "^-", label="Filtered trace peak")
    ax.plot(cs, cs, "k:", lw=.8, label="Cutoff = dominant (not assumed)")
    ax.set_title("Effective dominant frequency of filtered data")
    ax.set_xlabel("Cutoff (Hz)"); ax.set_ylabel("Frequency (Hz)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.savefig(out / "lowfreq_spectra.png", dpi=190)
    fig.savefig(out / "lowfreq_spectra.pdf")
    plt.close(fig)

    # --- Figure 2: representative traces ---
    show_cutoffs = [None, 10, 5]
    show_ini = {}
    show_obs = {}
    for cutoff in show_cutoffs:
        if cutoff is None:
            show_ini[cutoff] = init3
            show_obs[cutoff] = obs3
        else:
            lp = Lowpass(nt, cutoff)
            show_ini[cutoff] = np.reshape(lp.apply(init_obs), (nt, nr, ns), order="F")
            show_obs[cutoff] = np.reshape(lp.apply(obs), (nt, nr, ns), order="F")
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 8.2), layout="constrained")
    t = np.arange(nt) * DT
    rep_list = [("surface", rep["surface"]), ("left_well", rep["left_well"]), ("right_well", rep["right_well"])]
    for i, (name, r) in enumerate(rep_list):
        for j, cutoff in enumerate(show_cutoffs):
            ax = axes[i, j]
            ini = show_ini[cutoff][:, r, shot]
            ob = show_obs[cutoff][:, r, shot]
            scale = max(float(np.max(np.abs(ini))), float(np.max(np.abs(ob))), 1e-30)
            m = trace_metrics(ini, ob, DT)
            ax.plot(t, ini / scale, "k--", lw=.9, label="Initial")
            ax.plot(t, ob / scale, "C3-", lw=.9, label="Observed")
            f_eff = wstats["peak_hz"] if cutoff is None else next(x["wavelet_filtered_peak_hz"] for x in cut_rows if x["cutoff_Hz"] == cutoff)
            half = 0.5 / f_eff if f_eff > 0 else float("inf")
            ax.set_title(f"{name} x={receivers[r,0]:.0f} z={receivers[r,1]:.0f} m\n"
                         f"{'unfiltered' if cutoff is None else str(cutoff)+' Hz'}: "
                         f"lag={m['xcorr_lag_s']*1e3:+.1f} ms, half-period={half*1e3:.1f} ms",
                         fontsize=8)
            ax.set_xlabel("Time (s)"); ax.set_ylabel("Norm. amplitude")
            ax.grid(alpha=.25)
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.savefig(out / "representative_traces.png", dpi=190)
    fig.savefig(out / "representative_traces.pdf")
    plt.close(fig)

    print(json.dumps({"two_to_five_hz": lo_hi,
                      "wavelet_stats": wstats,
                      "gather_peak_centroid": [result["gather_stats"]["peak_hz"],
                                               result["gather_stats"]["centroid_hz"]]},
                     indent=2), flush=True)
    print("Wrote", out, flush=True)


if __name__ == "__main__":
    main()
