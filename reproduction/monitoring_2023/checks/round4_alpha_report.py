#!/usr/bin/env python3
"""Round 4 initial-model sensitivity (alpha) diagnostics and well-trace lag."""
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
sys.path.insert(0, str(HERE))

from case import DT, PCS_KEYS, PCS_LIMITS, DV_KEYS, pcs_to_dv  # noqa: E402
from invert import pressure  # noqa: E402
from round4_common import BandObjective, build_wave  # noqa: E402

LAYERS = (("top", slice(0, 37)), ("middle", slice(37, 65)), ("deep", slice(65, 100)))
HALF_PERIOD_S = 0.5 / 29.96826171875


def rms(a):
    a = np.asarray(a, dtype=np.float64)
    return float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0


def display_model(model):
    dv = pcs_to_dv(model)
    out = {k: np.asarray(model[k], dtype=np.float64) for k in PCS_KEYS}
    for k in DV_KEYS:
        out[k] = np.asarray(dv[k], dtype=np.float64) / 1000.0
    return out


def load_npz(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def trace_lag(initial, observed):
    initial = np.asarray(initial, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    ni, no = float(np.linalg.norm(initial)), float(np.linalg.norm(observed))
    tpi = float(np.argmax(np.abs(initial)) * DT)
    tpo = float(np.argmax(np.abs(observed)) * DT)
    if ni == 0 or no == 0:
        return {"lag": float("nan"), "peak_diff": tpo - tpi, "xmax": 0.0}
    corr = correlate(observed, initial, mode="full", method="fft")
    lags = correlation_lags(len(observed), len(initial), mode="full") * DT
    k = int(np.argmax(corr))
    return {"lag": float(lags[k]), "peak_diff": tpo - tpi,
            "xmax": float(corr[k] / (ni * no))}


def well_lag_stats(est_data, obs_data, nr, ns, n_well, n_surface):
    est = np.reshape(est_data, (est_data.shape[0], nr, ns), order="F")
    obs = np.reshape(obs_data, (obs_data.shape[0], nr, ns), order="F")
    indices = list(range(0, n_well)) + list(range(n_well + n_surface,
                                                  n_well + n_surface + n_well))
    lags, peaks = [], []
    for s in range(ns):
        for r in indices:
            m = trace_lag(est[:, r, s], obs[:, r, s])
            lags.append(m["lag"])
            peaks.append(m["peak_diff"])
    lags = np.asarray(lags, dtype=np.float64)
    peaks = np.asarray(peaks, dtype=np.float64)
    lags = lags[np.isfinite(lags)]
    return {
        "n_traces": int(lags.size),
        "median_abs_lag_s": float(np.median(np.abs(lags))) if lags.size else None,
        "p95_abs_lag_s": float(np.percentile(np.abs(lags), 95)) if lags.size else None,
        "median_signed_lag_s": float(np.median(lags)) if lags.size else None,
        "fraction_gt_half_cycle": float(np.mean(np.abs(lags) > HALF_PERIOD_S)) if lags.size else None,
        "median_peak_time_diff_s": float(np.nanmedian(peaks)) if peaks.size else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path,
                    default=MON / "results_round4" / "manifest.json")
    ap.add_argument("--out", type=Path, default=MON / "results_round4")
    ap.add_argument("--device", default="0:1")
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    out = args.out
    figdir = out / "figures"
    tabledir = out / "tables"
    figdir.mkdir(parents=True, exist_ok=True)
    tabledir.mkdir(parents=True, exist_ok=True)
    wave, pcs, elastic, uniform_init, params, sources, receivers, nrs, nrw, source = build_wave(
        args.device, energy_balancing_kernel=False)
    nr, ns = wave.nr, int(wave.ns)
    truth_pcs = {k: np.asarray(pcs[0][k], dtype=np.float64) for k in PCS_KEYS}
    truth_disp = display_model(truth_pcs)
    obs = pressure(wave, pcs_to_dv(truth_pcs))
    entries = [e for e in manifest if e.get("alpha_report", False)]
    rows = []
    layer_rows = []
    for entry in entries:
        label = entry["label"]
        run_dir = (REPO / entry["run"]).resolve()
        models = load_npz(run_dir / "models.npz")
        start = {k: np.asarray(models[f"start_pcs_{k}"], dtype=np.float64) for k in PCS_KEYS}
        final = load_npz(run_dir / "pcs_staged" / "final.npz")
        final = {k: np.asarray(final[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}
        start_disp = display_model(start)
        final_disp = display_model(final)
        # well trace bias initial/final
        init_data = pressure(wave, pcs_to_dv(start))
        final_data = pressure(wave, pcs_to_dv(final))
        init_lag = well_lag_stats(init_data, obs, nr, ns, nrw, nrs)
        final_lag = well_lag_stats(final_data, obs, nr, ns, nrw, nrs)
        # initial deep-layer gradient cosine vs true correction (10 Hz unified)
        obj = BandObjective(wave, obs, start, list(PCS_KEYS),
                            {k: np.ones(start[k].shape, dtype=np.float64) for k in PCS_KEYS},
                            10.0, tikhonov_x=0.01, reg_scope="unified")
        y0 = obj.pack(start)
        loss0, grad_y, det = obj.evaluate(y0)
        size = int(np.prod(start["phi"].shape))
        blocks = grad_y.reshape(len(PCS_KEYS), *start["phi"].shape)
        cosines = {}
        g_scaled_list, e_scaled_list = [], []
        for i, key in enumerate(PCS_KEYS):
            g = blocks[i][65:]
            e = (truth_pcs[key] - start[key])[65:]
            gn, en = float(np.linalg.norm(g)), float(np.linalg.norm(e))
            cosines[key] = float(np.sum((-g) * e) / (gn * en)) if gn * en > 0 else None
            rng_k = PCS_LIMITS[i][1] - PCS_LIMITS[i][0]
            g_scaled_list.append((g * rng_k).ravel())
            e_scaled_list.append((e / rng_k).ravel())
        gs = np.concatenate(g_scaled_list)
        es = np.concatenate(e_scaled_list)
        cos_combined = float(np.sum((-gs) * es) / (np.linalg.norm(gs) * np.linalg.norm(es))) \
            if np.linalg.norm(gs) * np.linalg.norm(es) > 0 else None
        row = {
            "label": label, "mode": entry.get("mode", "alpha"),
            "alpha": entry.get("alpha_value"),
            "diagnostic": entry.get("diagnostic", False),
            "initial_unified_10Hz": float(loss0),
            "initial_deep_cos_phi": cosines["phi"],
            "initial_deep_cos_cc": cosines["cc"],
            "initial_deep_cos_sw": cosines["sw"],
            "initial_deep_cos_combined": cos_combined,
        }
        for layer_name, sl in LAYERS:
            for key in PCS_KEYS:
                init_r = rms(start_disp[key][sl] - truth_disp[key][sl])
                final_r = rms(final_disp[key][sl] - truth_disp[key][sl])
                row[f"initial_{key}_{layer_name}_rmse"] = init_r
                row[f"final_{key}_{layer_name}_rmse"] = final_r
                layer_rows.append({
                    "label": label, "mode": entry.get("mode", "alpha"),
                    "alpha": entry.get("alpha_value"), "diagnostic": entry.get("diagnostic", False),
                    "param": key, "layer": layer_name,
                    "initial_rmse": init_r, "final_rmse": final_r,
                    "delta_rmse": final_r - init_r,
                    "relative_reduction": ((init_r - final_r) / init_r) if init_r > 1e-12 else None,
                })
            est = final_disp["sw"][sl]
            tru = truth_disp["sw"][sl]
            row[f"final_sw_{layer_name}_mean"] = float(np.mean(est))
            row[f"final_sw_{layer_name}_std"] = float(np.std(est))
            row[f"final_sw_{layer_name}_rmse"] = rms(est - tru)
        row["final_sw_whole_rmse"] = rms(final_disp["sw"] - truth_disp["sw"])
        row["final_sw_center_rmse"] = rms(final_disp["sw"][:, 50] - truth_disp["sw"][:, 50])
        for key in ("phi", "cc", "sw", "vp", "vs", "rho"):
            ptp = float(np.ptp(truth_disp[key]))
            row[f"final_nrmse_{key}"] = rms(final_disp[key] - truth_disp[key]) / ptp
        for name, stats in (("initial", init_lag), ("final", final_lag)):
            for k, v in stats.items():
                row[f"{name}_well_{k}"] = v
        rows.append(row)
        print("processed", label, "alpha", entry.get("alpha_value"),
              "init cos", round(cosines["sw"], 3) if cosines["sw"] is not None else None,
              "final mid/deep", round(row["final_sw_middle_rmse"], 4),
              round(row["final_sw_deep_rmse"], 4), flush=True)

    if rows:
        fields = list(rows[0].keys())
        with (tabledir / "alpha_sensitivity.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader(); w.writerows(rows)
    if layer_rows:
        with (tabledir / "alpha_layer_rmse.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(layer_rows[0].keys()), lineterminator="\n")
            w.writeheader(); w.writerows(layer_rows)

    # figure: alpha sensitivity
    scan = [r for r in rows if r["mode"] == "alpha"]
    bg = [r for r in rows if r["mode"] == "bg"]
    scan.sort(key=lambda r: float(r["alpha"]))
    if scan:
        alphas = [float(r["alpha"]) for r in scan]
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), layout="constrained")
        ax = axes[0, 0]
        ax.plot(alphas, [float(r["initial_sw_middle_rmse"]) for r in scan], "k--", label="initial mid")
        ax.plot(alphas, [float(r["initial_sw_deep_rmse"]) for r in scan], "k:", label="initial deep")
        ax.plot(alphas, [float(r["final_sw_middle_rmse"]) for r in scan], "C1-o", label="final mid")
        ax.plot(alphas, [float(r["final_sw_deep_rmse"]) for r in scan], "C0-s", label="final deep")
        ax.set_title("Sw RMSE vs alpha (scan, truth-assisted initial for alpha>0)")
        ax.set_xlabel("alpha"); ax.set_ylabel("RMSE"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        ax = axes[0, 1]
        ax.plot(alphas, [float(r["initial_well_median_abs_lag_s"]) * 1e3 for r in scan],
                "o-", color="C0", label="initial median |lag|")
        ax.plot(alphas, [float(r["final_well_median_abs_lag_s"]) * 1e3 for r in scan],
                "s--", color="C3", label="final median |lag|")
        ax.plot(alphas, [float(r["initial_well_p95_abs_lag_s"]) * 1e3 for r in scan],
                "o:", color="C0", label="initial p95 |lag|")
        ax.plot(alphas, [float(r["final_well_p95_abs_lag_s"]) * 1e3 for r in scan],
                "s:", color="C3", label="final p95 |lag|")
        ax.axhline(HALF_PERIOD_S * 1e3, color=".5", ls="--", lw=.8, label="half period 16.7 ms")
        ax.set_title("Well-trace |lag| vs alpha"); ax.set_xlabel("alpha")
        ax.set_ylabel("ms"); ax.grid(alpha=.3); ax.legend(fontsize=6)
        ax = axes[1, 0]
        for key, color in (("phi", "C0"), ("cc", "C1"), ("sw", "C2")):
            ax.plot(alphas, [float(r[f"initial_deep_cos_{key}"]) for r in scan],
                    "o-", color=color, label=f"deep {key} cosine")
        ax.axhline(0, color=".5", ls=":", lw=.8)
        ax.set_title("Deep negative gradient vs true correction cosine")
        ax.set_xlabel("alpha"); ax.set_ylabel("cosine"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        ax = axes[1, 1]
        for key, color in (("phi", "C0"), ("cc", "C1"), ("sw", "C2"),
                           ("vp", "C3"), ("vs", "C4"), ("rho", "C5")):
            ax.plot(alphas, [float(r[f"final_nrmse_{key}"]) for r in scan],
                    "o-", color=color, label=key)
        ax.set_title("Final six-parameter normalized RMSE vs alpha")
        ax.set_xlabel("alpha"); ax.set_ylabel("NRMSE"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        for r in bg:
            for ax in axes.flat:
                ax.axvline(float(r["alpha"]), color=".85", lw=.6)
        fig.savefig(figdir / "alpha_sensitivity.png", dpi=180)
        fig.savefig(figdir / "alpha_sensitivity.pdf")
        plt.close(fig)
        if bg:
            fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
            names = [f"BG alpha={r['alpha']}" for r in bg]
            x = np.arange(len(bg))
            ax.bar(x - .2, [float(r["final_sw_middle_rmse"]) for r in bg], width=.4, label="mid RMSE")
            ax.bar(x + .2, [float(r["final_sw_deep_rmse"]) for r in bg], width=.4, label="deep RMSE")
            ax.set_xticks(x); ax.set_xticklabels(names)
            ax.set_title("Background-improved diagnostic (Sw starts 0.2, all parameters updated)")
            ax.set_ylabel("RMSE"); ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=8)
            fig.savefig(figdir / "bg_diagnostics.png", dpi=180)
            fig.savefig(figdir / "bg_diagnostics.pdf")
            plt.close(fig)
    print("Wrote", out, flush=True)


if __name__ == "__main__":
    main()
