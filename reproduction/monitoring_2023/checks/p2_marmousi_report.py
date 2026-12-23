#!/usr/bin/env python3
"""Build the round-2 P2 Marmousi report: figures, audit and split A1/A2 metrics."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import figures
from case import PCS_KEYS, DV_KEYS, pcs_to_dv
from indirect import fit_pcs
from results import difference


def load_npz(path, prefix, keys):
    with np.load(path) as z:
        return {k: np.asarray(z[f"{prefix}_{k}"], dtype=np.float64) for k in keys}


def read_final(path):
    with np.load(path) as z:
        return {
            vintage: {key: np.asarray(z[f"{vintage}_{key}"], dtype=np.float64)
                      for key in PCS_KEYS + DV_KEYS if f"{vintage}_{key}" in z}
            for vintage in ("bl", "ml")
        }


def load_pcs_final(path, keys):
    with np.load(path) as z:
        return {
            vintage: {key: np.asarray(z[f"{vintage}_{key}"], dtype=np.float64)
                      for key in keys}
            for vintage in ("bl", "ml")
        }


def region_mask(true_sw, region):
    if region == "A1":
        return true_sw < 0
    if region == "A2":
        return true_sw > 0
    if region == "outside":
        return true_sw == 0
    if region == "whole":
        return np.ones_like(true_sw, dtype=bool)
    raise ValueError(region)


def metrics_row(sigma, method, region, truth, estimate):
    mask = region_mask(truth, region)
    t = truth[mask]
    e = estimate[mask]
    err = e - t
    max_abs = float(np.max(np.abs(err)))
    # Location of the largest absolute error in model indices.
    flat = int(np.argmax(np.abs(err)))
    ys, xs = np.where(mask)
    loc = (int(ys[flat]), int(xs[flat]))
    # Peak extrema locations in the full map restricted to the region.
    imin = int(np.argmin(e))
    imax = int(np.argmax(e))
    return {
        "sigma": sigma,
        "method": method,
        "region": region,
        "n_cells": int(mask.sum()),
        "truth_min": float(t.min()),
        "truth_max": float(t.max()),
        "truth_mean": float(t.mean()),
        "estimate_min": float(e.min()),
        "estimate_max": float(e.max()),
        "estimate_mean": float(e.mean()),
        "estimate_min_row": int(ys[imin]),
        "estimate_min_col": int(xs[imin]),
        "estimate_max_row": int(ys[imax]),
        "estimate_max_col": int(xs[imax]),
        "peak_abs_error": max_abs,
        "peak_abs_error_row": loc[0],
        "peak_abs_error_col": loc[1],
        "min_error": float(e.min() - t.min()),
        "max_error": float(e.max() - t.max()),
        "mean_error": float(e.mean() - t.mean()),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "relative_l2": float(np.linalg.norm(err) / np.linalg.norm(t))
        if np.linalg.norm(t) > 0 else 0.0,
    }


def plot_sw_profiles(path, sigma, truth, estimates, depth_km, columns):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.2), layout="constrained")
    styles = {"PCS": ("#146c85", "--"), "DV": ("#d62728", ":")}
    for ax, (name, col) in zip(axes, columns.items()):
        ax.plot(truth[:, col], depth_km, "k-", lw=1.8, label="Truth")
        for method, (color, style) in styles.items():
            ax.plot(estimates[method][:, col], depth_km, style, color=color,
                    lw=1.5, label=f"{method} (RMSE: "
                    f"{np.sqrt(np.mean((estimates[method][:, col] - truth[:, col])**2)):.3f})")
        ax.set(title=f"{name} (x = {5.0 * col / 1000:.2f} km)",
               xlabel=r"$\Delta S_w$", ylabel="Depth (km)")
        ax.invert_yaxis()
        ax.axvline(0, color="0.75", lw=0.8)
        ax.grid(color="0.85", lw=0.6)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Marmousi ΔSw profiles, σ = {sigma:g}", fontsize=10)
    for suffix in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + suffix), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[11., 5., 9., 14.])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    all_rows = []
    profile_rows = []
    summary_rows = []
    for sigma in args.sigmas:
        tag = f"sigma{sigma:g}"
        run_dir = args.runs / f"marm_{tag}"
        out_dir = args.out / tag
        out_dir.mkdir(parents=True, exist_ok=True)

        audit = figures.render(out_dir, True, run_dir, sigma=sigma)

        pcs_truth = [load_npz(run_dir / "models.npz", f"pcs_{v}", PCS_KEYS)
                     for v in ("bl", "ml")]
        dv_truth = [load_npz(run_dir / "models.npz", f"dv_{v}", DV_KEYS)
                    for v in ("bl", "ml")]
        init_pcs = load_npz(run_dir / "models.npz", "initial_pcs", PCS_KEYS)
        truth_sw = pcs_truth[1]["sw"] - pcs_truth[0]["sw"]

        dv_final = load_pcs_final(run_dir / "dv_sim" / "final.npz", list(DV_KEYS))
        pcs_final = load_pcs_final(run_dir / "pcs_sim" / "final.npz", list(PCS_KEYS))
        # DV indirect Sw: fit PCS to baseline DV (all PCS), then monitor Sw only.
        dv_bl_pcs = fit_pcs(dv_final["bl"], init_pcs, PCS_KEYS)
        dv_ml_pcs = fit_pcs(dv_final["ml"], dv_bl_pcs, ("sw",))
        estimates = {
            "PCS": pcs_final["ml"]["sw"] - pcs_final["bl"]["sw"],
            "DV": dv_ml_pcs["sw"] - dv_bl_pcs["sw"],
        }

        for method, estimate in estimates.items():
            for region in ("A1", "A2", "outside", "whole"):
                all_rows.append(metrics_row(sigma, method, region, truth_sw, estimate))

        # Profiles on the paper's A1/A2 median columns.
        columns = {"A1": int(audit["columns"][0]), "A2": int(audit["columns"][1])}
        depth_km = 0.005 * np.arange(truth_sw.shape[0])
        for line, col in columns.items():
            for method, estimate in {"Truth": truth_sw, **estimates}.items():
                for row, z in enumerate(depth_km):
                    profile_rows.append((sigma, line, col, float(5.0 * col),
                                         float(z), method, float(estimate[row, col])))
        plot_sw_profiles(out_dir / "sw_profiles", sigma, truth_sw, estimates,
                         depth_km, columns)

        # Slim comparison table for README.
        for method in ("PCS", "DV"):
            rows = {r["region"]: r for r in all_rows
                    if r["sigma"] == sigma and r["method"] == method}
            summary_rows.append({
                "sigma": sigma, "method": method,
                "rmse_A1": rows["A1"]["rmse"],
                "rmse_A2": rows["A2"]["rmse"],
                "rmse_outside": rows["outside"]["rmse"],
                "rmse_whole": rows["whole"]["rmse"],
                "A1_truth_min": rows["A1"]["truth_min"],
                "A1_estimate_min": rows["A1"]["estimate_min"],
                "A1_mean_estimate": rows["A1"]["estimate_mean"],
                "A2_truth_max": rows["A2"]["truth_max"],
                "A2_estimate_max": rows["A2"]["estimate_max"],
                "A2_mean_estimate": rows["A2"]["estimate_mean"],
                "A1_peak_abs_error": rows["A1"]["peak_abs_error"],
                "A2_peak_abs_error": rows["A2"]["peak_abs_error"],
                "outside_peak_abs_error": rows["outside"]["peak_abs_error"],
                "whole_peak_abs_error": rows["whole"]["peak_abs_error"],
                "baseline_nrmse_sw": audit["baseline_nrmse"]["sw"],
            })

        with (out_dir / "sw_region_metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(all_rows[-8].keys()),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(r for r in all_rows if r["sigma"] == sigma)
        (out_dir / "sigma.json").write_text(json.dumps({
            "sigma": sigma, "run_dir": str(run_dir),
            "config": json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["config"],
            "commit": json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["commit"],
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def write_csv(name, rows):
        with (args.out / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    write_csv("sw_region_metrics.csv", all_rows)
    write_csv("sw_rmse_summary.csv", summary_rows)
    with (args.out / "sw_profiles.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("sigma", "line", "column", "x_m", "z_km", "series", "delta_sw"))
        writer.writerows(profile_rows)
    print(json.dumps({
        "sigmas": args.sigmas,
        "rows": len(all_rows),
        "summary": summary_rows,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
