#!/usr/bin/env python3
"""Round 5 figures: paper-style Fig04/05 per run, section summaries and audits."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(MON))
sys.path.insert(0, str(HERE))

from case import DV_KEYS, PCS_KEYS, pcs_to_dv  # noqa: E402
from figures import KEYS, SYMBOL, UNIT, Paper, display  # noqa: E402

PARAM_PANEL = {"phi": "4a", "cc": "4b", "sw": "4c", "vp": "4d", "vs": "4e", "rho": "4f"}
COLORS = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]


def read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(v):
    if v in ("", None, "None", "nan"):
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load_npz(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def read_models(run_dir):
    m = load_npz(run_dir / "models.npz")
    truth_pcs = {k: m[f"pcs_bl_{k}"] for k in PCS_KEYS}
    truth_dv = {k: m[f"dv_bl_{k}"] for k in DV_KEYS}
    start_pcs = {k: m[f"start_pcs_{k}"] for k in PCS_KEYS}
    uniform_pcs = {k: m[f"uniform_pcs_{k}"] for k in PCS_KEYS}
    truth = display({**truth_pcs, **truth_dv})
    start = display({**start_pcs, **pcs_to_dv(start_pcs)})
    uniform = display({**uniform_pcs, **pcs_to_dv(uniform_pcs)})
    return truth, start, uniform


def read_final(run_dir):
    z = load_npz(run_dir / "pcs_staged" / "final.npz")
    model = {k: z[f"bl_{k}"] for k in PCS_KEYS}
    return model, display({**model, **pcs_to_dv(model)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path,
                    default=MON / "results_round5" / "manifest.json")
    ap.add_argument("--tables", type=Path,
                    default=MON / "results_round5" / "tables")
    ap.add_argument("--out", type=Path, default=MON / "results_round5")
    ap.add_argument("--skip-groups", action="store_true")
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    out = args.out
    fig_root = out / "figures"
    groups_dir = fig_root / "groups"
    groups_dir.mkdir(parents=True, exist_ok=True)
    audit_rows = []
    final_rows = read_csv(args.tables / "final_overall.csv")
    final_by = {r["label"]: r for r in final_rows}
    sw_rows = read_csv(args.tables / "sw_layers_by_band.csv")

    # Per-run paper-style figures
    for entry in manifest:
        label = entry["label"]
        run_dir = (REPO / entry["run"]).resolve()
        if not (run_dir / "pcs_staged/final.npz").exists():
            continue
        truth_d, start_d, uniform_d = read_models(run_dir)
        model_pcs, est_d = read_final(run_dir)
        gdir = groups_dir / label
        gdir.mkdir(parents=True, exist_ok=True)
        if not args.skip_groups:
            delta = {k: np.zeros_like(truth_d[k]) for k in KEYS}
            paper = Paper(gdir, False, delta)
            paper.maps(4, [("Final", est_d, 0, "base"), ("Final", est_d, 3, "base")])
            paper.curves(5, [truth_d, start_d, est_d])
            audit = paper.audit
            audit.update({"label": label, "section": entry.get("section", ""),
                          "display_name": entry.get("display_name", label)})
            (gdir / "audit.json").write_text(
                json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
            for pkey, panel in PARAM_PANEL.items():
                p = audit["panels"][panel]
                audit_rows.append({
                    "label": label, "section": entry.get("section", ""),
                    "display_name": entry.get("display_name", label),
                    "figure": "Fig04", "panel": panel, "param": pkey,
                    "actual_min": p["min"], "actual_max": p["max"],
                    "limit_lo": p["limits"][0], "limit_hi": p["limits"][1],
                    "clipped_fraction": p["clipped_fraction"],
                })
        # convergence plot from per-band sw rmse and stage objective
        rows = [r for r in sw_rows if r["label"] == label]
        if rows:
            bands = sorted({int(r["band"]) for r in rows})
            fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5), layout="constrained")
            for layer, color in (("top", "C0"), ("middle", "C1"), ("deep", "C2")):
                xs, ys = [], []
                for b in bands:
                    cand = [r for r in rows if r["label"] == label and
                            int(r["band"]) == b and r["layer"] == layer]
                    if cand:
                        xs.append(fnum(cand[-1]["cutoff_Hz"]))
                        ys.append(fnum(cand[-1]["rmse"]))
                axes[0].plot(xs, ys, "o-", color=color, label=layer, lw=1.2, ms=3)
            axes[0].set_title("Sw layer RMSE at band end")
            axes[0].set_xlabel("Cutoff (Hz)")
            axes[0].set_ylabel("RMSE")
            axes[0].grid(alpha=.3)
            axes[0].legend(fontsize=7)
            fr = final_by.get(label)
            if fr:
                names = ["top", "middle", "deep"]
                vals = [fnum(fr.get(f"sw_{n}_rmse")) for n in names]
                axes[1].bar(names, vals, color=["C0", "C1", "C2"])
                axes[1].set_title("Final Sw RMSE by layer")
                axes[1].grid(alpha=.3, axis="y")
            fig.suptitle(entry.get("display_name", label), fontsize=10)
            fig.savefig(gdir / "convergence.png", dpi=150)
            plt.close(fig)

    # audit CSV
    with (out / "figure_panel_audit.csv").open("w", newline="", encoding="utf-8") as f:
        if audit_rows:
            w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(audit_rows)

    # Section 1 summary figures
    source_rows = read_csv(args.tables / "source_audits.csv")
    if source_rows:
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), layout="constrained")
        # single frequency series
        by_label = {}
        for r in source_rows:
            if r["section"] in ("single_freq", "baseline") and abs(fnum(r["duration_s"]) - 0.8) < 1e-9:
                key = (r["label"], fnum(r["fdom_Hz"]))
                if key not in by_label:
                    by_label[key] = r
        for r in by_label.values():
            lab = r["label"]
            if lab not in final_by:
                continue
            f = fnum(r["fdom_Hz"])
            fr = final_by[lab]
            axes[0, 0].plot(f, fnum(fr["sw_middle_rmse"]), "o", color="C1")
            axes[0, 0].plot(f, fnum(fr["sw_deep_rmse"]), "s", color="C2")
            axes[0, 0].plot(f, fnum(fr["sw_top_rmse"]), "^", color="C0")
            axes[0, 1].plot(f, fnum(r["source_injection_delay_s"]), "o-", color="C3")
        axes[0, 0].axhline(0.3, ls="--", c="C1", lw=.8)
        axes[0, 0].axhline(0.6, ls="--", c="C2", lw=.8)
        axes[0, 0].set_xlabel("Ricker dominant frequency (Hz)")
        axes[0, 0].set_ylabel("Final Sw RMSE")
        axes[0, 0].set_title("Single-band 10 Hz: layer RMSE (top/mid/deep)")
        axes[0, 0].grid(alpha=.3)
        axes[0, 1].set_xlabel("Ricker dominant frequency (Hz)")
        axes[0, 1].set_ylabel("Source injection peak delay (s)")
        axes[0, 1].set_title("Wavelet delay")
        axes[0, 1].grid(alpha=.3)
        # energies/late fraction
        seen = set()
        for r in source_rows:
            key = (fnum(r["fdom_Hz"]), fnum(r["duration_s"]))
            if key in seen:
                continue
            seen.add(key)
            axes[1, 0].plot(key[0], fnum(r["gather_total_energy"]), "o", label=f"t={key[1]:g}")
            axes[1, 1].plot(key[0], fnum(r["gather_last_significant_time_s"]), "s",
                            label=f"t={key[1]:g}")
        axes[1, 0].set_yscale("log")
        axes[1, 0].set_xlabel("Ricker fdom (Hz)")
        axes[1, 0].set_ylabel("Shot gather energy")
        axes[1, 0].set_title("Gather energy by source")
        axes[1, 0].grid(alpha=.3)
        axes[1, 1].set_xlabel("Ricker fdom (Hz)")
        axes[1, 1].set_ylabel("Last significant time (s)")
        axes[1, 1].set_title("Late energy extent")
        axes[1, 1].grid(alpha=.3)
        fig.savefig(fig_root / "section1_source_audit.png", dpi=170)
        fig.savefig(fig_root / "section1_source_audit.pdf")
        plt.close(fig)

    # six-stage sequence curves
    seq_labels = [e["label"] for e in manifest if e.get("section") == "six_stage_seq"]
    base_label = "p5_baseline_A"
    if seq_labels or base_label in final_by:
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), layout="constrained")
        labels = ([base_label] if base_label in final_by else []) + seq_labels
        colors = {lab: COLORS[i % len(COLORS)] for i, lab in enumerate(labels)}
        for lab in labels:
            rows = [r for r in sw_rows if r["label"] == lab]
            dname = final_by.get(lab, {}).get("display_name", lab)
            for ax, layer in ((axes[0, 0], "middle"), (axes[0, 1], "deep"),
                              (axes[1, 0], "top")):
                xs, ys = [], []
                for b in sorted({int(r["band"]) for r in rows}):
                    cand = [r for r in rows if int(r["band"]) == b and r["layer"] == layer]
                    if cand:
                        xs.append(fnum(cand[-1]["cutoff_Hz"]))
                        ys.append(fnum(cand[-1]["rmse"]))
                ax.plot(xs, ys, "o-", color=colors[lab], ms=3, lw=1.2, label=lab)
                ax.set_title(f"Sw {layer} RMSE at band end")
                ax.set_xlabel("Cutoff (Hz)")
                ax.grid(alpha=.3)
        axes[0, 0].legend(fontsize=6)
        # reference objective final per band
        ref_rows = read_csv(args.tables / "reference_30hz.csv")
        for lab in labels:
            rows = [r for r in ref_rows if r["label"] == lab]
            if rows:
                axes[1, 1].plot([fnum(r["cutoff_Hz"]) for r in rows],
                                [fnum(r["final_unified"]) for r in rows],
                                "o-", color=colors[lab], ms=3, lw=1.2, label=lab)
        axes[1, 1].set_yscale("log")
        axes[1, 1].set_title("Final model on common 30 Hz unified objective")
        axes[1, 1].set_xlabel("Cutoff (Hz)")
        axes[1, 1].grid(alpha=.3, which="both")
        fig.savefig(fig_root / "section1_six_stage_curves.png", dpi=170)
        fig.savefig(fig_root / "section1_six_stage_curves.pdf")
        plt.close(fig)
        # final metric bar chart
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")
        labels_all = [e["label"] for e in manifest
                      if e.get("section") in ("baseline", "single_freq", "six_stage_seq", "window")]
        x = np.arange(len(labels_all))
        for i, lab in enumerate(labels_all):
            fr = final_by.get(lab, {})
            axes[0].bar(i - .2, fnum(fr.get("sw_middle_rmse")), width=.4, color="C1")
            axes[0].bar(i + .2, fnum(fr.get("sw_deep_rmse")), width=.4, color="C2")
        axes[0].axhline(0.2959, ls=":", c="C1", lw=.8)
        axes[0].axhline(0.6019, ls=":", c="C2", lw=.8)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels_all, rotation=75, ha="right", fontsize=6)
        axes[0].set_title("Final Sw RMSE (mid bar / deep bar)")
        axes[0].grid(alpha=.3, axis="y")
        for i, lab in enumerate(labels_all):
            fr = final_by.get(lab, {})
            axes[1].bar(i - .2, fnum(fr.get("nrmse_phi")), width=.4, label="phi" if i == 0 else None)
            axes[1].bar(i + .2, fnum(fr.get("nrmse_sw")), width=.4, label="sw" if i == 0 else None)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels_all, rotation=75, ha="right", fontsize=6)
        axes[1].set_title("Final PCS NRMSE")
        axes[1].grid(alpha=.3, axis="y")
        axes[1].legend(fontsize=7)
        fig.savefig(fig_root / "section1_final_metrics.png", dpi=170)
        fig.savefig(fig_root / "section1_final_metrics.pdf")
        plt.close(fig)

    # calibration heatmaps
    cal_rows = [r for r in final_rows if r["section"] == "calibration"]
    if cal_rows:
        xis = sorted({fnum(r["xi"]) for r in cal_rows})
        betas = sorted({fnum(r["beta"]) for r in cal_rows})
        metrics = [("sw_middle_rmse", "Sw middle RMSE"), ("sw_deep_rmse", "Sw deep RMSE"),
                   ("sw_top_rmse", "Sw top RMSE"), ("nrmse_phi", "phi NRMSE"),
                   ("nrmse_vp", "Vp NRMSE"), ("total_stage_seconds", "seconds")]
        fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2), layout="constrained")
        for ax, (key, title) in zip(axes.flat, metrics):
            grid = np.full((len(xis), len(betas)), np.nan)
            for r in cal_rows:
                xi, beta = fnum(r["xi"]), fnum(r["beta"])
                if xi in xis and beta in betas:
                    grid[xis.index(xi), betas.index(beta)] = fnum(r.get(key))
            im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
            ax.set_xticks(range(len(betas))); ax.set_xticklabels([f"{b:g}" for b in betas], fontsize=7)
            ax.set_yticks(range(len(xis))); ax.set_yticklabels([f"{x:g}" for x in xis], fontsize=7)
            ax.set_xlabel("beta"); ax.set_ylabel("xi"); ax.set_title(title)
            fig.colorbar(im, ax=ax, shrink=.75)
            for i in range(len(xis)):
                for j in range(len(betas)):
                    if np.isfinite(grid[i, j]):
                        ax.text(j, i, f"{grid[i, j]:.3g}", ha="center", va="center", fontsize=5.5,
                                color="w" if grid[i, j] > np.nanmedian(grid) else "k")
        fig.savefig(fig_root / "section3_calibration_heatmaps.png", dpi=170)
        fig.savefig(fig_root / "section3_calibration_heatmaps.pdf")
        plt.close(fig)

    # calibration bounds + regularization + cross-validation summaries
    cal_all = [r for r in final_rows if r["section"] == "calibration"]
    if cal_all:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")
        xis = sorted({fnum(r["xi"]) for r in cal_all})
        betas = sorted({fnum(r["beta"]) for r in cal_all})
        for ax, kind in ((axes[0], "touch"), (axes[1], "near")):
            grid = np.full((len(xis), len(betas)), np.nan)
            for r in cal_all:
                b = json.loads(r["bounds_json"])
                v = max(v["whole_touch"] if kind == "touch" else v["whole_near"]
                        for v in b.values()) * 100.0
                sname = r["xi"]
                # find by parsed numeric
                i = xis.index(fnum(r["xi"]))
                j = betas.index(fnum(r["beta"]))
                grid[i, j] = v
            im = ax.imshow(grid, origin="lower", aspect="auto", cmap="magma")
            ax.set_xticks(range(len(betas))); ax.set_xticklabels([f"{b:g}" for b in betas], fontsize=7)
            ax.set_yticks(range(len(xis))); ax.set_yticklabels([f"{x:g}" for x in xis], fontsize=7)
            ax.set_xlabel("beta"); ax.set_ylabel("xi")
            ax.set_title(f"max bound {'touch' if kind=='touch' else 'near'} (%)")
            fig.colorbar(im, ax=ax, shrink=.8)
            for i in range(len(xis)):
                for j in range(len(betas)):
                    if np.isfinite(grid[i, j]):
                        ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                                fontsize=5.5, color="w" if grid[i, j] > np.nanmedian(grid) else "k")
        fig.savefig(fig_root / "section3_calibration_bounds.png", dpi=170)
        fig.savefig(fig_root / "section3_calibration_bounds.pdf")
        plt.close(fig)

    reg_rows = [r for r in final_rows if r["section"] == "regularization"]
    if reg_rows:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")
        settings = sorted({(fnum(r["xi"]), fnum(r["beta"])) for r in reg_rows})
        for xi, beta in settings:
            rs = [r for r in reg_rows if fnum(r["xi"]) == xi and fnum(r["beta"]) == beta]
            rs.sort(key=lambda r: fnum(r["tikhonov_x"]))
            xs = [fnum(r["tikhonov_x"]) for r in rs]
            lab = f"xi={xi:g},beta={beta:g}"
            axes[0].plot(xs, [fnum(r["sw_middle_rmse"]) for r in rs], "o-", label=lab)
            axes[1].plot(xs, [fnum(r["sw_deep_rmse"]) for r in rs], "s-", label=lab)
        for ax, title in ((axes[0], "Sw middle RMSE"), (axes[1], "Sw deep RMSE")):
            ax.set_xscale("symlog", linthresh=1e-3)
            ax.set_xlabel("tikhonov_x"); ax.set_title(title); ax.grid(alpha=.3); ax.legend(fontsize=7)
        fig.savefig(fig_root / "section3_regularization.png", dpi=170)
        fig.savefig(fig_root / "section3_regularization.pdf")
        plt.close(fig)

    cross_rows = [r for r in final_rows if r["section"] == "cross_validation"]
    if cross_rows:
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")
        labels = [r["label"] for r in cross_rows]
        x = np.arange(len(labels))
        axes[0].bar(x - .2, [fnum(r["sw_middle_rmse"]) for r in cross_rows], width=.4, color="C1")
        axes[0].bar(x + .2, [fnum(r["sw_deep_rmse"]) for r in cross_rows], width=.4, color="C2")
        axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=6)
        axes[0].set_title("Cross-validation Sw RMSE"); axes[0].grid(alpha=.3, axis="y")
        axes[1].bar(x, [fnum(r.get("ref30_last_cutoff_unified_final")) for r in cross_rows], color="C4")
        axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=20, ha="right", fontsize=6)
        axes[1].set_title("Common 30 Hz final J55"); axes[1].grid(alpha=.3, axis="y")
        fig.savefig(fig_root / "section3_cross_validation.png", dpi=170)
        fig.savefig(fig_root / "section3_cross_validation.pdf")
        plt.close(fig)

    # V0/V1/V2 + branch summary
    v_rows = [r for r in final_rows if r["section"] in ("V0", "V1", "V2", "branch")]
    if v_rows:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
        labels = [r["label"] for r in v_rows]
        x = np.arange(len(labels))
        for i, r in enumerate(v_rows):
            axes[0].bar(i - .2, fnum(r["sw_middle_rmse"]), width=.4, color="C1")
            axes[0].bar(i + .2, fnum(r["sw_deep_rmse"]), width=.4, color="C2")
            axes[1].bar(i - .2, fnum(r["nrmse_phi"]), width=.4, color="C0")
            axes[1].bar(i + .2, fnum(r["nrmse_sw"]), width=.4, color="C3")
            axes[2].bar(i, fnum(r.get("ref30_last_cutoff_unified_final")), color="C4")
        axes[0].set_title("Sw middle/deep RMSE")
        axes[1].set_title("phi/sw NRMSE")
        axes[2].set_title("Common 30Hz final J at last cutoff")
        for ax in axes:
            ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=6)
            ax.grid(alpha=.3, axis="y")
        fig.savefig(fig_root / "section2_V_and_branch_summary.png", dpi=170)
        fig.savefig(fig_root / "section2_V_and_branch_summary.pdf")
        plt.close(fig)

    print("figures written", out, "audit rows", len(audit_rows), flush=True)


if __name__ == "__main__":
    main()
