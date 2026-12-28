#!/usr/bin/env python3
"""P1 report: build Figs. 4/5 for the Layered PCS-baseline diagnostic run,
write audit/metrics, and side-by-side sheets with the round-1 result
(same paper color scale)."""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(MON))

from case import PCS_KEYS, DV_KEYS, pcs_to_dv  # noqa: E402
from figures import KEYS, Paper, display, rms  # noqa: E402


def load_models(run):
    with np.load(run / "models.npz") as z:
        return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--round1-models", type=Path,
                    default=REPO / "runs/monitor-02b1709/search/trial01/pcs_baseline/final.npz")
    ap.add_argument("--round1-dir", type=Path,
                    default=MON / "results/layered")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    arrays = load_models(args.run)
    truth_pcs = {k: arrays[f"pcs_bl_{k}"] for k in PCS_KEYS}
    truth_pcs_ml = {k: arrays[f"pcs_ml_{k}"] for k in PCS_KEYS}
    truth_dv = {k: arrays[f"dv_bl_{k}"] for k in DV_KEYS}
    truth_dv_ml = {k: arrays[f"dv_ml_{k}"] for k in DV_KEYS}
    initial_pcs = {k: arrays[f"initial_pcs_{k}"] for k in PCS_KEYS}
    initial_dv = {k: arrays[f"initial_dv_{k}"] for k in DV_KEYS}
    with np.load(args.run / "pcs_baseline" / "final.npz") as z:
        baseline = {k: z[f"bl_{k}"] for k in PCS_KEYS}
    manifest = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))

    truth_disp = display({**truth_pcs, **truth_dv})
    initial_disp = display({**initial_pcs, **initial_dv})
    est_disp = display({**baseline, **pcs_to_dv(baseline)})

    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    delta = {k: truth_disp[k] - truth_disp[k] for k in KEYS}
    paper = Paper(fig_dir, False, delta)
    paper.maps(4, [("BL", est_disp, 0, "base"), ("BL", est_disp, 3, "base")])
    paper.curves(5, [truth_disp, initial_disp, est_disp])
    audit = paper.audit
    audit["baseline_max_percent"] = {
        k: float(np.max(np.divide(100 * np.abs(est_disp[k] - truth_disp[k]),
                                  np.abs(truth_disp[k]),
                                  out=np.zeros_like(truth_disp[k]),
                                  where=truth_disp[k] != 0)))
        for k in KEYS}
    ml_disp = display({**truth_pcs_ml, **truth_dv_ml})
    audit["truth_lapse_max_percent"] = {
        k: float(np.max(np.divide(100 * np.abs(ml_disp[k] - truth_disp[k]),
                                  np.abs(truth_disp[k]),
                                  out=np.zeros_like(truth_disp[k]),
                                  where=truth_disp[k] != 0)))
        for k in KEYS}
    audit["whole_sw_rmse"] = float(np.sqrt(np.mean(
        (baseline["sw"] - truth_pcs["sw"]) ** 2)))
    audit["baseline_nrmse"] = {
        k: rms(est_disp[k] - truth_disp[k]) / float(np.ptp(truth_disp[k]))
        for k in KEYS if np.ptp(truth_disp[k]) > 0}
    audit["baseline_rmse"] = {k: rms(est_disp[k] - truth_disp[k]) for k in KEYS}
    audit["actual_minmax"] = {
        k: [float(est_disp[k].min()), float(est_disp[k].max())] for k in KEYS}
    layers = {"top": slice(0, 37), "middle": slice(37, 65), "deep": slice(65, 100)}
    layer_stats = {}
    for name, sl in layers.items():
        layer_stats[name] = {
            "true": float(np.mean(truth_pcs["sw"][sl])),
            "initial": float(np.mean(initial_pcs["sw"][sl])),
            "estimate": float(np.mean(baseline["sw"][sl])),
            "estimate_std": float(np.std(baseline["sw"][sl])),
            "rmse": float(np.sqrt(np.mean((baseline["sw"][sl] - truth_pcs["sw"][sl]) ** 2))),
        }
    audit["layer_sw"] = layer_stats
    audit["center_sw_rmse"] = float(np.sqrt(np.mean(
        (baseline["sw"][:, 50] - truth_pcs["sw"][:, 50]) ** 2)))

    r1 = {}
    if args.round1_models.exists():
        with np.load(args.round1_models) as z:
            r1_base = {k: z[f"bl_{k}"] for k in PCS_KEYS}
        r1_disp = display({**r1_base, **pcs_to_dv(r1_base)})
        r1 = {
            "models": str(args.round1_models),
            "baseline_nrmse": {
                k: rms(r1_disp[k] - truth_disp[k]) / float(np.ptp(truth_disp[k]))
                for k in KEYS if np.ptp(truth_disp[k]) > 0},
            "baseline_rmse": {k: rms(r1_disp[k] - truth_disp[k]) for k in KEYS},
            "max_percent": {
                k: float(np.max(np.divide(100 * np.abs(r1_disp[k] - truth_disp[k]),
                                          np.abs(truth_disp[k]),
                                          out=np.zeros_like(truth_disp[k]),
                                          where=truth_disp[k] != 0)))
                for k in KEYS},
            "layer_sw": {
                name: {"estimate": float(np.mean(r1_base["sw"][sl])),
                       "estimate_std": float(np.std(r1_base["sw"][sl])),
                       "rmse": float(np.sqrt(np.mean(
                           (r1_base["sw"][sl] - truth_pcs["sw"][sl]) ** 2)))}
                for name, sl in layers.items()},
            "center_sw_rmse": float(np.sqrt(np.mean(
                (r1_base["sw"][:, 50] - truth_pcs["sw"][:, 50]) ** 2))),
        }

    audit["commit"] = manifest["commit"]
    audit["config"] = manifest["config"]
    audit["elapsed_s"] = summary["elapsed_s"]
    audit["bands"] = summary["bands"]
    audit["round1"] = r1
    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))

    with (out / "layer_sw_means.csv").open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["layer", "rows", "true", "initial", "round2_estimate",
                    "round2_std", "round2_rmse", "round1_estimate", "round1_rmse"])
        for name, sl in layers.items():
            ls = layer_stats[name]
            r1s = r1.get("layer_sw", {}).get(name, {})
            w.writerow([name, f"{sl.start}:{sl.stop}", ls["true"], ls["initial"],
                        ls["estimate"], ls["estimate_std"], ls["rmse"],
                        r1s.get("estimate", ""), r1s.get("rmse", "")])

    z = np.arange(truth_pcs["sw"].shape[0]) * 10.0
    center = {"depth_m": z.tolist(), "true": truth_pcs["sw"][:, 50].tolist(),
              "initial": initial_pcs["sw"][:, 50].tolist(),
              "round2": baseline["sw"][:, 50].tolist()}
    if r1:
        center["round1"] = r1_base["sw"][:, 50].tolist()
    with (out / "center_sw_profile.csv").open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        keys = ["depth_m", "true", "initial", "round2"] + (["round1"] if r1 else [])
        w.writerow(keys)
        for i in range(len(z)):
            w.writerow([center[k][i] for k in keys])
    fig, ax = plt.subplots(figsize=(4.2, 5.2))
    ax.plot(center["true"], z, "k-", lw=2, label="True")
    ax.plot(center["initial"], z, "k:", lw=1.5, label="M0")
    ax.plot(center["round2"], z, "C3--", lw=1.6, label="Round 2 PCS baseline")
    if r1:
        ax.plot(center["round1"], z, "C0-.", lw=1.3, label="Round 1 PCS baseline")
    ax.invert_yaxis()
    ax.set_xlabel("$S_w$")
    ax.set_ylabel("Depth (m)")
    ax.set_xlim(0, 1)
    ax.grid(color=".7", lw=.6)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "center_sw_profile.png", dpi=200)
    fig.savefig(out / "center_sw_profile.pdf")
    plt.close(fig)

    # side-by-side with round-1 figures (identical paper color scale and layout)
    for n in (4, 5):
        new_path = fig_dir / f"Fig{n:02}.png"
        old_path = args.round1_dir / f"Fig{n:02}.png"
        if not old_path.exists():
            continue
        old_img = plt.imread(old_path)
        new_img = plt.imread(new_path)
        fig, axes = plt.subplots(1, 2, figsize=(16, 8.5))
        for ax, img, title in zip(axes, (old_img, new_img),
                                  ("Round 1 (commit 720a07f; paper color scale)",
                                   f"Round 2 ({manifest['commit'][:7]}; exact adjoint, chpr=100)")):
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(title, fontsize=12)
        fig.text(0.5, 0.01, "Mardan et al. (2023) color scale (paper BASE ranges); "
                            "publisher PDF is not present locally - compare.py can be used when provided.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(out / f"Fig{n:02}_round1_vs_round2.png", dpi=170)
        fig.savefig(out / f"Fig{n:02}_round1_vs_round2.pdf")
        plt.close(fig)
    print(json.dumps({"audit": {k: audit[k] for k in
                                ("baseline_max_percent", "truth_lapse_max_percent",
                                 "baseline_nrmse", "layer_sw", "center_sw_rmse",
                                 "whole_sw_rmse")},
                      "round1": r1.get("layer_sw"), "bands": summary["bands"]},
                     indent=2), flush=True)
    print("Wrote", out, flush=True)


if __name__ == "__main__":
    main()
