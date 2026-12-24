#!/usr/bin/env python3
"""Round 3 figures and audit for layered PCS experiments.

Produces:
  * per-group paper-style Fig04/Fig05 (same BASE color scale, same layout),
    audit.json with panel actual min/max and clipped fractions,
  * per-section Fig04 montage comparisons and Fig05 central-profile overlays,
  * per-group and per-section convergence/metric curves,
  * part2 central Sw snapshots at the end of every frequency band,
  * results_round3/figure_panel_audit.csv.
"""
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

from case import PCS_KEYS, DV_KEYS, pcs_to_dv  # noqa: E402
from figures import Paper, display, rms, KEYS, SYMBOL, UNIT  # noqa: E402

PARAM_PANEL = {"phi": "4a", "cc": "4b", "sw": "4c", "vp": "4d", "vs": "4e", "rho": "4f"}
COLORS = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]


def read_models(run_dir):
    with np.load(run_dir / "models.npz") as z:
        m = {k: z[k] for k in z.files}
    truth_pcs = {k: m[f"pcs_bl_{k}"] for k in PCS_KEYS}
    truth_dv = {k: m[f"dv_bl_{k}"] for k in DV_KEYS}
    initial_pcs = {k: m[f"initial_pcs_{k}"] for k in PCS_KEYS}
    truth = display({**truth_pcs, **truth_dv})
    initial = display({**initial_pcs, **pcs_to_dv(initial_pcs)})
    return truth, initial


def read_final(run_dir):
    with np.load(run_dir / "pcs_baseline" / "final.npz") as z:
        model = {k: z[f"bl_{k}"] for k in PCS_KEYS}
    return model, display({**model, **pcs_to_dv(model)})


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def section_groups(manifest, section):
    rows = []
    if section == "part2":
        rows = [e for e in manifest if e.get("label") == "part1_A"]
    if section == "part3":
        rows = [e for e in manifest if e.get("label") == "part1_A"]
    rows += [e for e in manifest if e.get("section") == section]
    # preserve intended order: for part2 sort by iterations; for part3 keep manifest order
    if section == "part2":
        def key(e):
            cfg = json.loads((REPO / e["run"] / "run.json").read_text(encoding="utf-8"))["config"]
            return (int(cfg["iterations_per_band"]), e["label"])
        rows.sort(key=key)
    return rows


def group_title(entry, manifest):
    return entry.get("display_name", entry["label"])


def short_title(entry, manifest):
    short = {
        "part1_A": "A/10 baseline (joint)",
        "part1_B": "B sequence",
        "part1_C": "C sequence",
        "part1_D": "D sequence",
        "part2_iter20": "cap 20",
        "part2_iter30": "cap 30",
        "part2_iter50": "cap 50",
        "part2_iter100": "cap 100",
        "part3_only_phi": "only φ (diag)",
        "part3_only_cc": "only C (diag)",
        "part3_only_sw": "only Sw (diag)",
        "part3_phi_cc": "φ+C (diag)",
    }
    return short.get(entry["label"], entry.get("display_name", entry["label"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path,
                    default=MON / "results_round3" / "manifest.json")
    ap.add_argument("--tables", type=Path,
                    default=MON / "results_round3" / "tables")
    ap.add_argument("--out", type=Path, default=MON / "results_round3")
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    out = args.out
    fig_root = out / "figures"
    groups_dir = fig_root / "groups"
    groups_dir.mkdir(parents=True, exist_ok=True)
    audit_rows = []
    truth_disp = initial_disp = None

    # ---------- per-group paper Fig04/Fig05 ----------
    for entry in manifest:
        label = entry["label"]
        run_dir = (REPO / entry["run"]).resolve()
        truth_disp, initial_disp = read_models(run_dir)
        model_pcs, est_disp = read_final(run_dir)
        gdir = groups_dir / label
        gdir.mkdir(parents=True, exist_ok=True)
        delta = {k: np.zeros_like(truth_disp[k]) for k in KEYS}
        paper = Paper(gdir, False, delta)
        paper.maps(4, [("BL", est_disp, 0, "base"), ("BL", est_disp, 3, "base")])
        paper.curves(5, [truth_disp, initial_disp, est_disp])
        audit = paper.audit
        audit["label"] = label
        audit["section"] = entry.get("section", "")
        audit["display_name"] = group_title(entry, manifest)
        audit["commit"] = json.loads((run_dir / "run.json").read_text(encoding="utf-8")).get("commit")
        (gdir / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        for pkey, panel in PARAM_PANEL.items():
            p = audit["panels"][panel]
            audit_rows.append({
                "label": label, "display_name": group_title(entry, manifest),
                "section": entry.get("section", ""), "figure": "Fig04",
                "panel": panel, "param": pkey,
                "actual_min": p["min"], "actual_max": p["max"],
                "limit_lo": p["limits"][0], "limit_hi": p["limits"][1],
                "clipped_fraction": p["clipped_fraction"],
            })

    # ---------- section Fig04 montage ----------
    def montage_fig04(entries, name, title):
        if not entries:
            return
        n = len(entries)
        ncols = 2
        nrows = math.ceil(n / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 4.4 * nrows + .6),
                                 squeeze=False, layout="constrained")
        for i, entry in enumerate(entries):
            ax = axes.flat[i]
            img = plt.imread(groups_dir / entry["label"] / "Fig04.png")
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(f"{group_title(entry, manifest)} ({entry['label']})", fontsize=11, pad=4)
        for j in range(n, nrows * ncols):
            axes.flat[j].axis("off")
        fig.suptitle(title + " — paper BASE color scale (actual range/clip in figure_panel_audit.csv)",
                     fontsize=11)
        fig.savefig(fig_root / f"{name}.png", dpi=150)
        fig.savefig(fig_root / f"{name}.pdf")
        plt.close(fig)

    # ---------- section Fig05 overlay ----------
    def overlay_fig05(entries, name, title):
        if not entries:
            return
        fig, axes = plt.subplots(2, 3, figsize=(10.0, 6.8), layout="constrained")
        depth = np.arange(truth_disp["sw"].shape[0]) * 10.0
        colors = {e["label"]: COLORS[i % len(COLORS)] for i, e in enumerate(entries)}
        for ax, key in zip(axes.flat, KEYS):
            ax.plot(truth_disp[key][:, 50], depth, "k-", lw=1.8, label="True")
            ax.plot(initial_disp[key][:, 50], depth, "k:", lw=1.3, label="M0")
            for entry in entries:
                run_dir = (REPO / entry["run"]).resolve()
                _, est = read_final(run_dir)
                ax.plot(est[key][:, 50], depth, color=colors[entry["label"]],
                        ls="--" if entry["label"] == "part1_A" else "-",
                        lw=1.35, label=short_title(entry, manifest))
            ax.invert_yaxis()
            ax.set_title(f"$\\Delta {SYMBOL[KEYS.index(key)]}$" if False else
                         f"$ {SYMBOL[KEYS.index(key)]} ${UNIT[KEYS.index(key)]}")
            ax.set_xlabel("$" + SYMBOL[KEYS.index(key)] + "$" + UNIT[KEYS.index(key)])
            ax.set_ylabel("Z (km)" if ax in (axes[0, 0], axes[1, 0]) else "")
            ax.grid(color=".75", lw=.6)
            ax.tick_params(labelsize=8)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=7)
        fig.suptitle(title + " — central profiles x = 0.5 km", fontsize=11)
        fig.savefig(fig_root / f"{name}.png", dpi=180)
        fig.savefig(fig_root / f"{name}.pdf")
        plt.close(fig)

    for section, title in (("part1", "Round 3-1 low-frequency cutoffs"),
                           ("part2", "Round 3-2 iteration caps"),
                           ("part3", "Round 3-3 parameter crosstalk")):
        entries = section_groups(manifest, section)
        montage_fig04(entries, f"compare_Fig04_{section}", title)
        overlay_fig05(entries, f"compare_Fig05_{section}", title)

    # ---------- convergence and audit tables ----------
    band_rows = read_csv(args.tables / "band_summary.csv")
    sw_rows = read_csv(args.tables / "sw_layers_by_band.csv")
    final_rows = read_csv(args.tables / "final_overall.csv")
    param_rows = read_csv(args.tables / "parameter_metrics_by_band.csv")
    grad_rows = read_csv(args.tables / "gradient_layers_by_band.csv")
    profile_rows = read_csv(args.tables / "profiles_sw_by_band.csv")

    def fnum(v):
        return float(v) if v not in ("", None, "None") else np.nan

    by_label = {}
    for e in manifest:
        by_label[e["label"]] = e

    # per-group convergence figure
    for entry in manifest:
        label = entry["label"]
        rows = [r for r in band_rows if r["label"] == label]
        sw = [r for r in sw_rows if r["label"] == label]
        if not rows:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), layout="constrained")
        cut = [fnum(r["cutoff_Hz"]) for r in rows]
        axes[0].plot(cut, [fnum(r["objective_final_saved"]) / fnum(r["objective_initial"]) for r in rows],
                     "o-", lw=1.3)
        axes[0].set_title("Objective J_final / J_initial")
        axes[0].set_xlabel("Low-pass cutoff (Hz)"); axes[0].grid(alpha=.3)
        axes[1].semilogy(cut, [fnum(r["gradient_l2_initial"]) for r in rows], "k--o", ms=3, label="initial")
        axes[1].semilogy(cut, [fnum(r["gradient_l2_final"]) for r in rows], "C3-o", ms=3, label="final")
        axes[1].set_title("Gradient norm |g|"); axes[1].set_xlabel("Low-pass cutoff (Hz)")
        axes[1].legend(fontsize=7); axes[1].grid(alpha=.3, which="both")
        for layer, color in (("top", "C0"), ("middle", "C1"), ("deep", "C2")):
            vals = [fnum(r["rmse"]) for r in sw if r["layer"] == layer]
            xs = [fnum(r["cutoff_Hz"]) for r in sw if r["layer"] == layer]
            axes[2].plot(xs, vals, "o-", color=color, label=layer, lw=1.3)
        axes[2].set_title("Sw layer RMSE"); axes[2].set_xlabel("Low-pass cutoff (Hz)")
        axes[2].legend(fontsize=7); axes[2].grid(alpha=.3)
        fig.suptitle(f"{short_title(entry, manifest)} ({label})", fontsize=10)
        fig.savefig(groups_dir / label / "convergence.png", dpi=150)
        plt.close(fig)

    # section comparisons
    def section_convergence(section, name, entries):
        if not entries:
            return
        colors = {e["label"]: COLORS[i % len(COLORS)] for i, e in enumerate(entries)}
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), layout="constrained")
        ax = axes[0, 0]
        for e in entries:
            rows = [r for r in band_rows if r["label"] == e["label"]]
            ax.plot([fnum(r["cutoff_Hz"]) for r in rows],
                    [fnum(r["objective_final_saved"]) / fnum(r["objective_initial"]) for r in rows],
                    "o-", ms=3, color=colors[e["label"]], label=short_title(e, manifest))
        ax.set_title("Per-band data objective J_final / J_initial")
        ax.set_xlabel("Cutoff (Hz)"); ax.set_ylabel("ratio"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        ax = axes[0, 1]
        for e in entries:
            rows = [r for r in band_rows if r["label"] == e["label"]]
            ax.semilogy([fnum(r["cutoff_Hz"]) for r in rows],
                        [fnum(r["gradient_l2_final"]) for r in rows],
                        "o-", ms=3, color=colors[e["label"]], label=short_title(e, manifest))
        ax.set_title("Gradient norm at band end")
        ax.set_xlabel("Cutoff (Hz)"); ax.set_ylabel("|g|"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7)
        ax = axes[1, 0]
        for e in entries:
            rows = [r for r in sw_rows if r["label"] == e["label"] and r["layer"] == "middle"]
            ax.plot([fnum(r["cutoff_Hz"]) for r in rows],
                    [fnum(r["rmse"]) for r in rows], "o-", ms=3,
                    color=colors[e["label"]], label=short_title(e, manifest))
        ax.set_title("Middle-layer Sw RMSE at band end (truth 0.5)")
        ax.set_xlabel("Cutoff (Hz)"); ax.set_ylabel("RMSE"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        ax = axes[1, 1]
        for e in entries:
            rows = [r for r in sw_rows if r["label"] == e["label"] and r["layer"] == "deep"]
            ax.plot([fnum(r["cutoff_Hz"]) for r in rows],
                    [fnum(r["rmse"]) for r in rows], "o-", ms=3,
                    color=colors[e["label"]], label=short_title(e, manifest))
        ax.set_title("Deep-layer Sw RMSE at band end (truth 0.8)")
        ax.set_xlabel("Cutoff (Hz)"); ax.set_ylabel("RMSE"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        fig.suptitle(name, fontsize=11)
        fig.savefig(fig_root / f"convergence_{section}.png", dpi=170)
        fig.savefig(fig_root / f"convergence_{section}.pdf")
        plt.close(fig)

    for section in ("part1", "part2", "part3"):
        section_convergence(section, f"Round 3 comparison: {section}", section_groups(manifest, section))

    # ---------- part2 detailed iteration-cap convergence and snapshots ----------
    part2_entries = section_groups(manifest, "part2")
    if part2_entries:
        fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.6), layout="constrained")
        colors = {e["label"]: COLORS[i % len(COLORS)] for i, e in enumerate(part2_entries)}
        ax = axes[0, 0]
        for e in part2_entries:
            p = REPO / e["run"] / "pcs_baseline" / "band_01.csv"
            rows = read_csv(p)
            ev = [int(r["evaluation"]) for r in rows]
            jj = [float(r["objective"]) / float(rows[0]["objective"]) for r in rows]
            ax.plot(ev, jj, "o-", ms=2.5, lw=1.2, color=colors[e["label"]], label=short_title(e, manifest))
        ax.set_title("10 Hz band objective history"); ax.set_xlabel("Objective evaluation")
        ax.set_ylabel("J / J0"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        ax = axes[0, 1]
        for e in part2_entries:
            p = REPO / e["run"] / "pcs_baseline" / "band_01.csv"
            rows = read_csv(p)
            ev = [int(r["evaluation"]) for r in rows]
            gg = [float(r["gradient_l2"]) / float(rows[0]["gradient_l2"]) for r in rows]
            ax.semilogy(ev, gg, "o-", ms=2.5, lw=1.2, color=colors[e["label"]], label=short_title(e, manifest))
        ax.set_title("10 Hz band |g| history"); ax.set_xlabel("Objective evaluation")
        ax.set_ylabel("|g| / |g0|"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7)
        ax = axes[0, 2]
        for e in part2_entries:
            fr = [r for r in final_rows if r["label"] == e["label"]]
            if not fr:
                continue
            r = fr[0]
            ax.plot([fnum(r["sw_middle_rmse"])], [fnum(r["sw_deep_rmse"])], "o",
                    color=colors[e["label"]], label=short_title(e, manifest))
        ax.set_title("Final Sw RMSE: middle vs deep"); ax.set_xlabel("middle RMSE")
        ax.set_ylabel("deep RMSE"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        for idx, layer, title in ((1, "middle", "Middle-layer Sw RMSE per band"),
                                  (2, "deep", "Deep-layer Sw RMSE per band")):
            ax = axes[1, idx - 1]
            for e in part2_entries:
                rows = [r for r in sw_rows if r["label"] == e["label"] and r["layer"] == layer]
                ax.plot([fnum(r["cutoff_Hz"]) for r in rows], [fnum(r["rmse"]) for r in rows],
                        "o-", ms=3, color=colors[e["label"]], label=short_title(e, manifest))
            ax.set_title(title); ax.set_xlabel("Cutoff (Hz)"); ax.set_ylabel("RMSE")
            ax.grid(alpha=.3); ax.legend(fontsize=7)
        ax = axes[1, 2]
        caps, mids, deeps = [], [], []
        for e in part2_entries:
            fr = [r for r in final_rows if r["label"] == e["label"]]
            if not fr:
                continue
            caps.append(fnum(fr[0]["iterations_per_band"]))
            mids.append(fnum(fr[0]["sw_middle_mean"]))
            deeps.append(fnum(fr[0]["sw_deep_mean"]))
        ax.plot(caps, mids, "o-", label="middle mean (truth 0.5)")
        ax.plot(caps, deeps, "s-", label="deep mean (truth 0.8)")
        ax.axhline(0.5, color="C1", ls=":", lw=.8); ax.axhline(0.8, color="C0", ls=":", lw=.8)
        ax.set_title("Final Sw layer means vs iteration cap")
        ax.set_xlabel("max iterations / band"); ax.set_ylabel("Sw mean"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        fig.suptitle("Round 3-2 iteration cap diagnostics", fontsize=11)
        fig.savefig(fig_root / "convergence_part2_detail.png", dpi=170)
        fig.savefig(fig_root / "convergence_part2_detail.pdf")
        plt.close(fig)

        # central Sw snapshots at every band end
        bands = sorted({int(r["band"]) for r in profile_rows if r["label"] == "part1_A"})
        if bands:
            fig, axes = plt.subplots(len(part2_entries), len(bands),
                                     figsize=(2.35 * len(bands), 2.3 * len(part2_entries)),
                                     squeeze=False, layout="constrained")
            for i, e in enumerate(part2_entries):
                for j, b in enumerate(bands):
                    ax = axes[i, j]
                    prof = [r for r in profile_rows if r["label"] == e["label"] and int(r["band"]) == b]
                    prof.sort(key=lambda r: int(r["row"]))
                    depth = np.array([fnum(r["depth_m"]) for r in prof]) / 1000.0
                    sw_true = np.array([fnum(r["true_sw"]) for r in prof])
                    sw_est = np.array([fnum(r["estimate_sw"]) for r in prof])
                    ax.plot(sw_true, depth, "k-", lw=1.2)
                    ax.plot(np.full_like(depth, 0.2), depth, "k:", lw=.9)
                    ax.plot(sw_est, depth, "C3--", lw=1.2)
                    layer_rows = [r for r in sw_rows if r["label"] == e["label"] and int(r["band"]) == b]
                    mid = next((fnum(r["rmse"]) for r in layer_rows if r["layer"] == "middle"), np.nan)
                    deep = next((fnum(r["rmse"]) for r in layer_rows if r["layer"] == "deep"), np.nan)
                    cut = next((fnum(r["cutoff_Hz"]) for r in band_rows
                                if r["label"] == e["label"] and int(r["band"]) == b), b)
                    ax.set_title(f"{short_title(e, manifest)} {cut:g} Hz\nmid={mid:.3f} deep={deep:.3f}",
                                 fontsize=6.5)
                    ax.invert_yaxis(); ax.set_xlim(0, 1)
                    ax.tick_params(labelsize=6)
                    if j == 0:
                        ax.set_ylabel("Z (km)", fontsize=7)
                    if i == len(part2_entries) - 1:
                        ax.set_xlabel("Sw", fontsize=7)
            fig.suptitle("Central Sw profiles at end of each band (part2 iteration caps)", fontsize=10)
            fig.savefig(fig_root / "part2_center_sw_snapshots.png", dpi=190)
            fig.savefig(fig_root / "part2_center_sw_snapshots.pdf")
            plt.close(fig)

    # ---------- part3 diagnostic metrics figure ----------
    part3_entries = section_groups(manifest, "part3")
    if part3_entries:
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), layout="constrained")
        colors = {e["label"]: COLORS[i % len(COLORS)] for i, e in enumerate(part3_entries)}
        ax = axes[0, 0]
        for e in part3_entries:
            rows = [r for r in final_rows if r["label"] == e["label"]]
            if not rows:
                continue
            r = rows[0]
            vals = [fnum(r[f"nrmse_{k}"]) for k in ("phi", "cc", "sw", "vp", "vs", "rho")]
            ax.plot(range(6), vals, "o-", color=colors[e["label"]], label=short_title(e, manifest))
        ax.set_xticks(range(6)); ax.set_xticklabels(KEYS)
        ax.set_title("Final six-parameter normalized RMSE (displayed units)")
        ax.set_ylabel("NRMSE / ptp(truth)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        ax = axes[0, 1]
        widths = 0.18
        labels = [short_title(e, manifest) for e in part3_entries]
        x = np.arange(len(labels))
        for i, (layer, color) in enumerate((("top", "C0"), ("middle", "C1"), ("deep", "C2"))):
            vals = []
            for e in part3_entries:
                rows = [r for r in final_rows if r["label"] == e["label"]]
                vals.append(fnum(rows[0][f"sw_{layer}_mean"]) if rows else np.nan)
            ax.bar(x + (i - 1) * widths, vals, width=widths, label=layer, color=color)
        ax.axhline(0.2, color="k", ls=":", lw=.8); ax.axhline(0.5, color="C1", ls=":", lw=.8)
        ax.axhline(0.8, color="C2", ls=":", lw=.8)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=7)
        ax.set_title("Final Sw layer means"); ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=7)
        ax = axes[1, 0]
        for e in part3_entries:
            rows = [r for r in sw_rows if r["label"] == e["label"] and r["layer"] == "deep"]
            ax.plot([fnum(r["cutoff_Hz"]) for r in rows], [fnum(r["rmse"]) for r in rows],
                    "o-", ms=3, color=colors[e["label"]], label=short_title(e, manifest))
        ax.set_title("Deep Sw RMSE per band"); ax.set_xlabel("Cutoff (Hz)"); ax.set_ylabel("RMSE")
        ax.grid(alpha=.3); ax.legend(fontsize=7)
        ax = axes[1, 1]
        for e in part3_entries:
            rows = [r for r in grad_rows if r["label"] == e["label"] and r["checkpoint"] == "start"
                    and r["layer"] == "deep"]
            if rows:
                ax.bar([short_title(e, manifest)], [fnum(rows[0]["grad_l2_y"])],
                       color=colors[e["label"]])
        ax.set_title("Initial 10 Hz deep-layer |grad_y|"); ax.grid(alpha=.3, axis="y")
        ax.tick_params(axis="x", labelrotation=20, labelsize=7)
        fig.suptitle("Round 3-3 parameter crosstalk diagnostics", fontsize=11)
        fig.savefig(fig_root / "crosstalk_summary.png", dpi=170)
        fig.savefig(fig_root / "crosstalk_summary.pdf")
        plt.close(fig)

    # ---------- write figure panel audit ----------
    fields = ["label", "display_name", "section", "figure", "panel", "param",
              "actual_min", "actual_max", "limit_lo", "limit_hi", "clipped_fraction"]
    with (out / "figure_panel_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader(); w.writerows(audit_rows)
    print(f"Wrote figures to {fig_root} and audit rows {len(audit_rows)}", flush=True)


if __name__ == "__main__":
    main()
