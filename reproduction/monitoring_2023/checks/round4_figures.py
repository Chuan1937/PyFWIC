#!/usr/bin/env python3
"""Round 4 figures: per-group Fig04/05, section comparisons, convergence,
preconditioner weight diagnostics and colorbar audit."""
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
from figures import Paper, display, KEYS, SYMBOL, UNIT  # noqa: E402

PARAM_PANEL = {"phi": "4a", "cc": "4b", "sw": "4c", "vp": "4d", "vs": "4e", "rho": "4f"}
COLORS = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(v):
    if v in ("", None, "None", "nan"):
        return np.nan
    try:
        return float(v)
    except ValueError:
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
                    default=MON / "results_round4" / "manifest.json")
    ap.add_argument("--tables", type=Path,
                    default=MON / "results_round4" / "tables")
    ap.add_argument("--out", type=Path, default=MON / "results_round4")
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    out = args.out
    fig_root = out / "figures"
    groups_dir = fig_root / "groups"
    groups_dir.mkdir(parents=True, exist_ok=True)
    by_label = {e["label"]: e for e in manifest}
    audit_rows = []

    # individual figures
    truth_disp = start_disp = uniform_disp = None
    existing = []
    for entry in manifest:
        label = entry["label"]
        run_dir = (REPO / entry["run"]).resolve()
        if not (run_dir / "pcs_staged" / "final.npz").exists():
            continue
        truth_disp, start_disp, uniform_disp = read_models(run_dir)
        model_pcs, est_disp = read_final(run_dir)
        gdir = groups_dir / label
        gdir.mkdir(parents=True, exist_ok=True)
        delta = {k: np.zeros_like(truth_disp[k]) for k in KEYS}
        paper = Paper(gdir, False, delta)
        paper.maps(4, [("BL", est_disp, 0, "base"), ("BL", est_disp, 3, "base")])
        paper.curves(5, [truth_disp, start_disp, est_disp])
        audit = paper.audit
        audit["label"] = label
        audit["section"] = entry.get("section", "")
        audit["display_name"] = entry.get("display_name", label)
        (gdir / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        for pkey, panel in PARAM_PANEL.items():
            p = audit["panels"][panel]
            audit_rows.append({
                "label": label, "display_name": entry.get("display_name", label),
                "section": entry.get("section", ""), "figure": "Fig04",
                "panel": panel, "param": pkey,
                "actual_min": p["min"], "actual_max": p["max"],
                "limit_lo": p["limits"][0], "limit_hi": p["limits"][1],
                "clipped_fraction": p["clipped_fraction"],
            })
        existing.append(entry)

    # comparison sets
    def entries_for(selector):
        base = by_label.get("p4_baseline_A")
        rows = [base] if base else []
        rows += [e for e in manifest if selector(e) and e is not base]
        return rows

    comparisons = {
        "staged": lambda e: e.get("section") == "staged",
        "only_sw": lambda e: e.get("section") == "only_sw",
        "alpha": lambda e: e.get("section") == "alpha",
        "bg": lambda e: e.get("section") == "bg",
        "precond": lambda e: e.get("section") == "precond",
    }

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
            ax.set_title(f"{entry.get('display_name', entry['label'])} ({entry['label']})",
                         fontsize=10, pad=4)
        for j in range(n, nrows * ncols):
            axes.flat[j].axis("off")
        fig.suptitle(title + " — paper BASE color scale (actual range/clip in figure_panel_audit.csv)",
                     fontsize=11)
        fig.savefig(fig_root / f"compare_Fig04_{name}.png", dpi=150)
        fig.savefig(fig_root / f"compare_Fig04_{name}.pdf")
        plt.close(fig)

    def overlay_fig05(entries, name, title):
        if not entries:
            return
        fig, axes = plt.subplots(2, 3, figsize=(10.0, 6.8), layout="constrained")
        depth = np.arange(truth_disp["sw"].shape[0]) * 10.0
        colors = {e["label"]: COLORS[i % len(COLORS)] for i, e in enumerate(entries)}
        for ax, key in zip(axes.flat, KEYS):
            ax.plot(truth_disp[key][:, 50], depth, "k-", lw=1.8, label="True")
            ax.plot(uniform_disp[key][:, 50], depth, "k:", lw=1.3, label="Uniform M0")
            for entry in entries:
                run_dir = (REPO / entry["run"]).resolve()
                _, est = read_final(run_dir)
                ax.plot(est[key][:, 50], depth, color=colors[entry["label"]],
                        ls="--" if entry["label"] == "p4_baseline_A" else "-",
                        lw=1.35, label=entry.get("display_name", entry["label"]))
            ax.invert_yaxis()
            ax.set_title(f"$ {SYMBOL[KEYS.index(key)]} ${UNIT[KEYS.index(key)]}")
            ax.set_xlabel("$" + SYMBOL[KEYS.index(key)] + "$" + UNIT[KEYS.index(key)])
            ax.set_ylabel("Z (km)" if ax in (axes[0, 0], axes[1, 0]) else "")
            ax.grid(color=".75", lw=.6)
            ax.tick_params(labelsize=8)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=6.5)
        fig.suptitle(title + " — central profiles x = 0.5 km", fontsize=11)
        fig.savefig(fig_root / f"compare_Fig05_{name}.png", dpi=180)
        fig.savefig(fig_root / f"compare_Fig05_{name}.pdf")
        plt.close(fig)

    for name, selector in comparisons.items():
        entries = entries_for(selector)
        if entries:
            montage_fig04(entries, name, f"Round 4 comparison: {name}")
            overlay_fig05(entries, name, f"Round 4 comparison: {name}")

    # tables
    final_rows = read_csv(args.tables / "final_overall.csv")
    stage_rows = read_csv(args.tables / "stage_summary.csv")
    sw_rows = read_csv(args.tables / "sw_layers_by_stage.csv")
    precond_rows = read_csv(args.tables / "precond_stats.csv") if (args.tables / "precond_stats.csv").exists() else []
    final_by_label = {r["label"]: r for r in final_rows}

    # per-group convergence: final-stage (band end) Sw layer RMSE + stage objective ratio
    for entry in existing:
        label = entry["label"]
        sw = [r for r in sw_rows if r["label"] == label]
        if not sw:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), layout="constrained")
        for layer, color in (("top", "C0"), ("middle", "C1"), ("deep", "C2")):
            # final stage in every band
            bands = sorted({int(r["band"]) for r in sw})
            xs, ys = [], []
            for b in bands:
                cand = [r for r in sw if r["label"] == label and int(r["band"]) == b and r["layer"] == layer]
                cand.sort(key=lambda r: int(r["stage"]))
                if cand:
                    xs.append(fnum(cand[-1]["cutoff_Hz"])); ys.append(fnum(cand[-1]["rmse"]))
            axes[0].plot(xs, ys, "o-", color=color, label=layer, lw=1.3)
        axes[0].set_title("Sw layer RMSE at band end"); axes[0].set_xlabel("Cutoff (Hz)")
        axes[0].grid(alpha=.3); axes[0].legend(fontsize=7)
        sr = [r for r in stage_rows if r["label"] == label]
        xs = np.arange(1, len(sr) + 1)
        axes[1].semilogy(xs, [fnum(r["objective_final"]) for r in sr], "o-", ms=3)
        axes[1].set_title("Stage-end objective"); axes[1].set_xlabel("Stage index (all bands)")
        axes[1].grid(alpha=.3, which="both")
        axes[2].plot(xs, [fnum(r["gradient_l2_u_final"]) for r in sr], "s-", ms=3, color="C3")
        axes[2].set_title("Stage-end |g| (u-space)"); axes[2].set_xlabel("Stage index (all bands)")
        axes[2].grid(alpha=.3)
        fig.suptitle(f"{entry.get('display_name', label)} ({label})", fontsize=10)
        fig.savefig(groups_dir / label / "convergence.png", dpi=150)
        plt.close(fig)

    def plot_section_convergence(name, entries, title):
        entries = [e for e in entries if any(r["label"] == e["label"] for r in sw_rows)]
        if not entries:
            return
        colors = {e["label"]: COLORS[i % len(COLORS)] for i, e in enumerate(entries)}
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), layout="constrained")
        for layer, ax in (("middle", axes[0, 0]), ("deep", axes[0, 1])):
            for e in entries:
                rows = [r for r in sw_rows if r["label"] == e["label"] and r["layer"] == layer]
                bands = sorted({int(r["band"]) for r in rows})
                xs, ys = [], []
                for b in bands:
                    cand = [r for r in rows if int(r["band"]) == b]
                    cand.sort(key=lambda r: int(r["stage"]))
                    if cand:
                        xs.append(fnum(cand[-1]["cutoff_Hz"])); ys.append(fnum(cand[-1]["rmse"]))
                ax.plot(xs, ys, "o-", ms=3, color=colors[e["label"]],
                        label=e.get("display_name", e["label"]))
            ax.set_title(f"{layer}-layer Sw RMSE at band end")
            ax.set_xlabel("Cutoff (Hz)"); ax.set_ylabel("RMSE")
            ax.grid(alpha=.3); ax.legend(fontsize=6)
        ax = axes[1, 0]
        names = [e.get("display_name", e["label"]) for e in entries]
        mid = [fnum(final_by_label[e["label"]]["sw_middle_rmse"]) for e in entries]
        deep = [fnum(final_by_label[e["label"]]["sw_deep_rmse"]) for e in entries]
        x = np.arange(len(entries))
        ax.bar(x - .2, mid, width=.4, label="middle RMSE")
        ax.bar(x + .2, deep, width=.4, label="deep RMSE")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right", fontsize=7)
        ax.set_title("Final Sw RMSE"); ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=7)
        ax = axes[1, 1]
        ev = [fnum(final_by_label[e["label"]]["total_evaluations_logged"]) for e in entries]
        sec = [fnum(final_by_label[e["label"]]["total_stage_seconds"]) for e in entries]
        ax.bar(x - .2, ev, width=.4, label="evaluations")
        ax2 = ax.twinx()
        ax2.bar(x + .2, sec, width=.4, color="C3", alpha=.6, label="seconds")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right", fontsize=7)
        ax.set_title("Actual evaluations (calls) and stage seconds")
        ax.grid(alpha=.3, axis="y")
        fig.suptitle(title, fontsize=11)
        fig.savefig(fig_root / f"convergence_{name}.png", dpi=170)
        fig.savefig(fig_root / f"convergence_{name}.pdf")
        plt.close(fig)

    for name, selector in comparisons.items():
        plot_section_convergence(name, entries_for(selector), f"Round 4 convergence: {name}")

    # preconditioner weight diagnostics
    if precond_rows:
        # layer mean weights per band for precond runs
        labels = sorted({r["label"] for r in precond_rows if r["section"] == "precond"})
        if labels:
            fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), layout="constrained")
            for ax, layer_key in zip(axes.flat, ("D_top_mean", "D_middle_mean", "D_deep_mean", "D_max")):
                for label in labels:
                    rows = [r for r in precond_rows if r["label"] == label]
                    rows.sort(key=lambda r: int(r["band"]))
                    ax.plot([fnum(r["cutoff_Hz"]) for r in rows],
                            [fnum(r[f"{layer_key}_sw"]) for r in rows], "o-",
                            label=by_label.get(label, {}).get("display_name", label))
                ax.set_title(f"{layer_key} (Sw)"); ax.set_xlabel("Cutoff (Hz)")
                ax.set_ylabel("diagonal scale"); ax.grid(alpha=.3); ax.legend(fontsize=7)
            fig.suptitle("Preconditioner diagonal scale summaries (Sw)", fontsize=11)
            fig.savefig(fig_root / "precond_weights.png", dpi=170)
            fig.savefig(fig_root / "precond_weights.pdf")
            plt.close(fig)
        # 10Hz weight maps for precond runs
        map_labels = [l for l in labels if (REPO / by_label[l]["run"] / "pcs_staged" / "precond_band_01.npz").exists()]
        if map_labels:
            fig, axes = plt.subplots(len(map_labels), 3, figsize=(9.0, 2.8 * len(map_labels)),
                                     squeeze=False, layout="constrained")
            for i, label in enumerate(map_labels):
                z = load_npz(REPO / by_label[label]["run"] / "pcs_staged" / "precond_band_01.npz")
                for j, key in enumerate(PCS_KEYS):
                    arr = z[f"D_{key}"]
                    ax = axes[i, j]
                    im = ax.imshow(arr, cmap="viridis", aspect="auto")
                    ax.set_title(f"{by_label[label].get('display_name', label)} {key}", fontsize=7)
                    ax.tick_params(labelsize=6)
                    fig.colorbar(im, ax=ax, shrink=.75)
            fig.savefig(fig_root / "precond_weight_maps_10Hz.png", dpi=160)
            fig.savefig(fig_root / "precond_weight_maps_10Hz.pdf")
            plt.close(fig)

    # staged 10 Hz progress (stage endpoints vs cumulative evaluations)
    staged_entries = [e for e in manifest if e["label"] == "p4_baseline_A" or e.get("section") == "staged"]
    staged_entries = [e for e in staged_entries if any(r["label"] == e["label"] for r in stage_rows)]
    if staged_entries:
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), layout="constrained")
        colors = {e["label"]: COLORS[i % len(COLORS)] for i, e in enumerate(staged_entries)}
        for e in staged_entries:
            label = e["label"]
            sr = [r for r in stage_rows if r["label"] == label and int(r["band"]) == 1]
            if not sr:
                continue
            # Get per-stage mid/deep metrics from sw_rows for band 1
            sw_b1 = [r for r in sw_rows if r["label"] == label and int(r["band"]) == 1]
            mids = {int(r["stage"]): r for r in sw_b1 if r["layer"] == "middle"}
            deeps = {int(r["stage"]): r for r in sw_b1 if r["layer"] == "deep"}
            x = [0.0]
            mid_rmse = [fnum(final_by_label[label]["initial_sw_middle_rmse"])]
            deep_rmse = [fnum(final_by_label[label]["initial_sw_deep_rmse"])]
            mid_mean = [0.2]
            cum = 0.0
            for r in sr:
                cum += fnum(r["evaluations_logged"])
                si = int(r["stage"])
                x.append(cum)
                mid_rmse.append(fnum(mids[si]["rmse"]))
                deep_rmse.append(fnum(deeps[si]["rmse"]))
                mid_mean.append(fnum(mids[si]["estimate_mean"]))
            axes[0].plot(x, mid_rmse, "o-", ms=3, color=colors[label],
                         label=e.get("display_name", label))
            axes[0].plot(x, deep_rmse, "s--", ms=3, color=colors[label], alpha=.75)
            axes[1].plot(x, mid_mean, "o-", ms=3, color=colors[label],
                         label=e.get("display_name", label))
        axes[0].set_title("10 Hz band: Sw middle (solid) / deep (dashed) RMSE")
        axes[0].set_xlabel("Cumulative logged evaluations in 10 Hz band")
        axes[0].set_ylabel("RMSE"); axes[0].grid(alpha=.3); axes[0].legend(fontsize=6)
        axes[1].axhline(0.5, color=".5", ls=":", lw=.8)
        axes[1].set_title("10 Hz band: Sw middle-layer mean")
        axes[1].set_xlabel("Cumulative logged evaluations in 10 Hz band")
        axes[1].set_ylabel("Sw mean"); axes[1].grid(alpha=.3); axes[1].legend(fontsize=6)
        fig.savefig(fig_root / "staged_10Hz_progress.png", dpi=170)
        fig.savefig(fig_root / "staged_10Hz_progress.pdf")
        plt.close(fig)

    # write audit
    fields = ["label", "display_name", "section", "figure", "panel", "param",
              "actual_min", "actual_max", "limit_lo", "limit_hi", "clipped_fraction"]
    with (out / "figure_panel_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader(); w.writerows(audit_rows)
    print(f"Wrote figures to {fig_root}; audit rows {len(audit_rows)}", flush=True)


if __name__ == "__main__":
    main()
