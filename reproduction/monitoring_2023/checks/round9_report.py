#!/usr/bin/env python3
"""Round 9 aggregator: tables, figures, manifest and README data blocks.

Reads completed run outputs under runs/round9 and previous round reference
models; writes results_round9 tables/figures.  All truth-dependent quantities
are post-hoc metrics computed after inversion.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
ROOT = REPO / "runs" / "round9"
OUT = MON / "results_round9"
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import DH, PCS_KEYS  # noqa: E402
from round7_common import (C_MAIN, save_csv, save_json, truth_models,  # noqa: E402
                           write_matrix_run_outputs)
from round9_metrics import full_metrics, load_model_npz  # noqa: E402


def read_json(p, default=None):
    p = Path(p)
    if not p.is_file():
        return {} if default is None else default
    return json.loads(p.read_text())


def flat_metric_row(label, family, path, truth, extra=None):
    model = load_model_npz(path)
    fm = full_metrics(model, truth)
    s = fm["summary"]
    row = {"label": label, "family": family, "model_path": str(path)}
    keys = [
        "sw_signed_contrast_recovery", "sw_middle_mean", "sw_deep_mean",
        "sw_middle_bias", "sw_deep_bias", "sw_middle_error_std",
        "sw_deep_error_std", "sw_rmse_global", "sw_rmse_centerline",
        "sw_nrmse_global", "mean_six_rmse_global_native",
        "mean_six_rmse_centerline_native", "mean_six_nrmse_global",
        "mean_six_nrmse_centerline", "mean_six_nrmse_legacy",
        "phi_nrmse_global", "cc_nrmse_global", "cc_rmse_global",
        "vp_nrmse_global", "vs_nrmse_global", "rho_nrmse_global",
        "sw_interface_missed", "sw_interface1_error_rows",
        "sw_interface2_error_rows", "sw_interface1_thickness_m",
        "sw_interface2_thickness_m", "phi_interface1_error_rows",
        "phi_interface2_error_rows", "cc_interface1_error_rows",
        "cc_interface2_error_rows",
    ]
    for k in keys:
        row[k] = s.get(k)
    for k in PCS_KEYS + ("vp", "vs", "rho"):
        row[f"rmse_global_{k}"] = s.get(f"rmse_global_{k}")
        row[f"rmse_center_{k}"] = s.get(f"rmse_center_{k}")
        row[f"nrmse_global_{k}"] = s.get(f"nrmse_global_{k}")
    if extra:
        row.update(extra)
    return row, fm


def write_main_metrics(truth):
    entries = [
        ("R0_A_M0_c43", "R0", REPO / "runs/round7/matrix/A_M0_c43/pcs_baseline/final.npz"),
        ("R1_M_lowdim_release", "R1", REPO / "runs/round7/migrations/M_lowdim_release/pcs_baseline/final.npz"),
        ("R2_rel_raw_d1_2d", "R2", REPO / "runs/round8/rel_raw_d1_2d/final_model.npz"),
        ("R3_C_s8_c43_truth_assisted", "R3", REPO / "runs/round7/matrix/C_s8_c43/pcs_baseline/final.npz"),
        ("round9_d1_traj_100", "round9_spectral", ROOT / "d1_traj/final_model.npz"),
    ]
    # curvature / extended
    for p in sorted((ROOT / "curvature").glob("*/[a-z]*_model.npz")):
        lab = f"curv_{p.parent.name}_{p.stem.replace('_model', '')}"
        entries.append((lab, "P0C_curvature", p))
    for p in sorted((ROOT / "curvature_ext").glob("*/[a-z]*_model.npz")):
        lab = f"curv_ext_{p.parent.name}_{p.stem.replace('_model', '')}"
        entries.append((lab, "P0C_curvature_ext", p))
    # candidate 100 and screen30
    for p in sorted((ROOT / "candidates").glob("*/final_model.npz")):
        entries.append((f"cand_{p.parent.name}", "A_candidates_100", p))
    for p in sorted((ROOT / "screen").glob("*/final_model.npz")):
        entries.append((f"screen_{p.parent.name}", "A_screen30", p))
    # selected 7-shot and release
    for sub, fam in [("final_selected_7shot", "selected_7shot"),
                     ("final_selected_release", "selected_release"),
                     ("schur_ext_release", "P0C_schur_release"),
                     ("early_schur4_release", "P0C_schur4_release")]:
        p = ROOT / sub / "final_model.npz"
        if p.is_file():
            entries.append((sub, fam, p))
    # blind final models
    for p in sorted((ROOT / "blind").glob("*/final_model.npz")):
        entries.append((f"blind_{p.parent.name}", "blind", p))
    # release sequences
    for p in sorted((ROOT / "release").glob("*/final_model.npz")):
        entries.append((f"release_{p.parent.name}", "P1_release", p))
    # EKI
    for p in sorted((ROOT / "eki").glob("*_final_model.npz")):
        entries.append((p.name.replace("_final_model.npz", ""), "P1_EKI", p))
    # EKI ensemble means
    for p in sorted((ROOT / "eki").glob("*_ensemble_mean_model.npz")):
        entries.append((p.name.replace("_ensemble_mean_model.npz", "") + "_mean",
                        "P1_EKI_mean", p))
    # blind
    for p in sorted((ROOT / "blind").glob("*/final_model.npz")):
        entries.append((f"blind_{p.parent.name}", "blind", p))
    # noisy selected variants
    for p in sorted((ROOT / "noise").glob("*/final_model.npz")):
        entries.append((f"noise_{p.parent.name}", "A_noise", p))
    for p in sorted((ROOT / "a_extra").glob("*/final_model.npz")):
        entries.append((f"aextra_{p.parent.name}", "A_continuation", p))
    rows, allm = [], {}
    seen = set()
    for label, fam, p in entries:
        p = Path(p)
        if not p.is_file() or str(p) in seen:
            continue
        seen.add(str(p))
        try:
            if fam == "blind":
                from round9_invert import blind_truth_model
                truth_use = blind_truth_model("blind_geometry")
            else:
                truth_use = truth
            row, fm = flat_metric_row(label, fam, p, truth_use)
        except Exception as e:
            print("skip metric", label, e)
            continue
        rows.append(row)
        allm[label] = fm
    save_csv(OUT / "tables" / "main_metrics.csv", rows)
    save_json(OUT / "configs" / "main_metrics.json", allm)
    return rows


def write_spectral_audit():
    src = ROOT / "spectral_audit" / "spectral_audit.json"
    if not src.is_file():
        return
    d = read_json(src)
    rows = []
    for r in d.get("filter_gain_and_energy_audit", []):
        rows.append({k: v for k, v in r.items() if k != "per_shot"})
    save_csv(OUT / "tables" / "spectral_gain_energy_audit.csv", rows)
    sens = [{k: v for k, v in r.items()} for r in
            d.get("window_pad_demean_fixed_R2_sensitivity", [])]
    save_csv(OUT / "tables" / "spectral_window_pad_demean_sensitivity.csv", sens)
    save_json(OUT / "configs" / "spectral_audit.json", d)
    # figure: spectra + gain curves
    spec = []
    sp = ROOT / "spectral_audit" / "spectra.csv"
    if sp.is_file():
        with sp.open(newline="") as f:
            spec = list(csv.DictReader(f))
    if spec:
        freq = np.array([float(r["freq_Hz"]) for r in spec])
        s_amp = np.array([float(r["source_amp_norm"]) for r in spec])
        obs_p = np.array([float(r["obs_power_mean"]) for r in spec])
        res_p = np.array([float(r["residual_R2_power_mean"]) for r in spec])
        fig, axes = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
        ax = axes[0]
        ax.semilogy(freq, np.maximum(s_amp, 1e-12), label="30 Hz Ricker |W(f)|/max")
        if obs_p.max() > 0:
            ax.semilogy(freq, obs_p / obs_p.max(), label="Observed power (norm)")
        if res_p.max() > 0:
            ax.semilogy(freq, res_p / res_p.max(), label="R2 residual power (norm)")
        for v in (5, 10, 20, 30, 40, 55):
            ax.axvline(v, color="grey", ls=":", lw=.6)
        ax.set_xlim(0, 70); ax.grid(alpha=.3); ax.legend(fontsize=8)
        ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Normalized amplitude/power")
        ax.set_title("Spectral audit: weak low-frequency tail vs dominant band")
        # gain curves for selected variants at 10 Hz
        from types import SimpleNamespace
        from round9_noise_audit import ricker_w
        from round9_core import build_gain, default_nfft
        ax2 = axes[1]
        srcw = SimpleNamespace(w=ricker_w(30.0))
        nt = 801; nfft = default_nfft(nt)
        f = np.fft.rfftfreq(nfft, 0.001)
        for var, eps, floor, lab in [("raw", .01, .01, "raw"),
                                     ("sqrt", .01, .01, "sqrt"),
                                     ("deconv", .01, .01, "deconv floor .01"),
                                     ("wiener", .01, .01, "wiener eps .01"),
                                     ("wiener", .03, .01, "wiener eps .03"),
                                     ("invsqrt", .01, .01, "invsqrt eps .01")]:
            g, _ = build_gain(srcw, nfft, 10.0, var, eps, floor, 100.0, 2.0, 2.0)
            ax2.plot(f, g[:, 0], label=lab)
        ax2.set_xlim(0, 20); ax2.set_xlabel("Frequency (Hz)")
        ax2.set_ylabel("Zero-phase gain"); ax2.grid(alpha=.3); ax2.legend(fontsize=7)
        ax2.set_title("Spectral compensation gains (cutoff 10 Hz)")
        fig.savefig(OUT / "figures" / "spectral_audit.png", dpi=170)
        fig.savefig(OUT / "figures" / "spectral_audit.pdf")
        plt.close(fig)
    # tables for adjoint/FD
    adj = d.get("pipeline_adjoint_dot_tests", [])
    fd = d.get("objective_directional_checks", [])
    save_csv(OUT / "tables" / "spectral_adjoint_checks.csv",
             [{"config": json.dumps(r["config"], sort_keys=True),
               "dot_forward_y": r["dot_forward_y"],
               "dot_x_adjoint": r["dot_x_adjoint"],
               "relative_error": r["relative_error"]} for r in adj])
    save_csv(OUT / "tables" / "spectral_directional_checks.csv",
             [{"variant": r["variant"], "eps": r["eps"], "taper_frac": r["taper_frac"],
               "demean": r["demean"], "nfft": r["nfft"],
               "max_relative": max((x["relative"] for x in r["check"]["checks"]), default=None),
               "all_sign_agree": all(x["sign_agree"] for x in r["check"]["checks"]),
               "normalized_data_loss_M0": r["normalized_data_loss_M0"]} for r in fd])


def write_screen_candidates():
    rows = []
    for root, tag in ((ROOT / "screen", "screen30"), (ROOT / "candidates", "candidate100")):
        if not root.exists():
            continue
        for p in sorted(root.glob("*/r9_summary.json")):
            d = read_json(p)
            if not d.get("complete"):
                continue
            st = d["stages"][0]
            val = d.get("final_validation_raw", {}) or {}
            per = val.get("per_shot", []) or []
            fm = d.get("final_metrics_r9", {}) or {}
            comp = st["components"][0]
            rows.append({
                "stage": tag, "label": d["label"], "variant": d["variant"],
                "eps": d["eps"], "floor": d["floor"], "fmin": d["fmin"],
                "fmax_extra": d["fmax_extra"], "cap": d["cap"],
                "taper_frac": d["taper_frac"], "demean": d["demean"],
                "nfft": d["nfft"], "holdout_shots": ",".join(map(str, d.get("holdout_shots", []))),
                "gain_max": comp["gain_meta"].get("gain_max"),
                "iterations_nit": st["iterations_nit"],
                "objective_final": st["objective_final"],
                "forward": st["objective_forward"], "adjoint": st["objective_adjoint"],
                "seconds": st["seconds"],
                "val_raw_norm_l2": val.get("val_raw_norm_l2"),
                "val_raw_mean_shot": float(np.mean([x["raw_norm_l2"] for x in per])) if per else None,
                "val_raw_relative_l2": val.get("val_raw_relative_l2"),
                "train_raw_relative_l2": val.get("train_raw_relative_l2"),
                **{k: fm.get(k) for k in (
                    "sw_signed_contrast_recovery", "sw_middle_mean", "sw_deep_mean",
                    "sw_nrmse_global", "mean_six_nrmse_global", "cc_nrmse_global",
                    "phi_nrmse_global", "sw_middle_bias", "sw_deep_bias")},
            })
    save_csv(OUT / "tables" / "screen_and_candidates.csv", rows)
    # bar chart of validation error screen/candidate
    if rows:
        for tag, fn in (("screen30", "screen_validation.png"),
                        ("candidate100", "candidate_validation.png")):
            sub = [r for r in rows if r["stage"] == tag and r["val_raw_mean_shot"] is not None]
            if not sub:
                continue
            sub = sorted(sub, key=lambda r: r["val_raw_mean_shot"])
            fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(sub) + 2), 4), layout="constrained")
            ax.bar(range(len(sub)), [r["val_raw_mean_shot"] for r in sub], color="C0")
            ax.set_xticks(range(len(sub)))
            ax.set_xticklabels([r["label"].replace("scr_", "").replace("cand_", "")
                                for r in sub], rotation=50, ha="right", fontsize=7)
            ax.set_ylabel("held-out raw normalized L2 (mean 2 shots)")
            ax.set_title(f"Validation metric ({tag}; truth metrics not used for selection)")
            ax.grid(axis="y", alpha=.3)
            fig.savefig(OUT / "figures" / fn, dpi=170)
            plt.close(fig)


def write_jacobian_tables():
    src = ROOT / "jacobian" / "jacobian_summary.json"
    if not src.is_file():
        return
    d = read_json(src)
    save_json(OUT / "configs" / "jacobian_summary.json", d)
    frows, hrows, rrows, wrows, steprows, jrows = [], [], [], [], [], []
    for state, st in d["states"].items():
        jrows.append({
            "state": state, "central_h": st["central_h"],
            "projection_rmse_max": max(st["projection_rmse_to_1x10"].values()),
            **st["random_Jv_JTv_check"],
            "seconds": st["seconds"],
        })
        for s in st["step_size_convergence"]:
            steprows.append({"state": state, **s})
        for fname, fr in st["filters"].items():
            frows.append({
                "state": state, "filter": fname, "cutoff_Hz": fr["cutoff_Hz"],
                "variant": fr["variant"], "normalization": fr["normalization"],
                "gain_max": fr["gain_meta"].get("gain_max"),
                "gain_min": fr["gain_meta"].get("gain_min"),
                "frobenius_norm": fr["frobenius_norm"],
                "condition_number_global": fr["condition_number_global"],
                "condition_number_column_normalized": fr["condition_number_column_normalized"],
                "fixed_sw_min_sv_global": fr["fixed_sw_gram_singular_values_global"][-1],
                "fixed_sw_max_sv_global": fr["fixed_sw_gram_singular_values_global"][0],
                "phi_cc_cos_max": fr["block_correlations_global"]["phi_cc"]["max_abs_cos"],
                "phi_sw_cos_max": fr["block_correlations_global"]["phi_sw"]["max_abs_cos"],
                "cc_sw_cos_max": fr["block_correlations_global"]["cc_sw"]["max_abs_cos"],
                "phi_sw_subspace_min_angle_deg": fr["block_correlations_global"]["phi_sw"]["subspace_angles_deg"].get("min_deg"),
                "cc_sw_subspace_min_angle_deg": fr["block_correlations_global"]["cc_sw"]["subspace_angles_deg"].get("min_deg"),
                "phi_cc_subspace_min_angle_deg": fr["block_correlations_global"]["phi_cc"]["subspace_angles_deg"].get("min_deg"),
            })
            for basis in ("global", "columnnorm"):
                for lam, he in fr["conditional_sw_Heff"].items():
                    if not lam.startswith(basis):
                        continue
                    hrows.append({
                        "state": state, "filter": fname, "basis": basis,
                        "lambda_rel": he["lambda_relative_trace_scale"],
                        "lambda_abs": he["lambda_absolute"],
                        "max_singular": he["singular_values"][0],
                        "min_singular": he["singular_values"][-1],
                        "condition_singular": he["condition_number_singular"],
                        "negative_eigenvalue_count": he["negative_eigenvalue_count"],
                        "rank_1e-1": he["rank_relative_thresholds"]["0.1"],
                        "rank_1e-2": he["rank_relative_thresholds"]["0.01"],
                        "rank_1e-3": he["rank_relative_thresholds"]["0.001"],
                        "rank_1e-4": he["rank_relative_thresholds"]["0.0001"],
                    })
            for rr in fr["resolution_impulse_and_adjacent_tests"]:
                rrows.append({
                    "state": state, "filter": fname, "type": rr["type"],
                    "index": rr["index"],
                    "fixed_data_norm_sq": rr["fixed_data_norm_sq_per_unit"],
                    "compensated_data_norm_sq": rr["compensated_data_norm_sq_per_unit"],
                    "ratio_comp_over_fixed": rr["ratio_comp_over_fixed"],
                })
            for w in fr["weakest_vectors"]:
                wrows.append({
                    "state": state, "filter": fname, "spectrum": w["spectrum"],
                    "singular_index_from_smallest": w["singular_index_from_smallest"],
                    "singular_value": w["singular_value"],
                    **{f"block_l2_{k}": w["block_l2_norm"][k] for k in PCS_KEYS},
                })
    for state, st in d["states"].items():
        for i, t in enumerate(st.get("nonlinear_weak_direction_tests", [])):
            wrows.append({"state": state, "filter": "comp_deconv_c10_global_nonlinear",
                          "spectrum": "nonlinear_test", "direction": i,
                          "singular_value": t.get("singular_value"),
                          "alpha": t.get("alpha"),
                          "alpha_max_safe": t.get("alpha_max_safe"),
                          "raw_nonlinear_relative_error_plus": t.get("raw_nonlinear_relative_error_plus"),
                          "raw_nonlinear_relative_error_minus": t.get("raw_nonlinear_relative_error_minus"),
                          "linear_val_raw_norm_l2": t.get("linear_val_raw_norm_l2"),
                          "nonlinear_val_raw_norm_l2_plus": t.get("nonlinear_val_raw_norm_l2_plus"),
                          "nonlinear_val_raw_norm_l2_minus": t.get("nonlinear_val_raw_norm_l2_minus"),
                          "equivalent_alpha_at_30dB_noise_raw_norm": t.get("equivalent_alpha_at_30dB_noise_raw_norm"),
                          "equivalent_alpha_at_20dB_noise_raw_norm": t.get("equivalent_alpha_at_20dB_noise_raw_norm")})
    for fn, rows in [("jacobian_filters.csv", frows), ("jacobian_heff_lambda.csv", hrows),
                     ("jacobian_resolution.csv", rrows), ("jacobian_weak_vectors.csv", wrows),
                     ("jacobian_step_convergence.csv", steprows),
                     ("jacobian_jv_jtv.csv", jrows)]:
        if rows:
            save_csv(OUT / "tables" / fn, rows)
    # plot singular spectra and Heff comparison
    if frows:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
        for state in d["states"]:
            for fname, fr in d["states"][state]["filters"].items():
                if fname in ("comp_deconv_c10_global", "comp_deconv_c10_equal3"):
                    sv = fr["singular_values_column_normalized"]
                    axes[0].semilogy(range(1, len(sv) + 1), np.maximum(sv, 1e-16),
                                     label=f"{state} {fname.split('_')[2]}")
        axes[0].set_xlabel("Singular index"); axes[0].set_ylabel("Column-normalized singular value")
        axes[0].set_title("1x10 Jacobian spectra"); axes[0].grid(alpha=.3); axes[0].legend(fontsize=6)
        # Heff vs lambda for early state comp_c10
        st = d["states"].get("d1_020") or next(iter(d["states"].values()))
        fr = st["filters"].get("comp_deconv_c10_global")
        if fr:
            lams = sorted({he["lambda_relative_trace_scale"] for k, he in fr["conditional_sw_Heff"].items() if k.startswith("global")})
            mins = [fr["conditional_sw_Heff"][f"global_lam{l:g}"]["singular_values"][-1] for l in lams]
            maxs = [fr["conditional_sw_Heff"][f"global_lam{l:g}"]["singular_values"][0] for l in lams]
            axes[1].semilogx([max(l, 1e-12) for l in lams], np.maximum(mins, 1e-16),
                             "o-", label="H_eff min singular")
            axes[1].semilogx([max(l, 1e-12) for l in lams], np.maximum(maxs, 1e-16),
                             "s-", label="H_eff max singular")
            axes[1].axhline(fr["fixed_sw_gram_singular_values_global"][-1], color="k", ls="--",
                            label="fixed phi/C Sw min singular")
            axes[1].set_xlabel("lambda relative"); axes[1].set_ylabel("Singular value")
            axes[1].set_title(f"{st['label'] if 'label' in st else 'd1_020'} conditional Sw identifiability")
            axes[1].grid(alpha=.3); axes[1].legend(fontsize=7)
        fig.savefig(OUT / "figures" / "jacobian_spectra.png", dpi=170)
        fig.savefig(OUT / "figures" / "jacobian_spectra.pdf")
        plt.close(fig)


def write_curvature()    :
    rows = []
    for root in (ROOT / "curvature", ROOT / "curvature_ext"):
        if not root.exists():
            continue
        d = read_json(root / "curvature_summary.json")
        save_json(OUT / "configs" / f"{root.name}_summary.json", d)
        for state, v in d.get("states", {}).items():
            for m, r in v.get("runs", {}).items():
                fm = r.get("metrics_r9", {})
                rows.append({
                    "source": root.name, "state": state, "method": m,
                    "iterations_accepted": r.get("iterations_accepted", r.get("iterations_nit")),
                    "jacobian_evaluations": r.get("jacobian_evaluations"),
                    "forward": r.get("forward"), "adjoint": r.get("adjoint", 0),
                    "seconds": r.get("seconds"),
                    "objective_final": r.get("objective_final"),
                    **{k: fm.get(k) for k in (
                        "sw_middle_mean", "sw_deep_mean", "sw_signed_contrast_recovery",
                        "sw_nrmse_global", "mean_six_nrmse_global", "phi_nrmse_global",
                        "cc_nrmse_global", "sw_rmse_global", "sw_middle_bias",
                        "sw_deep_bias", "sw_interface1_error_rows", "sw_interface2_error_rows")},
                })
            for m, r in v.get("sequence_runs", {}).items():
                fm = r.get("metrics_r9", {})
                rows.append({
                    "source": root.name, "state": state, "method": m,
                    "iterations_accepted": sum(x["iterations_nit"] for x in r.get("stages", [])),
                    "jacobian_evaluations": None,
                    "forward": r.get("forward"), "adjoint": r.get("adjoint"),
                    "seconds": r.get("seconds"),
                    "objective_final": r["stages"][-1]["objective_final"] if r.get("stages") else None,
                    **{k: fm.get(k) for k in (
                        "sw_middle_mean", "sw_deep_mean", "sw_signed_contrast_recovery",
                        "sw_nrmse_global", "mean_six_nrmse_global", "phi_nrmse_global",
                        "cc_nrmse_global", "sw_rmse_global", "sw_middle_bias",
                        "sw_deep_bias", "sw_interface1_error_rows", "sw_interface2_error_rows")},
                })
    if rows:
        save_csv(OUT / "tables" / "curvature_summary.csv", rows)
        # bar chart Sw contrast and NRMSE per state/method
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
        labels = [f"{r['source'][:3]}:{r['state']}:{r['method']}" for r in rows]
        x = np.arange(len(rows))
        axes[0].bar(x, [r.get("sw_signed_contrast_recovery") or 0 for r in rows], color="C1")
        axes[0].axhline(0.7, color="k", ls="--", lw=.8, label="challenge 0.70")
        axes[0].axhline(1.3, color="k", ls=":", lw=.8, label="challenge 1.30")
        axes[0].set_ylabel("Sw deep-minus-middle contrast recovery")
        axes[1].bar(x, [r.get("sw_nrmse_global") or 0 for r in rows], color="C0")
        axes[1].axhline(0.15, color="k", ls="--", lw=.8, label="challenge <15%")
        axes[1].axhline(0.10, color="r", ls=":", lw=.8, label="stretch <10%")
        axes[1].set_ylabel("Sw NRMSE (global)")
        for ax in axes:
            ax.set_xticks(x); ax.set_xticklabels(labels, rotation=65, ha="right", fontsize=6)
            ax.grid(axis="y", alpha=.3); ax.legend(fontsize=7)
        fig.suptitle("Curvature / alternating method comparison (truth posthoc)")
        fig.savefig(OUT / "figures" / "curvature_comparison.png", dpi=170)
        fig.savefig(OUT / "figures" / "curvature_comparison.pdf")
        plt.close(fig)


def write_release_eki():
    for src, dst in [(ROOT / "release" / "release_summary.csv", OUT / "tables" / "release_summary.csv"),
                     (ROOT / "eki" / "eki_summary.csv", OUT / "tables" / "eki_summary.csv")]:
        if src.is_file():
            shutil.copy2(src, dst)
    for p in [ROOT / "release" / "release_summary_all.json", ROOT / "eki" / "eki_summary.json"]:
        if p.is_file():
            save_json(OUT / "configs" / p.name, read_json(p))
    if (ROOT / "eki" / "eki_summary.json").is_file():
        d = read_json(ROOT / "eki" / "eki_summary.json")
        cases = d.get("cases", {})
        if cases:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
            keys = list(cases)
            axes[0].bar(range(len(keys)),
                        [np.mean(list(cases[k]["collapse_ratio_relative_range"].values()))
                         for k in keys], color="C2")
            axes[0].set_xticks(range(len(keys))); axes[0].set_xticklabels(keys, rotation=30, ha="right", fontsize=7)
            axes[0].set_ylabel("ensemble spread ratio final/initial")
            axes[0].set_title("EKI ensemble collapse (not a confidence interval)")
            axes[1].plot(range(len(keys)),
                         [cases[k]["final_metrics"]["sw_signed_contrast_recovery"] for k in keys],
                         "o-", label="Sw contrast recovery")
            axes[1].plot(range(len(keys)),
                         [cases[k]["final_metrics"]["sw_nrmse_global"] for k in keys],
                         "s-", label="Sw NRMSE")
            axes[1].set_xticks(range(len(keys))); axes[1].set_xticklabels(keys, rotation=30, ha="right", fontsize=7)
            axes[1].grid(alpha=.3); axes[1].legend(fontsize=7)
            fig.savefig(OUT / "figures" / "eki_summary.png", dpi=170)
            fig.savefig(OUT / "figures" / "eki_summary.pdf")
            plt.close(fig)


def write_monitoring():
    # R2 round7-style compatibility run
    summ = ROOT / "monitor_r2_r7style" / "monitor_summary.json"
    rows = []
    if summ.is_file():
        d = read_json(summ)
        for v, vm in d.get("variants", {}).items():
            sw = vm.get("sw", {})
            rows.append({
                "baseline": "R2_rel_raw_d1_2d", "variant": v,
                **{k: sw.get(k) for k in (
                    "whole_rmse", "reservoir_rmse", "outside_reservoir_rmse",
                    "relative_l2_whole", "relative_l2_reservoir",
                    "outside_reservoir_max_abs")},
                "truth_reservoir_rms": sw.get("truth_reservoir_rms"),
                "seconds": vm.get("seconds"),
            })
        save_csv(OUT / "tables" / "monitor_r2_r7style.csv", rows)
        save_json(OUT / "configs" / "monitor_r2_r7style.json", d)
        for fig in (ROOT / "monitor_r2_r7style" / "figures").glob("Fig0[678].*"):
            if fig.suffix in (".png", ".pdf"):
                shutil.copy2(fig, OUT / "figures" / f"R2_{fig.name}")
    # Round7 A/C/E existing
    r7rows = []
    for lab, folder in [("R7_A_M0", "runs/round7/monitor/A"),
                        ("R7_C_s8", "runs/round7/monitor/C_s8"),
                        ("R7_E_s8", "runs/round7/monitor/E_s8")]:
        p = REPO / folder / "monitor_summary.json"
        if not p.is_file():
            continue
        d = read_json(p)
        for v, vm in d.get("variants", {}).items():
            sw = vm.get("sw", {})
            r7rows.append({
                "baseline": lab, "variant": v,
                **{k: sw.get(k) for k in (
                    "whole_rmse", "reservoir_rmse", "outside_reservoir_rmse",
                    "relative_l2_whole", "relative_l2_reservoir",
                    "outside_reservoir_max_abs")},
                "truth_reservoir_rms": sw.get("truth_reservoir_rms"),
                "seconds": vm.get("seconds"),
            })
    if r7rows:
        save_csv(OUT / "tables" / "monitor_round7_reference.csv", r7rows)
    # new candidate round7-style Fig6-8 compatibility run
    if (ROOT / "monitor_selected_r7style" / "monitor_summary.json").is_file():
        d = read_json(ROOT / "monitor_selected_r7style" / "monitor_summary.json")
        srows = []
        for v, vm in d.get("variants", {}).items():
            sw = vm.get("sw", {})
            srows.append({
                "baseline": "selected_round9_release", "variant": v,
                **{k: sw.get(k) for k in (
                    "whole_rmse", "reservoir_rmse", "outside_reservoir_rmse",
                    "relative_l2_whole", "relative_l2_reservoir",
                    "outside_reservoir_max_abs")},
                "truth_reservoir_rms": sw.get("truth_reservoir_rms"),
                "seconds": vm.get("seconds"),
            })
        save_csv(OUT / "tables" / "monitor_selected_r7style.csv", srows)
        for fig in (ROOT / "monitor_selected_r7style" / "figures").glob("Fig0[678].*"):
            if fig.suffix in (".png", ".pdf"):
                shutil.copy2(fig, OUT / "figures" / f"selected_{fig.name}")
    # Round9 enhanced monitor runs
    m9rows = []
    for p in sorted(ROOT.glob("monitor9/*/monitor9_summary.json")):
        d = read_json(p)
        if not d.get("complete"):
            continue
        met = d.get("final_delta_metrics", {})
        cfg = d.get("config", {})
        m9rows.append({
            "label": d.get("label"), "run_dir": str(p.parent),
            "baseline_checkpoint": d.get("baseline_checkpoint"),
            "baseline_label": d.get("baseline_label"),
            "scenario": cfg.get("scenario"),
            "fixed_background": cfg.get("fixed_background"),
            "dd_weight": cfg.get("dd_weight"), "pure_dd": cfg.get("pure_dd"),
            "reg_l1": cfg.get("reg_l1"), "reg_tv": cfg.get("reg_tv"),
            "schedule": json.dumps(cfg.get("schedule")),
            "noise_mode": cfg.get("noise_mode"), "snr_db": cfg.get("snr_db"),
            "wavelet_mismatch_hz": cfg.get("wavelet_mismatch_hz"),
            "support_reeval": cfg.get("support_reeval"),
            "whole_rmse": met.get("whole_rmse"), "relative_l2_whole": met.get("relative_l2_whole"),
            "truth_delta_rms": met.get("truth_delta_rms"),
            "region_rmse": met.get("region_rmse"),
            "outside_region_rmse": met.get("outside_region_rmse"),
            "outside_region_max_abs": met.get("outside_region_estimate_max_abs"),
            "truth_delta_max_abs": met.get("truth_delta_max_abs"),
            "estimate_delta_max_abs": met.get("estimate_delta_max_abs"),
            "estimate_delta_mean": met.get("estimate_delta_mean"),
            "forward_total": d.get("forward_total"), "adjoint_total": d.get("adjoint_total"),
            "seconds_total": d.get("seconds_total"),
        })
        save_json(OUT / "configs" / f"{p.parent.name}.json", d)
        # copy map figure
        fig = p.parent / "figures" / "monitor9_delta.png"
        if fig.is_file():
            shutil.copy2(fig, OUT / "figures" / f"{p.parent.name}_delta.png")
            pdf = fig.with_suffix(".pdf")
            if pdf.is_file():
                shutil.copy2(pdf, OUT / "figures" / f"{p.parent.name}_delta.pdf")
    if m9rows:
        save_csv(OUT / "tables" / "monitor9_summary.csv", m9rows)
        # bar chart delta relative L2 / truth vs estimates across configs
        fig, axes = plt.subplots(1, 2, figsize=(12, max(3.5, 0.3 * len(m9rows) + 1.5)),
                                 layout="constrained")
        y = np.arange(len(m9rows))
        axes[0].barh(y, [r["relative_l2_whole"] or 0 for r in m9rows], color="C3")
        axes[0].set_yticks(y); axes[0].set_yticklabels([r["label"] for r in m9rows], fontsize=6)
        axes[0].set_xlabel("ΔSw relative L2 (whole model)")
        axes[0].set_title("Round-9 monitor runs: ΔSw error")
        axes[1].barh(y - 0.2, [r["truth_delta_max_abs"] or 0 for r in m9rows],
                     height=.4, label="truth max |ΔSw|")
        axes[1].barh(y + 0.2, [r["estimate_delta_max_abs"] or 0 for r in m9rows],
                     height=.4, label="estimate max |ΔSw|")
        axes[1].set_yticks(y); axes[1].set_yticklabels([])
        axes[1].set_xlabel("Peak |ΔSw|"); axes[1].legend(fontsize=7)
        fig.savefig(OUT / "figures" / "monitor9_comparison.png", dpi=170)
        fig.savefig(OUT / "figures" / "monitor9_comparison.pdf")
        plt.close(fig)


def write_checks_summary():
    rows = []
    aud = ROOT / "spectral_audit" / "spectral_audit.json"
    if aud.is_file():
        d = read_json(aud)
        for r in d.get("pipeline_adjoint_dot_tests", []):
            rows.append({"check": "pipeline_adjoint_dot", "detail": json.dumps(r["config"], sort_keys=True),
                         "value": r["relative_error"], "threshold": 1e-3,
                         "pass": bool(r["relative_error"] < 1e-3)})
        for r in d.get("objective_directional_checks", []):
            mx = max((x["relative"] for x in r["check"]["checks"]), default=None)
            signs = all(x["sign_agree"] for x in r["check"]["checks"])
            rows.append({"check": "spectral_objective_directional",
                         "detail": f"{r['variant']} eps={r['eps']} taper={r['taper_frac']} demean={r['demean']} nfft={r['nfft']}",
                         "value": mx, "threshold": 2e-2,
                         "pass": bool(signs and mx is not None and mx < 2e-2)})
    # d1 / candidate directional checks
    for p in [ROOT / "d1_traj" / "r9_summary.json"]:
        if p.is_file():
            d = read_json(p)
            for st in d.get("stages", []):
                chk = st.get("directional_check")
                if chk:
                    mx = max((x["relative"] for x in chk["checks"]), default=None)
                    signs = all(x["sign_agree"] for x in chk["checks"])
                    rows.append({"check": "objective_directional_d1", "detail": "1x10 deconv 10Hz M0",
                                 "value": mx, "threshold": 2e-2,
                                 "pass": bool(signs and mx is not None and mx < 2e-2)})
    jacp = ROOT / "jacobian" / "jacobian_summary.json"
    if jacp.is_file():
        d = read_json(jacp)
        for st, s in d.get("states", {}).items():
            jv = s["random_Jv_JTv_check"]
            rows.append({"check": "random_Jv_combined_forward", "detail": st,
                         "value": jv["Jv_combined_forward_rel_error"], "threshold": 1e-2,
                         "pass": bool(jv["Jv_combined_forward_rel_error"] < 1e-2)})
            rows.append({"check": "random_JTv_adjoint_dot", "detail": st,
                         "value": jv["JTv_relative_error_correct_half"], "threshold": 1e-2,
                         "pass": bool(jv["JTv_relative_error_correct_half"] < 1e-2)})
    curvp = ROOT / "curvature" / "curvature_summary.json"
    if curvp.is_file():
        d = read_json(curvp)
        for st, v in d.get("states", {}).items():
            eq = v.get("runs", {}).get("schur", {}).get("schur_equivalence_same_damping")
            if eq:
                rows.append({"check": "schur_full_equivalence",
                             "detail": f"{st} same damping",
                             "value": eq["relative_difference"], "threshold": 1e-10,
                             "pass": bool(eq["relative_difference"] < 1e-10)})
    mon = ROOT / "monitor9" / "r2_shared_dd01_l1tv" / "monitor9_summary.json"
    if mon.is_file():
        d = read_json(mon)
        fd = d.get("fd_check") or {}
        for r in fd.get("checks", []):
            if abs(r["h"] - 3e-4) < 1e-12:
                rows.append({"check": "monitor_shared_block_directional_h3e-4",
                             "detail": r["group"], "value": r["relative"],
                             "threshold": 0.25,
                             "pass": bool(r["sign_agree"] and r["relative"] < 0.25)})
    mg = ROOT / "monitor_gradcheck.json"
    if mg.is_file():
        d = read_json(mg)
        for r in d.get("checks", []):
            if abs(r["h"] - 3e-3) < 1e-12:
                rows.append({"check": "monitor_shared_block_directional_h3e-3",
                             "detail": r["group"], "value": r["relative"],
                             "threshold": 0.1,
                             "pass": bool(r["sign_agree"] and r["relative"] < 0.1)})
    if rows:
        save_csv(OUT / "tables" / "checks_summary.csv", rows)
        save_json(OUT / "configs" / "checks_summary.json", rows)


def write_residual_artifacts():
    rows = []
    for d in sorted(ROOT.glob("residuals_*")):
        sp = d / "residual_summary.json"
        if not sp.is_file():
            continue
        r = read_json(sp)
        lab = r.get("label", d.name.replace("residuals_", ""))
        for b in r.get("bands", []):
            rows.append({"label": lab, **b})
        for fn in ("residual_gathers.png", "residual_gathers.pdf",
                   "residual_spectrum.png", "residual_spectrum.pdf"):
            fp = d / fn
            if fp.is_file():
                shutil.copy2(fp, OUT / "figures" / f"{lab}_{fn}")
        for fn in ("band_spectra.csv", "per_shot_residual.csv", "residual_summary.json"):
            fp = d / fn
            if fp.is_file():
                dst = OUT / ("tables" if fn.endswith(".csv") else "configs") / f"{lab}_{fn}"
                shutil.copy2(fp, dst)
    if rows:
        save_csv(OUT / "tables" / "residual_band_energy.csv", rows)
    if (ROOT / "monitor_gradcheck.json").is_file():
        save_json(OUT / "configs" / "monitor_gradcheck.json",
                  read_json(ROOT / "monitor_gradcheck.json"))


def write_noise_and_blind():
    for p in sorted((ROOT / "noise").glob("*/r9_summary.json")):
        d = read_json(p)
        if not d.get("complete"):
            continue
        # noise_audit handles details; table already in noise_audit output
    if (ROOT / "noise_audit" / "noise_audit.csv").is_file():
        shutil.copy2(ROOT / "noise_audit" / "noise_audit.csv",
                     OUT / "tables" / "noise_audit.csv")
        save_json(OUT / "configs" / "noise_audit.json",
                  read_json(ROOT / "noise_audit" / "noise_audit.json"))
    rows = []
    for p in sorted((ROOT / "noise").glob("*/r9_summary.json")):
        d = read_json(p)
        if not d.get("complete"):
            continue
        fm = d.get("final_metrics_r9", {})
        val = d.get("final_validation_raw", {}) or {}
        rows.append({
            "label": d.get("label"), "variant": d.get("variant"),
            "noise_mode": (d.get("noise") or {}).get("mode"),
            "snr_db": (d.get("noise") or {}).get("snr_db"),
            "noise_seed": (d.get("noise") or {}).get("seed"),
            "sw_middle_mean": fm.get("sw_middle_mean"), "sw_deep_mean": fm.get("sw_deep_mean"),
            "sw_contrast_recovery": fm.get("sw_signed_contrast_recovery"),
            "sw_nrmse": fm.get("sw_nrmse_global"),
            "mean_six_nrmse": fm.get("mean_six_nrmse_global"),
            "val_raw_norm_l2": val.get("val_raw_norm_l2"),
            "seconds": d.get("cost", {}).get("seconds_total"),
        })
    if rows:
        save_csv(OUT / "tables" / "noise_trials.csv", rows)
    brows = []
    for p in sorted((ROOT / "blind").glob("*/r9_summary.json")):
        d = read_json(p)
        if not d.get("complete"):
            continue
        fm = d.get("final_metrics_r9", {})
        brows.append({
            "label": d.get("label"), "truth_model": d.get("truth_model"),
            "variant": d.get("variant"), "noise_mode": (d.get("noise") or {}).get("mode"),
            "snr_db": (d.get("noise") or {}).get("snr_db"),
            "sw_middle_mean": fm.get("sw_middle_mean"), "sw_deep_mean": fm.get("sw_deep_mean"),
            "sw_contrast_recovery": fm.get("sw_signed_contrast_recovery"),
            "sw_nrmse": fm.get("sw_nrmse_global"),
            "mean_six_nrmse": fm.get("mean_six_nrmse_global"),
            "cc_nrmse": fm.get("cc_nrmse_global"),
            "seconds": d.get("cost", {}).get("seconds_total"),
        })
    if brows:
        save_csv(OUT / "tables" / "blind_tests.csv", brows)


def write_primary_figures(truth, primary_path):
    p = Path(primary_path)
    if not p.is_file():
        return None
    model = load_model_npz(p)
    _, _, m0 = truth_models()
    work = ROOT / "primary_fig_work"
    write_matrix_run_outputs(work, model, truth, m0, C_MAIN, C_MAIN, C_MAIN, C_MAIN,
                             extra_summary={"primary_model": str(p)}, plot=True)
    for f in (work / "figures").glob("*"):
        if f.suffix in (".png", ".pdf", ".json"):
            shutil.copy2(f, OUT / "figures" / f.name)
    save_arrays_path = OUT / "configs" / "primary_final_model.npz"
    with np.load(p) as z:
        save_dict = {k: z[k] for k in z.files}
    np.savez_compressed(save_arrays_path, **save_dict)
    return model



def write_extra_paper_figures(truth):
    _, _, m0 = truth_models()
    extras = [
        (ROOT / "final_selected_release" / "final_model.npz", "selected_release"),
        (REPO / "runs/round8/rel_raw_d1_2d/final_model.npz", "R2"),
        (ROOT / "schur_ext_release" / "final_model.npz", "schur_ext_release"),
    ]
    for path, tag in extras:
        if not path.is_file():
            continue
        model = load_model_npz(path)
        work = ROOT / "primary_fig_work" / tag
        write_matrix_run_outputs(work, model, truth, m0, C_MAIN, C_MAIN,
                                 C_MAIN, C_MAIN,
                                 extra_summary={"label": tag}, plot=True)
        for fn in ("Fig04.png", "Fig04.pdf", "Fig05.png", "Fig05.pdf",
                   "audit.json", "figure_meta.json"):
            fp = work / "figures" / fn
            if fp.is_file():
                dst = OUT / "figures" / f"{tag}_{fn}"
                shutil.copy2(fp, dst)


def copy_scripts_manifest():
    sdir = OUT / "scripts"
    sdir.mkdir(parents=True, exist_ok=True)
    for p in sorted(HERE.glob("round9_*.py")):
        shutil.copy2(p, sdir / p.name)
    for p in [ROOT / "spectral_audit" / "spectral_audit.json",
              ROOT / "selection" / "selection.json"]:
        if p.is_file():
            shutil.copy2(p, OUT / "configs" / p.name)
    if (REPO / "runs/round9/selection").exists():
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary-model", type=Path, default=None)
    args = ap.parse_args()
    for sub in ("tables", "figures", "configs", "scripts"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    truth, _, _ = truth_models()
    rows = write_main_metrics(truth)
    write_spectral_audit()
    write_screen_candidates()
    write_jacobian_tables()
    write_curvature()
    write_release_eki()
    write_monitoring()
    write_noise_and_blind()
    write_residual_artifacts()
    write_checks_summary()
    if args.primary_model is None:
        cands = [ROOT / "final_selected_release/final_model.npz",
                 ROOT / "schur_ext_release/final_model.npz",
                 REPO / "runs/round8/rel_raw_d1_2d/final_model.npz"]
        for c in cands:
            if c.is_file():
                args.primary_model = c
                break
    if args.primary_model is not None:
        write_primary_figures(truth, args.primary_model)
        (OUT / "configs" / "primary_model_source.txt").write_text(
            str(args.primary_model) + "\n")
    write_extra_paper_figures(truth)
    copy_scripts_manifest()
    print(f"report aggregator done: {len(rows)} main metric rows")


if __name__ == "__main__":
    main()
