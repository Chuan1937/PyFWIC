#!/usr/bin/env python3
"""Round 9 layer-resolution, contrast, interface and six-parameter metrics.

All truth-dependent quantities are POST-HOC metrics.  Truth layer values,
boundaries and masks are never used by optimizers, weights, windows, early
stopping or model selection.

Definitions
-----------
* signed inter-layer contrast recovery (Sw): (mean_deep - mean_mid) / 0.30,
  where 0.30 is the synthetic true deep-middle Sw contrast.
* layer bias = mean(estimate) - mean(truth); layer bias std is the standard
  deviation of (estimate - truth) in the layer (error std).
* interface rows: automatic peaks of |d(profile)/dz| on the full horizontal
  mean profile, no truth location used to pick peaks; peaks are matched
  post-hoc to the two synthetic interfaces in depth order.  Missing peaks are
  reported explicitly as missed.
* transition thickness: 10%-90% thickness of the profile across each true
  synthetic interface (post-hoc scoring only).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import DH, DV_KEYS, PCS_KEYS  # noqa: E402
from round7_common import C_MAIN, model_metrics, pcs_to_dv_coeff, truth_models  # noqa: E402

LAYERS = (("top", slice(0, 37)), ("middle", slice(37, 65)), ("deep", slice(65, 100)))
TRUTH_INTERFACES = (37, 65)


def _rms(a):
    a = np.asarray(a, dtype=np.float64)
    return float(np.sqrt(np.mean(a * a))) if a.size else 0.0


def detect_interfaces(profile, n=2, min_distance=8, smooth_sigma=1.0, edge=4,
                      min_peak_gradient=0.0):
    """Automatic interface rows from peaks of |d profile/dz|. No truth used."""
    p = gaussian_filter1d(np.asarray(profile, dtype=np.float64), smooth_sigma)
    grad = np.abs(np.gradient(p))
    if edge:
        grad = grad.copy()
        grad[:edge] = 0.0
        grad[-edge:] = 0.0
    pk, props = find_peaks(grad, distance=int(min_distance))
    if min_peak_gradient > 0 and pk.size:
        pk = pk[grad[pk] >= float(min_peak_gradient)]
    # rank by derivative peak height (no truth location used)
    order = np.argsort(grad[pk])[::-1] if pk.size else np.array([], dtype=int)
    chosen = sorted(int(pk[i]) for i in order[:int(n)] if grad[pk[i]] > 0)
    amp = [float(grad[i]) for i in chosen]
    return {"detected_rows": chosen, "peak_gradient": amp,
            "n_detected": len(chosen),
            "missed": bool(len(chosen) < int(n)),
            "n_peaks_candidates": int(pk.size),
            "min_peak_gradient": float(min_peak_gradient),
            "method": "top peaks of |d(gaussian1d(mean_x(profile),sigma=1))/dz|, "
                      "distance>=8, boundary 4 rows excluded, PCS gradient >=0.005, "
                      "sorted by derivative height, no truth locations"}


def transition_thickness(profile, iface, upper_rows, lower_rows):
    """10%-90% crossing thickness around an interface (post-hoc metric)."""
    p = gaussian_filter1d(np.asarray(profile, dtype=np.float64), 1.0)
    up = float(np.mean(p[upper_rows]))
    lo = float(np.mean(p[lower_rows]))
    diff = lo - up
    if abs(diff) < 1e-12:
        return {"thickness_rows": None, "thickness_m": None,
                "reason": "zero layer contrast"}
    # target 10%/90% levels from the upper side toward lower side
    t10, t90 = up + 0.1 * diff, up + 0.9 * diff
    # walk away from interface in both directions to find crossing levels
    n = p.size
    i = int(iface)

    def crossing(level, ascending):
        if ascending:
            for k in range(max(0, i), n - 1):
                a, b = p[k], p[k + 1]
                if (a - level) * (b - level) <= 0 and a != b:
                    t = (level - a) / (b - a)
                    return float(k + t)
        else:
            for k in range(min(n - 1, i), 0, -1):
                a, b = p[k], p[k - 1]
                if (a - level) * (b - level) <= 0 and a != b:
                    t = (level - a) / (b - a)
                    return float(k - t)
        return None

    c10 = crossing(t10, True)
    c90 = crossing(t90, True)
    if c10 is None or c90 is None or c90 < c10 - 1e-9:
        # try descending side if monotonic direction is reversed
        c10b = crossing(t10, False)
        c90b = crossing(t90, False)
        if c10b is not None and c90b is not None and c90b <= c10b + 1e-9:
            c10, c90 = c90b, c10b
        else:
            return {"thickness_rows": None, "thickness_m": None,
                    "reason": "10/90% crossings not monotone near interface"}
    th = float(abs(c90 - c10))
    return {"thickness_rows": th, "thickness_m": float(th * DH),
            "crossing_rows_10_90": [float(c10), float(c90)]}


def layer_metrics(model, truth):
    out = {}
    for k in PCS_KEYS:
        a = np.asarray(model[k], dtype=np.float64)
        t = np.asarray(truth[k], dtype=np.float64)
        err = a - t
        entry = {
            "rmse_global": _rms(err),
            "nrmse_global": _rms(err) / max(float(np.ptp(t)), 1e-30),
            "rmse_centerline": _rms(err[:, 50]),
            "nrmse_centerline": _rms(err[:, 50]) / max(float(np.ptp(t)), 1e-30),
            "layers": {},
        }
        for ln, sl in LAYERS:
            e = err[sl]
            entry["layers"][ln] = {
                "est_mean": float(np.mean(a[sl])),
                "truth_mean": float(np.mean(t[sl])),
                "bias": float(np.mean(a[sl]) - np.mean(t[sl])),
                "est_std": float(np.std(a[sl])),
                "error_std": float(np.std(e)),
                "error_rmse": _rms(e),
            }
        # generic signed deep-middle contrast recovery
        mid_true = float(np.mean(t[LAYERS[1][1]]))
        deep_true = float(np.mean(t[LAYERS[2][1]]))
        mid_est = float(np.mean(a[LAYERS[1][1]]))
        deep_est = float(np.mean(a[LAYERS[2][1]]))
        dtrue = deep_true - mid_true
        dest = deep_est - mid_est
        entry["deep_minus_mid"] = {
            "truth": dtrue, "estimate": dest, "signed_bias": dest - dtrue,
            "recovery_fraction": (dest / dtrue) if abs(dtrue) > 1e-12 else None,
        }
        if k == "sw":
            entry["signed_contrast_recovery_sw"] = (dest / 0.30)
        prof = a.mean(axis=1)
        det = detect_interfaces(prof, min_peak_gradient=0.005)
        entry["interfaces"] = det
        # post hoc matching in depth order and error
        errs = []
        for j, trow in enumerate(TRUTH_INTERFACES):
            if j < len(det["detected_rows"]):
                prow = det["detected_rows"][j]
                errs.append({"truth_row": int(trow), "detected_row": int(prow),
                             "error_rows": int(prow - trow),
                             "error_m": float((prow - trow) * DH)})
            else:
                errs.append({"truth_row": int(trow), "detected_row": None,
                             "error_rows": None, "error_m": None})
        entry["interface_errors"] = errs
        entry["interface_missed"] = bool(det["missed"])
        entry["transition_thickness"] = [
            {"interface_truth_row": int(TRUTH_INTERFACES[0]),
             **transition_thickness(prof, TRUTH_INTERFACES[0], slice(5, 30), slice(42, 60))},
            {"interface_truth_row": int(TRUTH_INTERFACES[1]),
             **transition_thickness(prof, TRUTH_INTERFACES[1], slice(42, 60), slice(70, 94))},
        ]
        out[k] = entry
    # DV global and centerline RMSE
    dv_m = pcs_to_dv_coeff(model, C_MAIN)
    dv_t = pcs_to_dv_coeff(truth, C_MAIN)
    for k in DV_KEYS:
        a = np.asarray(dv_m[k], dtype=np.float64)
        t = np.asarray(dv_t[k], dtype=np.float64)
        err = a - t
        out[k] = {
            "rmse_global": _rms(err),
            "nrmse_global": _rms(err) / max(float(np.ptp(t)), 1e-30),
            "rmse_centerline": _rms(err[:, 50]),
            "nrmse_centerline": _rms(err[:, 50]) / max(float(np.ptp(t)), 1e-30),
        }
    return out


def full_metrics(model, truth):
    """Round-9 extended metrics + legacy summary."""
    lm = layer_metrics(model, truth)
    base = model_metrics(model, truth, C_MAIN)
    six_rmse_global = {k: lm[k]["rmse_global"] for k in PCS_KEYS + DV_KEYS}
    six_rmse_center = {k: lm[k]["rmse_centerline"] for k in PCS_KEYS + DV_KEYS}
    six_nrmse_global = {k: lm[k]["nrmse_global"] for k in PCS_KEYS + DV_KEYS}
    six_nrmse_center = {k: lm[k]["nrmse_centerline"] for k in PCS_KEYS + DV_KEYS}
    # unweighted mean six-parameter RMSE in native units and normalized mean
    summary = {
        "sw_middle_mean": lm["sw"]["layers"]["middle"]["est_mean"],
        "sw_deep_mean": lm["sw"]["layers"]["deep"]["est_mean"],
        "sw_middle_bias": lm["sw"]["layers"]["middle"]["bias"],
        "sw_deep_bias": lm["sw"]["layers"]["deep"]["bias"],
        "sw_middle_error_std": lm["sw"]["layers"]["middle"]["error_std"],
        "sw_deep_error_std": lm["sw"]["layers"]["deep"]["error_std"],
        "sw_signed_contrast_recovery": lm["sw"]["signed_contrast_recovery_sw"],
        "sw_rmse_global": lm["sw"]["rmse_global"],
        "sw_rmse_centerline": lm["sw"]["rmse_centerline"],
        "sw_nrmse_global": lm["sw"]["nrmse_global"],
        "mean_six_rmse_global_native": float(np.mean(list(six_rmse_global.values()))),
        "mean_six_rmse_centerline_native": float(np.mean(list(six_rmse_center.values()))),
        "mean_six_nrmse_global": float(np.mean(list(six_nrmse_global.values()))),
        "mean_six_nrmse_centerline": float(np.mean(list(six_nrmse_center.values()))),
        "mean_six_nrmse_legacy": base["summary"]["mean_six_nrmse"],
        "phi_bias_mid": lm["phi"]["layers"]["middle"]["bias"],
        "phi_bias_deep": lm["phi"]["layers"]["deep"]["bias"],
        "cc_bias_mid": lm["cc"]["layers"]["middle"]["bias"],
        "cc_bias_deep": lm["cc"]["layers"]["deep"]["bias"],
        "cc_rmse_global": lm["cc"]["rmse_global"],
        "cc_nrmse_global": lm["cc"]["nrmse_global"],
        "phi_nrmse_global": lm["phi"]["nrmse_global"],
        "vp_nrmse_global": lm["vp"]["nrmse_global"],
        "vs_nrmse_global": lm["vs"]["nrmse_global"],
        "rho_nrmse_global": lm["rho"]["nrmse_global"],
        "interface_missed_any": bool(any(lm[k]["interface_missed"] for k in PCS_KEYS)),
        "sw_interface_missed": bool(lm["sw"]["interface_missed"]),
        "legacy_summary": base["summary"],
    }
    for k in PCS_KEYS + DV_KEYS:
        summary[f"rmse_global_{k}"] = six_rmse_global[k]
        summary[f"rmse_center_{k}"] = six_rmse_center[k]
        summary[f"nrmse_global_{k}"] = six_nrmse_global[k]
        summary[f"nrmse_center_{k}"] = six_nrmse_center[k]
    for k in PCS_KEYS:
        for ln, _ in LAYERS:
            for fld in ("bias", "est_std", "error_std", "error_rmse"):
                summary[f"{k}_{ln}_{fld}"] = lm[k]["layers"][ln][fld]
        summary[f"{k}_signed_contrast_recovery"] = (
            lm[k]["deep_minus_mid"]["recovery_fraction"])
        ie = lm[k]["interface_errors"]
        for j, e in enumerate(ie):
            summary[f"{k}_interface{j+1}_detected_row"] = e["detected_row"]
            summary[f"{k}_interface{j+1}_error_rows"] = e["error_rows"]
            summary[f"{k}_interface{j+1}_error_m"] = e["error_m"]
        tt = lm[k]["transition_thickness"]
        for j, t in enumerate(tt):
            summary[f"{k}_interface{j+1}_thickness_m"] = t["thickness_m"]
        summary[f"{k}_interface_missed"] = lm[k]["interface_missed"]
        # centre-line layer means
    for k in PCS_KEYS:
        for ln, sl in LAYERS:
            summary[f"{k}_{ln}_center_mean"] = float(
                np.mean(np.asarray(model[k], dtype=np.float64)[sl, 50]))
    return {"layers": lm, "summary": summary, "legacy": base}


def load_model_npz(path):
    with np.load(path) as z:
        names = set(z.files)
        out = {}
        for k in PCS_KEYS:
            for cand in (f"bl_{k}", f"pcs_bl_{k}", k):
                if cand in names:
                    out[k] = np.asarray(z[cand], dtype=np.float64)
                    break
            else:
                raise KeyError(f"{path} lacks {k}")
    return out


def csv_row(label, path, kind, metrics):
    s = metrics["summary"]
    row = {"label": label, "kind": kind, "model_path": str(path)}
    for k in ("sw_signed_contrast_recovery", "sw_middle_mean", "sw_deep_mean",
              "sw_middle_bias", "sw_deep_bias", "sw_middle_error_std",
              "sw_deep_error_std", "sw_rmse_global", "sw_rmse_centerline",
              "sw_nrmse_global", "mean_six_rmse_global_native",
              "mean_six_rmse_centerline_native", "mean_six_nrmse_global",
              "mean_six_nrmse_centerline", "mean_six_nrmse_legacy",
              "phi_nrmse_global", "cc_nrmse_global", "cc_rmse_global",
              "vp_nrmse_global", "vs_nrmse_global", "rho_nrmse_global",
              "sw_interface_missed"):
        row[k] = s.get(k)
    for k in PCS_KEYS:
        for j in (1, 2):
            row[f"{k}_if{j}_err_rows"] = s.get(f"{k}_interface{j}_error_rows")
            row[f"{k}_if{j}_thickness_m"] = s.get(f"{k}_interface{j}_thickness_m")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=MON / "results_round9" / "tables")
    ap.add_argument("--models", nargs="*", default=None,
                    help="label=path pairs; default compares R0-R3 and round8")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    truth, _, _ = truth_models()
    if args.models:
        entries = []
        for tok in args.models:
            lab, p = tok.split("=", 1)
            entries.append((lab, Path(p)))
    else:
        entries = [
            ("R0_A_M0_c43", REPO / "runs/round7/matrix/A_M0_c43/pcs_baseline/final.npz"),
            ("R1_M_lowdim_release", REPO / "runs/round7/migrations/M_lowdim_release/pcs_baseline/final.npz"),
            ("R2_rel_raw_d1_2d", REPO / "runs/round8/rel_raw_d1_2d/final_model.npz"),
            ("R3_C_s8_c43_truth_assisted", REPO / "runs/round7/matrix/C_s8_c43/pcs_baseline/final.npz"),
            ("round8_d1_deconv_1x10", REPO / "runs/round8/d1_deconv_1x10_c10/final_model.npz"),
        ]
    rows, allm = [], {}
    for label, p in entries:
        if not p.is_file():
            continue
        m = load_model_npz(p)
        fm = full_metrics(m, truth)
        allm[label] = fm
        rows.append(csv_row(label, p, "preexisting", fm))
    with (args.out / "baseline_round9_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        fields = list(rows[0].keys()) if rows else ["label"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (args.out / "baseline_round9_metrics.json").write_text(
        json.dumps(allm, indent=2), encoding="utf-8")
    for r in rows:
        print(f"{r['label']:28s} sw_mid={r['sw_middle_mean']:.4f} "
              f"sw_deep={r['sw_deep_mean']:.4f} contrast_rec={r['sw_signed_contrast_recovery']:.4f} "
              f"sw_rmse_g={r['sw_rmse_global']:.4f} sw_rmse_c={r['sw_rmse_centerline']:.4f} "
              f"sixNRMSE_g={r['mean_six_nrmse_global']:.4f} "
              f"iferr_sw={r['sw_if1_err_rows']},{r['sw_if2_err_rows']} "
              f"miss={r['sw_interface_missed']}")


if __name__ == "__main__":
    main()
