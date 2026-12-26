#!/usr/bin/env python3
"""Round 3 metrics and per-band gradient/bounds diagnostics for Layered PCS runs.

Reads a manifest of runs under runs/round3 and writes compact CSV tables to
results_round3/tables/.  Only small tabular outputs are stored; large
wavefields/checkpoints remain in runs/.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(MON))
sys.path.insert(0, str(HERE))

from case import (PCS_KEYS, DV_KEYS, PCS_LIMITS, PCS_SCALE, layered_models,  # noqa: E402
                  pcs_to_dv)
from invert import Lowpass, data_term, pressure  # noqa: E402
from round3_run import build_wave  # noqa: E402

DISPLAY_KEYS = ("phi", "cc", "sw", "vp", "vs", "rho")
LAYERS = (("top", slice(0, 37)), ("middle", slice(37, 65)), ("deep", slice(65, 100)))
CENTER_COL = 50
DEPTH_STEP_M = 10.0


def rms(a):
    a = np.asarray(a, dtype=np.float64)
    return float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0


def display_model(pcs_model):
    """Return six displayed parameters: fractions and km/s, g/cm^3."""
    dv = pcs_to_dv(pcs_model)
    out = {}
    for key in PCS_KEYS:
        out[key] = np.asarray(pcs_model[key], dtype=np.float64)
    for key in DV_KEYS:
        arr = np.asarray(dv[key], dtype=np.float64)
        out[key] = arr / 1000.0
    return out


def load_npz_dict(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def band_history_rows(run_dir):
    rows = []
    for band_file in sorted((run_dir / "pcs_baseline").glob("band_*.npz")):
        with np.load(band_file) as saved:
            csv_path = band_file.with_suffix(".csv")
            evals = list(csv.DictReader(csv_path.open(encoding="utf-8"))) if csv_path.exists() else []
            grad_values = [float(e["gradient_l2"]) for e in evals if e.get("gradient_l2")]
            objective_values = [float(e["objective"]) for e in evals]
            rows.append({
                "band": len(rows) + 1,
                "cutoff_Hz": float(saved["frequency"]),
                "iterations": int(saved["iterations"]),
                "evaluations": int(saved["evaluations"]),
                "objective_initial": float(saved["objective_initial"]),
                "objective_final_saved": float(saved["objective_final"]),
                "objective_final_csv": objective_values[-1] if objective_values else None,
                "gradient_l2_initial": grad_values[0] if grad_values else None,
                "gradient_l2_final": grad_values[-1] if grad_values else None,
                "update_l2": float(saved["update_l2"]),
                "status": int(saved["status"]),
                "message": str(saved["message"]),
                "seconds": float(evals[-1]["seconds"]) if evals else None,
            })
    return rows


def penalty_and_grad(model, active, tikhonov_x):
    if not tikhonov_x:
        return 0.0, {k: np.zeros_like(np.asarray(model[k], dtype=np.float64)) for k in active}
    values = np.stack([np.asarray(model[k], dtype=np.float64) / PCS_SCALE[PCS_KEYS.index(k)]
                       for k in active], axis=0)[None, ...]
    horizontal = np.diff(values, axis=-1)
    factor = tikhonov_x / horizontal.size
    penalty = 0.5 * factor * float(np.sum(horizontal ** 2))
    grad = np.zeros_like(values)
    grad[..., :-1] -= factor * horizontal
    grad[..., 1:] += factor * horizontal
    return penalty, {k: grad[0, i] for i, k in enumerate(active)}


def gradient_diagnostics(wave, obs, model, active, cutoff, xi, beta, tikhonov_x):
    """Evaluate data loss, penalty and layer gradient diagnostics at model."""
    lowpass = Lowpass(obs.shape[0], cutoff)
    energy = float(np.linalg.norm(lowpass.apply(obs).astype(np.float64)) ** 2)
    weight = 1.0 / energy
    loss, grad_pcs = data_term(wave, model, obs, lowpass, weight)
    penalty, pen_grad = penalty_and_grad(model, active, tikhonov_x)
    weights = {"phi": 1.0, "cc": xi, "sw": beta}
    result = {"data_loss": float(loss), "penalty": float(penalty),
              "objective_total": float(loss + penalty), "grad": {}}
    for key in active:
        coeff = PCS_SCALE[PCS_KEYS.index(key)]
        total_values_grad = grad_pcs[key] * coeff + pen_grad[key]
        physical = total_values_grad / coeff
        y_grad = total_values_grad * np.sqrt(weights[key])
        result["grad"][key] = {"physical": physical, "y": y_grad}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path,
                    default=MON / "results_round3" / "manifest.json")
    ap.add_argument("--out", type=Path,
                    default=MON / "results_round3" / "tables")
    ap.add_argument("--device", default="0:1")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    wave, pcs_truth, elastic, initial_pcs, parameters, sources, receivers, nrs, nrw, source = build_wave(args.device)
    truth_pcs = {k: np.asarray(pcs_truth[0][k], dtype=np.float64) for k in PCS_KEYS}
    truth_disp = display_model(truth_pcs)
    obs = pressure(wave, pcs_to_dv(truth_pcs))

    band_summary_rows = []
    sw_layer_rows = []
    param_metric_rows = []
    profile_rows = []
    grad_rows = []
    final_rows = []
    final_profile_rows = []

    for entry in manifest:
        label = entry["label"]
        section = entry.get("section", "")
        description = entry.get("description", "")
        run_dir = (REPO / entry["run"]).resolve()
        manifest_run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        config = manifest_run["config"]
        active = config.get("active_parameters") or list(PCS_KEYS)
        active = [k for k in PCS_KEYS if k in active]
        fixed = [k for k in PCS_KEYS if k not in active]
        frequencies = [float(x) for x in config["frequencies_Hz"]]
        xi = float(config.get("xi", 0.1))
        beta = float(config.get("beta", 1.0))
        tikhonov_x = float(config.get("tikhonov_x", 0.01))
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8")) if (run_dir / "summary.json").exists() else {}
        histories = band_history_rows(run_dir)
        arrays = load_npz_dict(run_dir / "models.npz")
        initial = {k: np.asarray(arrays[f"initial_pcs_{k}"], dtype=np.float64) for k in PCS_KEYS}
        # For runs with fixed truth parameters, the actual starting model differs.
        start_model = {
            k: (initial[k].copy() if k in active else truth_pcs[k].copy())
            for k in PCS_KEYS
        }
        band_files = sorted((run_dir / "pcs_baseline").glob("band_*.npz"))
        prev_model = {k: v.copy() for k, v in start_model.items()}

        # initial 10 Hz gradient state (band 0 diagnostic)
        if frequencies:
            gd = gradient_diagnostics(wave, obs, start_model, active, frequencies[0],
                                      xi, beta, tikhonov_x)
            for key in active:
                lo, hi = PCS_LIMITS[PCS_KEYS.index(key)]
                arr = start_model[key]
                err = truth_pcs[key] - arr
                for layer_name, sl in LAYERS:
                    g = gd["grad"][key]["physical"][sl]
                    gy = gd["grad"][key]["y"][sl]
                    e = err[sl]
                    gnorm, enorm = float(np.linalg.norm(g)), float(np.linalg.norm(e))
                    dot_descent = float(np.sum((-g) * e))
                    grad_rows.append({
                        "label": label, "section": section, "checkpoint": "start",
                        "band": 0, "cutoff_Hz": frequencies[0], "param": key, "layer": layer_name,
                        "data_loss": gd["data_loss"], "penalty": gd["penalty"],
                        "objective_total": gd["objective_total"],
                        "grad_l2_physical": gnorm, "grad_l2_y": float(np.linalg.norm(gy)),
                        "grad_mean_abs": float(np.mean(np.abs(g))) if g.size else 0.0,
                        "grad_max_abs": float(np.max(np.abs(g))) if g.size else 0.0,
                        "descent_dot_error": dot_descent,
                        "descent_cos_error": dot_descent / (gnorm * enorm) if gnorm * enorm > 0 else None,
                        "update_l2": 0.0, "update_max_abs": 0.0,
                        "param_mean": float(np.mean(arr[sl])), "param_std": float(np.std(arr[sl])),
                        "param_min": float(np.min(arr[sl])), "param_max": float(np.max(arr[sl])),
                        "bound_fraction": float(np.mean((arr[sl] <= lo + 1e-6) | (arr[sl] >= hi - 1e-6))),
                        "near_bound_fraction": float(np.mean((arr[sl] <= lo + 0.01 * (hi - lo)) |
                                                             (arr[sl] >= hi - 0.01 * (hi - lo)))),
                    })

        for idx, band_file in enumerate(band_files, 1):
            saved = load_npz_dict(band_file)
            model = {k: np.asarray(saved[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}
            cutoff = float(saved["frequency"])
            hist = histories[idx - 1] if idx - 1 < len(histories) else {}
            disp = display_model(model)

            # parameter metrics (all six displayed params, all layers)
            for key in DISPLAY_KEYS:
                est = disp[key]
                tru = truth_disp[key]
                ptp = float(np.ptp(tru))
                row = {
                    "label": label, "section": section, "band": idx, "cutoff_Hz": cutoff,
                    "param": key,
                    "truth_mean": float(np.mean(tru)), "truth_std": float(np.std(tru)),
                    "estimate_mean": float(np.mean(est)), "estimate_std": float(np.std(est)),
                    "rmse": rms(est - tru),
                    "nrmse_ptp": rms(est - tru) / ptp if ptp > 0 else None,
                    "center_rmse": rms(est[:, CENTER_COL] - tru[:, CENTER_COL]),
                    "estimate_min": float(np.min(est)), "estimate_max": float(np.max(est)),
                    "truth_min": float(np.min(tru)), "truth_max": float(np.max(tru)),
                }
                for layer_name, sl in LAYERS:
                    row[f"rmse_{layer_name}"] = rms(est[sl] - tru[sl])
                    row[f"mean_{layer_name}"] = float(np.mean(est[sl]))
                param_metric_rows.append(row)

            # Sw layer rows and central profile
            for layer_name, sl in LAYERS:
                est = model["sw"][sl]
                tru = truth_pcs["sw"][sl]
                sw_layer_rows.append({
                    "label": label, "section": section, "band": idx, "cutoff_Hz": cutoff,
                    "layer": layer_name,
                    "truth_mean": float(np.mean(tru)),
                    "initial_mean": float(np.mean(start_model["sw"][sl])),
                    "estimate_mean": float(np.mean(est)),
                    "estimate_std": float(np.std(est)),
                    "rmse": rms(est - tru),
                })
            for r in range(model["sw"].shape[0]):
                profile_rows.append({
                    "label": label, "section": section, "band": idx, "cutoff_Hz": cutoff,
                    "row": r, "depth_m": r * DEPTH_STEP_M,
                    "true_sw": float(truth_pcs["sw"][r, CENTER_COL]),
                    "estimate_sw": float(model["sw"][r, CENTER_COL]),
                })

            # gradient / update / bounds diagnostics
            gd = gradient_diagnostics(wave, obs, model, active, cutoff, xi, beta, tikhonov_x)
            for key in active:
                lo, hi = PCS_LIMITS[PCS_KEYS.index(key)]
                arr = model[key]
                delta = arr - prev_model[key]
                err = truth_pcs[key] - arr
                for layer_name, sl in LAYERS:
                    g = gd["grad"][key]["physical"][sl]
                    gy = gd["grad"][key]["y"][sl]
                    e = err[sl]
                    gnorm, enorm = float(np.linalg.norm(g)), float(np.linalg.norm(e))
                    dot_descent = float(np.sum((-g) * e))
                    grad_rows.append({
                        "label": label, "section": section, "checkpoint": "end",
                        "band": idx, "cutoff_Hz": cutoff, "param": key, "layer": layer_name,
                        "data_loss": gd["data_loss"], "penalty": gd["penalty"],
                        "objective_total": gd["objective_total"],
                        "grad_l2_physical": gnorm, "grad_l2_y": float(np.linalg.norm(gy)),
                        "grad_mean_abs": float(np.mean(np.abs(g))) if g.size else 0.0,
                        "grad_max_abs": float(np.max(np.abs(g))) if g.size else 0.0,
                        "descent_dot_error": dot_descent,
                        "descent_cos_error": dot_descent / (gnorm * enorm) if gnorm * enorm > 0 else None,
                        "update_l2": float(np.linalg.norm(delta[sl])),
                        "update_max_abs": float(np.max(np.abs(delta[sl]))) if delta[sl].size else 0.0,
                        "param_mean": float(np.mean(arr[sl])), "param_std": float(np.std(arr[sl])),
                        "param_min": float(np.min(arr[sl])), "param_max": float(np.max(arr[sl])),
                        "bound_fraction": float(np.mean((arr[sl] <= lo + 1e-6) | (arr[sl] >= hi - 1e-6))),
                        "near_bound_fraction": float(np.mean((arr[sl] <= lo + 0.01 * (hi - lo)) |
                                                             (arr[sl] >= hi - 0.01 * (hi - lo)))),
                    })

            band_summary_rows.append({
                "label": label, "section": section, "band": idx, "cutoff_Hz": cutoff,
                "active": ",".join(active), "fixed": ",".join(fixed),
                "iterations": hist.get("iterations"),
                "evaluations": hist.get("evaluations"),
                "status": hist.get("status"),
                "message": hist.get("message"),
                "seconds": hist.get("seconds"),
                "objective_initial": hist.get("objective_initial"),
                "objective_final_saved": hist.get("objective_final_saved"),
                "objective_final_csv": hist.get("objective_final_csv"),
                "checkpoint_objective_total": gd["objective_total"],
                "checkpoint_data_loss": gd["data_loss"],
                "checkpoint_penalty": gd["penalty"],
                "checkpoint_minus_saved": (gd["objective_total"] - hist.get("objective_final_saved", np.nan)),
                "gradient_l2_initial": hist.get("gradient_l2_initial"),
                "gradient_l2_final": hist.get("gradient_l2_final"),
                "update_l2": hist.get("update_l2"),
                "objective_ratio": hist.get("objective_final_saved") / hist.get("objective_initial")
                if hist.get("objective_initial") else None,
            })
            prev_model = {k: v.copy() for k, v in model.items()}

        # final overall metrics
        final_band = band_files[-1] if band_files else None
        if final_band is not None:
            saved = load_npz_dict(final_band)
            final_model = {k: np.asarray(saved[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}
            disp = display_model(final_model)
            row = {"label": label, "section": section, "description": description,
                   "active": ",".join(active), "fixed": ",".join(fixed),
                   "frequencies_Hz": ",".join(str(x) for x in frequencies),
                   "iterations_per_band": config["iterations_per_band"],
                   "elapsed_s": summary.get("elapsed_s")}
            for layer_name, sl in LAYERS:
                est = final_model["sw"][sl]
                tru = truth_pcs["sw"][sl]
                row[f"sw_{layer_name}_mean"] = float(np.mean(est))
                row[f"sw_{layer_name}_std"] = float(np.std(est))
                row[f"sw_{layer_name}_rmse"] = rms(est - tru)
            row["sw_whole_rmse"] = rms(final_model["sw"] - truth_pcs["sw"])
            row["sw_center_rmse"] = rms(final_model["sw"][:, CENTER_COL] - truth_pcs["sw"][:, CENTER_COL])
            for key in DISPLAY_KEYS:
                est, tru = disp[key], truth_disp[key]
                ptp = float(np.ptp(tru))
                row[f"rmse_{key}"] = rms(est - tru)
                row[f"nrmse_{key}"] = rms(est - tru) / ptp if ptp > 0 else None
                row[f"center_rmse_{key}"] = rms(est[:, CENTER_COL] - tru[:, CENTER_COL])
                row[f"deep_rmse_{key}"] = rms(est[65:] - tru[65:])
            # bound fractions across active params (whole grid)
            bf = {}
            for key in active:
                lo, hi = PCS_LIMITS[PCS_KEYS.index(key)]
                arr = final_model[key]
                bf[key] = float(np.mean((arr <= lo + 1e-6) | (arr >= hi - 1e-6)))
            row["bound_fractions"] = json.dumps(bf, ensure_ascii=False)
            statuses = [h["status"] for h in histories]
            row["n_bands"] = len(histories)
            row["n_bands_maxiter"] = sum(1 for s in statuses if s == 1)
            row["n_bands_converged"] = sum(1 for s in statuses if s == 0)
            row["total_iterations"] = sum(h["iterations"] for h in histories)
            row["total_evaluations"] = sum(h["evaluations"] for h in histories)
            row["total_seconds_stage"] = sum(h["seconds"] for h in histories if h["seconds"] is not None)
            final_rows.append(row)
            for key in DISPLAY_KEYS:
                for r in range(disp[key].shape[0]):
                    final_profile_rows.append({
                        "label": label, "section": section, "param": key,
                        "row": r, "depth_m": r * DEPTH_STEP_M,
                        "truth": float(truth_disp[key][r, CENTER_COL]),
                        "estimate": float(disp[key][r, CENTER_COL]),
                    })
        print(f"processed {label}", flush=True)

    def write_csv(name, rows, field_order=None):
        if not rows:
            return
        fields = list(field_order) if field_order else list(rows[0].keys())
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            for row in rows:
                w.writerow({k: row.get(k) for k in fields})

    write_csv("band_summary.csv", band_summary_rows)
    write_csv("sw_layers_by_band.csv", sw_layer_rows)
    write_csv("parameter_metrics_by_band.csv", param_metric_rows)
    write_csv("profiles_sw_by_band.csv", profile_rows)
    write_csv("gradient_layers_by_band.csv", grad_rows)
    write_csv("final_overall.csv", final_rows)
    write_csv("final_profiles.csv", final_profile_rows)
    meta = {
        "manifest": str(args.manifest),
        "device": args.device,
        "n_runs": len(manifest),
        "n_bands": len(band_summary_rows),
        "layer_ranges": {name: [sl.start, sl.stop] for name, sl in LAYERS},
        "center_column": CENTER_COL,
        "nrmse_definition": "RMS(estimate - truth) / ptp(truth), displayed units (fraction, km/s, g/cm^3)",
        "gradient_definition": "physical gradient of total objective w.r.t. PCS parameter; y gradient is diagonally preconditioned by sqrt(weight); descent_cos_error compares -grad with truth-estimate",
    }
    (out / "metrics_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote", out, flush=True)


if __name__ == "__main__":
    main()
