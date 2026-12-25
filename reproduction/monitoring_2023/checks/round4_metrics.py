#!/usr/bin/env python3
"""Round 4 metrics for staged/alpha/preconditioner Layered PCS runs."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(MON))
sys.path.insert(0, str(HERE))

from case import PCS_KEYS, DV_KEYS, PCS_LIMITS, PCS_SCALE, pcs_to_dv  # noqa: E402
from invert import pressure  # noqa: E402
from round4_common import (BASE_WEIGHTS, BandObjective, build_wave,  # noqa: E402
                           unified_objective_value)

DISPLAY_KEYS = ("phi", "cc", "sw", "vp", "vs", "rho")
LAYERS = (("top", slice(0, 37)), ("middle", slice(37, 65)), ("deep", slice(65, 100)))
CENTER_COL = 50
DEPTH_STEP_M = 10.0
BAND_FILE_RE = re.compile(r"band_(\d+)_stage_(\d+)\.npz$")


def rms(a):
    a = np.asarray(a, dtype=np.float64)
    return float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0


def display_model(pcs_model):
    dv = pcs_to_dv(pcs_model)
    out = {k: np.asarray(pcs_model[k], dtype=np.float64) for k in PCS_KEYS}
    for key in DV_KEYS:
        out[key] = np.asarray(dv[key], dtype=np.float64) / 1000.0
    return out


def load_npz(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path,
                    default=MON / "results_round4" / "manifest.json")
    ap.add_argument("--out", type=Path,
                    default=MON / "results_round4" / "tables")
    ap.add_argument("--device", default="0:1")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    wave, pcs, elastic, uniform_init, params, sources, receivers, nrs, nrw, source = build_wave(
        args.device, energy_balancing_kernel=False)
    truth_pcs = {k: np.asarray(pcs[0][k], dtype=np.float64) for k in PCS_KEYS}
    truth_disp = display_model(truth_pcs)
    obs = pressure(wave, pcs_to_dv(truth_pcs))

    stage_summary_rows = []
    sw_layer_rows = []
    param_metric_rows = []
    profile_rows = []
    grad_rows = []
    final_rows = []
    layer_change_rows = []
    final_profile_rows = []
    precond_rows = []

    for entry in manifest:
        label = entry["label"]
        section = entry.get("section", "")
        description = entry.get("description", "")
        run_dir = (REPO / entry["run"]).resolve()
        run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        config = run_meta["config"]
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8")) \
            if (run_dir / "summary.json").exists() else {}
        arrays = load_npz(run_dir / "models.npz")
        start_model = {k: np.asarray(arrays[f"start_pcs_{k}"], dtype=np.float64) for k in PCS_KEYS}
        start_disp = display_model(start_model)
        active_all = list(PCS_KEYS)
        stage_dir = run_dir / "pcs_staged"
        stage_files = sorted(stage_dir.glob("band_*_stage_*.npz"),
                             key=lambda p: tuple(map(int, BAND_FILE_RE.search(p.name).groups())))
        if not stage_files:
            print("skip (no stage checkpoints):", label)
            continue
        # map (band, stage) -> summary entry
        summary_map = {}
        for band in summary.get("bands", []):
            for st in band.get("stages", []):
                summary_map[(int(st["band"]), int(st["stage"]))] = st
        prev_model = {k: v.copy() for k, v in start_model.items()}
        # Load per-band fixed diagonal maps if saved (or reconstruct original).
        shape = start_model["phi"].shape
        precond_maps = {}
        for bi in range(1, len(config["frequencies_Hz"]) + 1):
            pfile = stage_dir / f"precond_band_{bi:02d}.npz"
            if pfile.exists():
                pz = load_npz(pfile)
                precond_maps[bi] = {k: np.asarray(pz[f"D_{k}"], dtype=np.float64)
                                    for k in PCS_KEYS}
            elif str(config.get("preconditioner", "")).lower() == "original":
                precond_maps[bi] = {
                    k: np.full(shape, np.sqrt(BASE_WEIGHTS[k]), dtype=np.float64)
                    for k in PCS_KEYS}
            else:
                precond_maps[bi] = None
        checkpoint_records = [("start", 0, 0, float(config["frequencies_Hz"][0]),
                               start_model, None)]
        for path in stage_files:
            m = BAND_FILE_RE.search(path.name)
            bi, si = int(m.group(1)), int(m.group(2))
            saved = load_npz(path)
            model = {k: np.asarray(saved[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}
            cutoff = float(saved["cutoff"])
            stage_meta = summary_map.get((bi, si), {})
            checkpoint_records.append(("stage", bi, si, cutoff, model, stage_meta))

        for kind, bi, si, cutoff, model, stage_meta in checkpoint_records:
            active_str = stage_meta.get("active", "") if stage_meta else ""
            active_set = set(active_str.split(",")) if active_str else set()
            disp = display_model(model)
            objective_check_band = BandObjective(
                wave, obs, model, active_all,
                {k: np.ones(model[k].shape, dtype=np.float64) for k in PCS_KEYS},
                cutoff, tikhonov_x=float(config.get("tikhonov_x", 0.01)),
                reg_scope="unified")
            y = objective_check_band.pack(model)
            obj_check, grad_all, det_check = objective_check_band.evaluate(y)
            blocks = grad_all.reshape(len(PCS_KEYS), *model["phi"].shape)
            size = int(np.prod(model["phi"].shape))
            grad_phys = {k: blocks[i] for i, k in enumerate(PCS_KEYS)}

            # stage-level model/parameter metrics
            for key in DISPLAY_KEYS:
                est, tru = disp[key], truth_disp[key]
                ptp = float(np.ptp(tru))
                row = {
                    "label": label, "section": section, "band": bi, "stage": si,
                    "cutoff_Hz": cutoff, "active": active_str, "param": key,
                    "truth_mean": float(np.mean(tru)), "truth_std": float(np.std(tru)),
                    "estimate_mean": float(np.mean(est)), "estimate_std": float(np.std(est)),
                    "rmse": rms(est - tru),
                    "nrmse_ptp": rms(est - tru) / ptp if ptp > 0 else None,
                    "center_rmse": rms(est[:, CENTER_COL] - tru[:, CENTER_COL]),
                    "estimate_min": float(np.min(est)), "estimate_max": float(np.max(est)),
                }
                for layer_name, sl in LAYERS:
                    row[f"rmse_{layer_name}"] = rms(est[sl] - tru[sl])
                    row[f"mean_{layer_name}"] = float(np.mean(est[sl]))
                param_metric_rows.append(row)

            for layer_name, sl in LAYERS:
                est = model["sw"][sl]
                tru = truth_pcs["sw"][sl]
                sw_layer_rows.append({
                    "label": label, "section": section, "band": bi, "stage": si,
                    "cutoff_Hz": cutoff, "active": active_str, "layer": layer_name,
                    "truth_mean": float(np.mean(tru)),
                    "initial_mean": float(np.mean(start_model["sw"][sl])),
                    "estimate_mean": float(np.mean(est)),
                    "estimate_std": float(np.std(est)),
                    "rmse": rms(est - tru),
                })

            for r in range(model["sw"].shape[0]):
                profile_rows.append({
                    "label": label, "section": section, "band": bi, "stage": si,
                    "cutoff_Hz": cutoff, "row": r, "depth_m": r * DEPTH_STEP_M,
                    "true_sw": float(truth_pcs["sw"][r, CENTER_COL]),
                    "initial_sw": float(start_model["sw"][r, CENTER_COL]),
                    "estimate_sw": float(model["sw"][r, CENTER_COL]),
                })

            # unified gradient / update / bounds diagnostics for all PCS params
            for key in PCS_KEYS:
                lo, hi = PCS_LIMITS[PCS_KEYS.index(key)]
                arr = model[key]
                delta = arr - prev_model[key]
                g = grad_phys[key]
                gbase = g * np.sqrt(BASE_WEIGHTS[key])
                err = truth_pcs[key] - arr
                Dmap = precond_maps.get(max(bi, 1))
                for layer_name, sl in LAYERS:
                    gl = g[sl]
                    gbl = gbase[sl]
                    el = err[sl]
                    gnorm, enorm = float(np.linalg.norm(gl)), float(np.linalg.norm(el))
                    dot_descent = float(np.sum((-gl) * el))
                    gopt = float(np.linalg.norm(Dmap[key][sl] * gl)) if Dmap is not None else None
                    grad_rows.append({
                        "label": label, "section": section, "checkpoint": kind,
                        "band": bi, "stage": si, "cutoff_Hz": cutoff, "active": active_str,
                        "param": key, "layer": layer_name, "is_active": key in active_set,
                        "data_loss": det_check["data"], "penalty": det_check["penalty"],
                        "objective_total": obj_check,
                        "grad_l2_physical": gnorm,
                        "grad_l2_base_weighted": float(np.linalg.norm(gbl)),
                        "grad_l2_optimizer": gopt,
                        "grad_mean_abs": float(np.mean(np.abs(gl))) if gl.size else 0.0,
                        "grad_max_abs": float(np.max(np.abs(gl))) if gl.size else 0.0,
                        "descent_dot_error": dot_descent,
                        "descent_cos_error": dot_descent / (gnorm * enorm) if gnorm * enorm > 0 else None,
                        "update_l2": float(np.linalg.norm(delta[sl])),
                        "update_max_abs": float(np.max(np.abs(delta[sl]))) if delta[sl].size else 0.0,
                        "param_mean": float(np.mean(arr[sl])), "param_std": float(np.std(arr[sl])),
                        "param_min": float(np.min(arr[sl])), "param_max": float(np.max(arr[sl])),
                        "bound_fraction": float(np.mean((arr[sl] <= lo + 1e-6) |
                                                        (arr[sl] >= hi - 1e-6))),
                        "near_bound_fraction": float(np.mean((arr[sl] <= lo + 0.01 * (hi - lo)) |
                                                             (arr[sl] >= hi - 0.01 * (hi - lo)))),
                    })

            if kind == "stage":
                unified_saved = stage_meta.get("unified_objective_end")
                completed = stage_meta.get("status") == 1 or stage_meta.get("status") == 0
                stage_summary_rows.append({
                    "label": label, "section": section, "band": bi, "cutoff_Hz": cutoff,
                    "stage": si, "active": active_str,
                    "maxiter": stage_meta.get("maxiter"),
                    "iterations_nit": stage_meta.get("iterations_nit"),
                    "evaluations_nfev": stage_meta.get("evaluations_nfev"),
                    "evaluations_logged": stage_meta.get("evaluations_logged"),
                    "status": stage_meta.get("status"),
                    "stop_reason": stage_meta.get("stop_reason"),
                    "message": stage_meta.get("message"),
                    "seconds": stage_meta.get("seconds"),
                    "objective_initial": stage_meta.get("objective_initial"),
                    "objective_final": stage_meta.get("objective_final"),
                    "data_final": stage_meta.get("data_final"),
                    "penalty_final": stage_meta.get("penalty_final"),
                    "unified_objective_saved": unified_saved,
                    "unified_objective_check": obj_check,
                    "data_check": det_check["data"],
                    "penalty_check": det_check["penalty"],
                    "check_minus_saved": (obj_check - unified_saved) if unified_saved is not None else None,
                    "gradient_l2_u_initial": stage_meta.get("gradient_l2_u_initial"),
                    "gradient_l2_u_final": stage_meta.get("gradient_l2_u_final"),
                    "gradient_l2_y_initial": stage_meta.get("gradient_l2_y_initial"),
                    "gradient_l2_y_final": stage_meta.get("gradient_l2_y_final"),
                    "update_l2": stage_meta.get("update_l2"),
                })
            prev_model = {k: v.copy() for k, v in model.items()}

        # final overall metrics
        final_model = {k: v.copy() for k, v in checkpoint_records[-1][4].items()}
        disp = display_model(final_model)
        row = {
            "label": label, "section": section, "display_name": entry.get("display_name", label),
            "description": description, "diagnostic": entry.get("diagnostic", False),
            "initial": config.get("start_initial"),
            "preconditioner": config.get("preconditioner"),
            "stages_spec": json.dumps(config.get("stages")),
            "frequencies_Hz": ",".join(str(x) for x in config.get("frequencies_Hz", [])),
            "elapsed_s": summary.get("elapsed_s"),
        }
        for layer_name, sl in LAYERS:
            est = final_model["sw"][sl]
            tru = truth_pcs["sw"][sl]
            row[f"sw_{layer_name}_mean"] = float(np.mean(est))
            row[f"sw_{layer_name}_std"] = float(np.std(est))
            row[f"sw_{layer_name}_rmse"] = rms(est - tru)
            row[f"initial_sw_{layer_name}_rmse"] = rms(start_model["sw"][sl] - tru)
            init_r = row[f"initial_sw_{layer_name}_rmse"]
            row[f"relative_reduction_sw_{layer_name}"] = (
                (init_r - row[f"sw_{layer_name}_rmse"]) / init_r if init_r > 1e-12 else None)
        row["sw_whole_rmse"] = rms(final_model["sw"] - truth_pcs["sw"])
        row["sw_center_rmse"] = rms(final_model["sw"][:, CENTER_COL] - truth_pcs["sw"][:, CENTER_COL])
        for key in DISPLAY_KEYS:
            est, tru = disp[key], truth_disp[key]
            ptp = float(np.ptp(tru))
            row[f"rmse_{key}"] = rms(est - tru)
            row[f"nrmse_{key}"] = rms(est - tru) / ptp if ptp > 0 else None
            row[f"center_rmse_{key}"] = rms(est[:, CENTER_COL] - tru[:, CENTER_COL])
            row[f"deep_rmse_{key}"] = rms(est[65:] - tru[65:])
        # stage counts / total work
        my_stage_rows = [r for r in stage_summary_rows if r["label"] == label]
        row["n_stages"] = len(my_stage_rows)
        row["n_stage_records"] = len(my_stage_rows)
        row["n_stages_maxiter"] = sum(1 for r in my_stage_rows if r["status"] == 1)
        row["n_stages_converged"] = sum(1 for r in my_stage_rows if r["status"] == 0)
        row["n_stages_abnormal"] = sum(1 for r in my_stage_rows if r["status"] == 2)
        row["total_iterations"] = sum(int(r["iterations_nit"] or 0) for r in my_stage_rows)
        row["total_evaluations_nfev"] = sum(int(r["evaluations_nfev"] or 0) for r in my_stage_rows)
        row["total_evaluations_logged"] = sum(int(r["evaluations_logged"] or 0) for r in my_stage_rows)
        row["total_stage_seconds"] = sum(float(r["seconds"] or 0) for r in my_stage_rows)
        # final unified objective at last cutoff
        last_cutoff = float(config["frequencies_Hz"][-1])
        u0, d0, p0 = unified_objective_value(wave, obs, start_model, last_cutoff,
                                             float(config.get("tikhonov_x", 0.01)))
        uf, df, pf = unified_objective_value(wave, obs, final_model, last_cutoff,
                                             float(config.get("tikhonov_x", 0.01)))
        row["start_unified_obj_last_band"] = u0
        row["final_unified_obj_last_band"] = uf
        row["unified_obj_ratio_last_band"] = uf / u0 if u0 else None
        bf = {}
        for key in PCS_KEYS:
            lo, hi = PCS_LIMITS[PCS_KEYS.index(key)]
            arr = final_model[key]
            bf[key] = float(np.mean((arr <= lo + 1e-6) | (arr >= hi - 1e-6)))
        row["bound_fractions"] = json.dumps(bf)
        final_rows.append(row)

        for key in PCS_KEYS:
            for layer_name, sl in LAYERS:
                init_r = rms(start_disp[key][sl] - truth_disp[key][sl])
                final_r = rms(disp[key][sl] - truth_disp[key][sl])
                layer_change_rows.append({
                    "label": label, "section": section,
                    "param": key, "layer": layer_name,
                    "initial_rmse": init_r, "final_rmse": final_r,
                    "delta_rmse": final_r - init_r,
                    "relative_reduction": ((init_r - final_r) / init_r) if init_r > 1e-12 else None,
                })
        for key in DISPLAY_KEYS:
            for r in range(disp[key].shape[0]):
                final_profile_rows.append({
                    "label": label, "section": section, "param": key,
                    "row": r, "depth_m": r * DEPTH_STEP_M,
                    "truth": float(truth_disp[key][r, CENTER_COL]),
                    "initial": float(start_disp[key][r, CENTER_COL]),
                    "estimate": float(disp[key][r, CENTER_COL]),
                })
        for band_stat in summary.get("preconditioner_stats", []):
            pr = {"label": label, "section": section,
                  "band": band_stat.get("band"),
                  "cutoff_Hz": band_stat.get("band_cutoff_Hz"),
                  "variant": band_stat.get("variant")}
            for k in ("D_min", "D_median", "D_max", "D_top_mean", "D_middle_mean", "D_deep_mean"):
                for key in PCS_KEYS:
                    pr[f"{k}_{key}"] = band_stat.get(k, {}).get(key)
            pr["factors_json"] = json.dumps(band_stat.get("factors", {}), ensure_ascii=False)
            precond_rows.append(pr)
        print("processed", label, flush=True)

    def write_csv(name, rows):
        if not rows:
            return
        fields = list(rows[0].keys())
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in fields})

    write_csv("stage_summary.csv", stage_summary_rows)
    write_csv("sw_layers_by_stage.csv", sw_layer_rows)
    write_csv("parameter_metrics_by_stage.csv", param_metric_rows)
    write_csv("profiles_sw_by_stage.csv", profile_rows)
    write_csv("gradient_layers_by_stage.csv", grad_rows)
    write_csv("final_overall.csv", final_rows)
    write_csv("layer_rmse_init_final.csv", layer_change_rows)
    write_csv("final_profiles.csv", final_profile_rows)
    write_csv("precond_stats.csv", precond_rows)
    meta = {
        "manifest": str(args.manifest), "device": args.device,
        "n_runs": len(final_rows), "n_stage_records": len(stage_summary_rows),
        "layer_ranges": {n: [s.start, s.stop] for n, s in LAYERS},
        "center_column": CENTER_COL,
        "nrmse_definition": "RMS(estimate - truth) / ptp(truth) in displayed units",
        "unified_objective": "data loss (weight=1/filtered observation energy) + Tikhonov with denominator fixed to 3 parameters",
    }
    (out / "metrics_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                                            encoding="utf-8")
    print("Wrote", out, flush=True)


if __name__ == "__main__":
    main()
