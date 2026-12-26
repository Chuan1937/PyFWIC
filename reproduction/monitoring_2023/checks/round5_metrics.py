#!/usr/bin/env python3
"""Round 5 metrics: layered truth/model errors, bounds, objectives, gradients,
source-wavelet/cache audits and baseline reproduction checks (CPU only)."""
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

from case import DV_KEYS, PCS_KEYS, PCS_LIMITS, pcs_to_dv  # noqa: E402
from round5_pcs_chain import pcs_to_dv_coeff  # noqa: E402

LAYERS = (("top", slice(0, 37)), ("middle", slice(37, 65)), ("deep", slice(65, 100)))
CENTER_COL = 50
DEPTH_STEP_M = 10.0
DISPLAY_PARAMS = ("phi", "cc", "sw", "vp", "vs", "rho")
PCS_PARAMS = tuple(PCS_KEYS)


def rms(a):
    a = np.asarray(a, dtype=np.float64)
    return float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0


def display(model, rho_gas=100.0):
    model64 = {k: np.asarray(model[k], dtype=np.float64) for k in PCS_KEYS}
    if abs(float(rho_gas) - 100.0) < 1e-9:
        dv = pcs_to_dv(model64)
    else:
        dv = pcs_to_dv_coeff(model64, 4.0 / 3.0, rho_gas=float(rho_gas))
    out = {k: np.asarray(model[k], dtype=np.float64) for k in PCS_KEYS}
    for key in DV_KEYS:
        out[key] = np.asarray(dv[key], dtype=np.float64) / 1000.0
    return out


def load_npz(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    final_rows, sw_layer_rows, param_rows, layer_change_rows = [], [], [], []
    stage_rows, ref_rows, source_rows, grad_rows, bounds_rows, profile_rows = [], [], [], [], [], []

    for entry in manifest:
        label = entry["label"]
        section = entry.get("section", "")
        description = entry.get("description", "")
        run_dir = Path(entry["run"])
        if not run_dir.is_absolute():
            run_dir = REPO / run_dir
        run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        config = run_meta.get("config", {})
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        arrays = load_npz(run_dir / "models.npz")
        truth_pcs = {k: np.asarray(arrays[f"pcs_bl_{k}"], dtype=np.float64) for k in PCS_KEYS}
        start_pcs = {k: np.asarray(arrays[f"start_pcs_{k}"], dtype=np.float64) for k in PCS_KEYS}
        final_path = run_dir / "pcs_staged" / "final.npz"
        if not final_path.exists():
            print("skip incomplete", label)
            continue
        fin = load_npz(final_path)
        final_pcs = {k: np.asarray(fin[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}
        rho_gas = float(config.get("rho_gas_kg_m3", 100.0))
        truth_d = display(truth_pcs, rho_gas)
        start_d = display(start_pcs, rho_gas)
        final_d = display(final_pcs, rho_gas)
        device = run_meta.get("device", {})
        fdom_list = config.get("fdom_Hz", [])
        freqs = config.get("frequencies_Hz", [])
        iter_n = config.get("iterations_per_band", 0)
        # aggregate stages
        bands = summary.get("bands", [])
        stages = [st for b in bands for st in b.get("stages", [])]
        n_nonfinite = 0
        for b in bands:
            for st in b.get("stages", []):
                bi, si = int(st["band"]), int(st["stage"])
                hist = run_dir / "pcs_staged" / f"band_{bi:02d}_stage_{si:02d}.csv"
                if hist.exists():
                    for row in read_csv(hist):
                        try:
                            val = float(row["objective"])
                            if not np.isfinite(val) or val >= 1e29:
                                n_nonfinite += 1
                        except Exception:
                            n_nonfinite += 1
                stage_rows.append({
                    "label": label, "section": section, "band": bi, "stage": si,
                    "cutoff_Hz": st.get("cutoff_Hz"), "fdom_Hz": st.get("fdom_Hz"),
                    "active": st.get("active"), "maxiter": st.get("maxiter"),
                    "iterations_nit": st.get("iterations_nit"),
                    "evaluations_nfev": st.get("evaluations_nfev"),
                    "evaluations_logged": st.get("evaluations_logged"),
                    "diagnostic_evaluations": st.get("diagnostic_evaluations"),
                    "total_evaluations_actual": st.get("total_evaluations_actual"),
                    "status": st.get("status"), "stop_reason": st.get("stop_reason"),
                    "message": st.get("message"), "seconds": st.get("seconds"),
                    "objective_initial": st.get("objective_initial"),
                    "objective_final": st.get("objective_final"),
                    "data_final": st.get("data_final"),
                    "penalty_final": st.get("penalty_final"),
                    "unified_objective_end": st.get("unified_objective_end"),
                    "unified_data_end": st.get("unified_data_end"),
                    "unified_penalty_end": st.get("unified_penalty_end"),
                    "endpoint_loss_minus_eval_final": st.get("endpoint_loss_minus_eval_final"),
                    "gradient_l2_u_initial": st.get("gradient_l2_u_initial"),
                    "gradient_l2_u_final": st.get("gradient_l2_u_final"),
                    "gradient_l2_y_initial": st.get("gradient_l2_y_initial"),
                    "gradient_l2_y_final": st.get("gradient_l2_y_final"),
                    "update_l2": st.get("update_l2"),
                    "cache_key": st.get("cache_key"),
                })
        # final metrics
        row = {
            "label": label, "section": section, "display_name": entry.get("display_name", label),
            "description": description, "diagnostic": entry.get("diagnostic", False),
            "device_arg": device.get("arg", device.get("index")),
            "device_name": device.get("name"), "device_platform": device.get("platform"),
            "duration_s": config.get("duration_s"), "frequencies_Hz": ",".join(map(str, freqs)),
            "fdom_Hz": ",".join(map(str, fdom_list)),
            "iterations_per_band": iter_n, "xi": config.get("xi"), "beta": config.get("beta"),
            "tikhonov_x": config.get("tikhonov_x"), "initial": config.get("initial"),
            "elapsed_s": summary.get("elapsed_s"), "wall_time": summary.get("wall_time"),
            "commit": run_meta.get("commit"), "git_dirty_at_run": run_meta.get("git_dirty_at_run"),
            "total_iterations": summary.get("total_iterations"),
            "total_evaluations_nfev": summary.get("total_evaluations_nfev"),
            "total_diagnostic_evaluations": summary.get("total_diagnostic_evaluations"),
            "total_evaluations_actual": summary.get("total_evaluations_actual"),
            "total_stage_seconds": summary.get("total_stage_seconds"),
            "n_bands": len(bands), "n_nonfinite_logged_evals": n_nonfinite,
            "n_status_maxiter": sum(1 for s in stages if s.get("status") == 1),
            "n_status_converged": sum(1 for s in stages if s.get("status") == 0),
            "n_status_abnormal": sum(1 for s in stages if s.get("status") == 2),
        }
        for layer, sl in LAYERS:
            est, tru = final_pcs["sw"][sl], truth_pcs["sw"][sl]
            init_r = rms(start_pcs["sw"][sl] - tru)
            fr = rms(est - tru)
            row[f"sw_{layer}_mean"] = float(np.mean(est))
            row[f"sw_{layer}_std"] = float(np.std(est))
            row[f"sw_{layer}_rmse"] = fr
            row[f"sw_{layer}_initial_rmse"] = init_r
            row[f"sw_{layer}_relative_reduction"] = ((init_r - fr) / init_r) if init_r > 1e-12 else None
        row["sw_whole_rmse"] = rms(final_pcs["sw"] - truth_pcs["sw"])
        row["sw_center_rmse"] = rms(final_pcs["sw"][:, CENTER_COL] - truth_pcs["sw"][:, CENTER_COL])
        for key in DISPLAY_PARAMS:
            est, tru = final_d[key], truth_d[key]
            ptp = float(np.ptp(tru))
            er = rms(est - tru)
            row[f"rmse_{key}"] = er
            row[f"nrmse_{key}"] = er / ptp if ptp > 0 else None
            row[f"center_rmse_{key}"] = rms(est[:, CENTER_COL] - tru[:, CENTER_COL])
            row[f"deep_rmse_{key}"] = rms(est[65:] - tru[65:])
            row[f"initial_rmse_{key}"] = rms(start_d[key] - tru)
        # bounds
        bf_json = {}
        for key in PCS_PARAMS:
            lo, hi = PCS_LIMITS[PCS_KEYS.index(key)]
            arr = final_pcs[key]
            whole_touch = float(np.mean((arr <= lo + 1e-6) | (arr >= hi - 1e-6)))
            whole_near = float(np.mean((arr <= lo + 0.01 * (hi - lo)) |
                                       (arr >= hi - 0.01 * (hi - lo))))
            bf_json[key] = {"whole_touch": whole_touch, "whole_near": whole_near,
                            "min": float(arr.min()), "max": float(arr.max())}
            for layer, sl in LAYERS:
                a = arr[sl]
                br = {"label": label, "section": section, "param": key, "layer": layer,
                      "lo": lo, "hi": hi, "param_min": float(a.min()), "param_max": float(a.max()),
                      "param_mean": float(a.mean()), "param_std": float(a.std()),
                      "bound_touch_fraction": float(np.mean((a <= lo + 1e-6) | (a >= hi - 1e-6))),
                      "near_bound_fraction": float(np.mean((a <= lo + 0.01 * (hi - lo)) |
                                                           (a >= hi - 0.01 * (hi - lo))))}
                bounds_rows.append(br)
        row["bounds_json"] = json.dumps(bf_json, ensure_ascii=False)
        # objectives from summary
        if bands:
            first_stage = bands[0]["stages"][0]
            last_stage = bands[-1]["stages"][-1]
            row["first_band_cutoff_Hz"] = bands[0].get("cutoff_Hz")
            row["first_band_objective_initial"] = first_stage.get("objective_initial")
            row["first_band_objective_final"] = first_stage.get("objective_final")
            row["last_band_cutoff_Hz"] = bands[-1].get("cutoff_Hz")
            row["last_band_objective_initial"] = last_stage.get("objective_initial")
            row["last_band_objective_final"] = last_stage.get("objective_final")
            row["last_band_unified_objective_end"] = last_stage.get("unified_objective_end")
            row["last_band_unified_data_end"] = last_stage.get("unified_data_end")
            row["last_band_unified_ratio_final_initial"] = (
                float(last_stage.get("unified_objective_end")) /
                float(last_stage.get("objective_initial"))
                if (last_stage.get("unified_objective_end") is not None and
                    last_stage.get("objective_initial")) else None)
        # reference 30 Hz
        ref = summary.get("reference_30hz")
        if ref:
            row["ref30_sum_final_data"] = ref.get("sum_final_data")
            row["ref30_sum_start_data"] = ref.get("sum_start_data")
            for rb in ref.get("bands", []):
                ref_rows.append({
                    "label": label, "section": section,
                    "cutoff_Hz": rb["cutoff_Hz"],
                    "start_unified": rb["start_unified"], "start_data": rb["start_data"],
                    "start_penalty": rb["start_penalty"],
                    "final_unified": rb["final_unified"], "final_data": rb["final_data"],
                    "final_penalty": rb["final_penalty"],
                    "ratio_final_start": rb["ratio_final_start"],
                    "relative_reduction": rb["relative_reduction"],
                })
            for rb in ref.get("bands", []):
                if abs(float(rb["cutoff_Hz"]) - float(freqs[-1])) < 1e-12 if freqs else False:
                    row["ref30_last_cutoff_unified_final"] = rb["final_unified"]
                    row["ref30_last_cutoff_unified_start"] = rb["start_unified"]
                    break
        final_rows.append(row)

        # per-band sw layer trajectory
        for b in bands:
            bi = int(b["band"])
            bp = run_dir / "pcs_staged" / f"band_{bi:02d}.npz"
            if not bp.exists():
                continue
            bm = load_npz(bp)
            model_b = {k: np.asarray(bm[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}
            for layer, sl in LAYERS:
                est, tru = model_b["sw"][sl], truth_pcs["sw"][sl]
                sw_layer_rows.append({
                    "label": label, "section": section, "band": bi,
                    "cutoff_Hz": b.get("cutoff_Hz"),
                    "fdom_Hz": config.get("fdom_Hz", [])[bi - 1] if len(config.get("fdom_Hz", [])) >= bi else None,
                    "layer": layer, "truth_mean": float(np.mean(tru)),
                    "estimate_mean": float(np.mean(est)),
                    "estimate_std": float(np.std(est)),
                    "rmse": rms(est - tru),
                    "unified_objective_end": bm.get("unified_objective_end"),
                })
        # parameter metrics
        for key in DISPLAY_PARAMS:
            est, tru = final_d[key], truth_d[key]
            ptp = float(np.ptp(tru))
            pr = {"label": label, "section": section, "param": key,
                  "truth_min": float(tru.min()), "truth_max": float(tru.max()),
                  "truth_mean": float(tru.mean()), "truth_std": float(tru.std()),
                  "estimate_min": float(est.min()), "estimate_max": float(est.max()),
                  "estimate_mean": float(est.mean()), "estimate_std": float(est.std()),
                  "rmse": rms(est - tru), "nrmse": rms(est - tru) / ptp if ptp > 0 else None,
                  "center_rmse": rms(est[:, CENTER_COL] - tru[:, CENTER_COL]),
                  "initial_rmse": rms(start_d[key] - tru)}
            for layer, sl in LAYERS:
                pr[f"rmse_{layer}"] = rms(est[sl] - tru[sl])
                pr[f"mean_{layer}"] = float(est[sl].mean())
                pr[f"std_{layer}"] = float(est[sl].std())
            if key in PCS_PARAMS:
                lo, hi = PCS_LIMITS[PCS_KEYS.index(key)]
                a = final_pcs[key]
                pr["bound_touch_fraction"] = float(np.mean((a <= lo + 1e-6) | (a >= hi - 1e-6)))
                pr["near_bound_fraction"] = float(np.mean((a <= lo + 0.01 * (hi - lo)) |
                                                          (a >= hi - 0.01 * (hi - lo))))
            param_rows.append(pr)
        for key in PCS_PARAMS:
            for layer, sl in LAYERS:
                ir = rms(start_d[key][sl] - truth_d[key][sl])
                fr = rms(final_d[key][sl] - truth_d[key][sl])
                layer_change_rows.append({
                    "label": label, "section": section, "param": key, "layer": layer,
                    "initial_rmse": ir, "final_rmse": fr, "delta_rmse": fr - ir,
                    "relative_reduction": ((ir - fr) / ir) if ir > 1e-12 else None,
                })
        # source audit rows
        for sa in summary.get("source_audits", []):
            w = sa.get("wavelet", {})
            g = sa.get("gather", {})
            sr = {"label": label, "section": section,
                  "fdom_Hz": sa.get("fdom_Hz"), "duration_s": sa.get("duration_s"),
                  "cache_key": sa.get("cache_key"), "cache_hit": sa.get("cache_hit"),
                  "cache_verified_max_abs_diff": sa.get("cache_verified_max_abs_diff"),
                  "obs_sha256": sa.get("obs_sha256")}
            for src_name, dst in ((w, sr), (g, sr)):
                for k, v in src_name.items():
                    if k in ("gather_per_shot_energy",):
                        dst[k] = json.dumps(v)
                    else:
                        dst[k] = v
            source_rows.append(sr)
        # gradient csv copy
        gp = run_dir / "gradient_layers.csv"
        if gp.exists():
            for r in read_csv(gp):
                r["section"] = section
                grad_rows.append(r)
        # center profiles
        for key in DISPLAY_PARAMS:
            for z in range(final_d[key].shape[0]):
                profile_rows.append({
                    "label": label, "section": section, "param": key, "row": z,
                    "depth_m": z * DEPTH_STEP_M,
                    "truth": float(truth_d[key][z, CENTER_COL]),
                    "initial": float(start_d[key][z, CENTER_COL]),
                    "estimate": float(final_d[key][z, CENTER_COL]),
                })
        print("metrics", label, "sw_mid", row.get("sw_middle_rmse"),
              "sw_deep", row.get("sw_deep_rmse"), flush=True)

    write_csv(out / "final_overall.csv", final_rows)
    write_csv(out / "sw_layers_by_band.csv", sw_layer_rows)
    write_csv(out / "parameter_metrics.csv", param_rows)
    write_csv(out / "layer_rmse_init_final.csv", layer_change_rows)
    write_csv(out / "stage_summary.csv", stage_rows)
    write_csv(out / "reference_30hz.csv", ref_rows)
    write_csv(out / "source_audits.csv", source_rows)
    write_csv(out / "gradient_layers.csv", grad_rows)
    write_csv(out / "bounds_by_layer.csv", bounds_rows)
    write_csv(out / "center_profiles.csv", profile_rows)

    # baseline reproduction check against Round 4 A
    base_entry = next((e for e in manifest if e.get("label") == "p5_baseline_A"), None)
    r4_dir = MON / "results_round4"
    p5_run = REPO / "runs/round5/p5_baseline_A"
    if base_entry and p5_run.exists() and (MON / "results_round4" / "reproduction_check.json").exists():
        p4_run = REPO / "runs/round4/p4_baseline_A"
        check = {}
        if (p4_run / "pcs_staged/final.npz").exists():
            a = load_npz(p5_run / "pcs_staged/final.npz")
            b = load_npz(p4_run / "pcs_staged/final.npz")
            check["final_model_max_abs_diff_pcs"] = {
                k: float(np.max(np.abs(a[f"bl_{k}"] - b[f"bl_{k}"]))) for k in PCS_KEYS}
            check["final_model_max_abs_diff_pcs_max"] = max(
                check["final_model_max_abs_diff_pcs"].values())
            s5 = json.loads((p5_run / "summary.json").read_text(encoding="utf-8"))
            s4 = json.loads((p4_run / "summary.json").read_text(encoding="utf-8"))
            obj_diffs = []
            for b5, b4 in zip(s5["bands"], s4["bands"]):
                st5, st4 = b5["stages"][0], b4["stages"][0]
                obj_diffs.append(abs(st5["objective_final"] - st4["objective_final"]))
            check["band_objective_final_max_abs_diff"] = max(obj_diffs) if obj_diffs else None
            check["band_iterations_p5"] = [b["stages"][0]["iterations_nit"] for b in s5["bands"]]
            check["band_nfev_p5"] = [b["stages"][0]["evaluations_nfev"] for b in s5["bands"]]
            check["device_p5"] = s5.get("device")
            check["commit_p5"] = s5.get("commit")
            # observation check from cache vs Round4 saved
            cache_path = None
            for sa in s5.get("source_audits", []):
                if abs(float(sa.get("fdom_Hz", 0)) - 30.0) < 1e-9:
                    cache_path = sa.get("cache_path")
            if cache_path and Path(cache_path).exists() and (p4_run / "observations.npz").exists():
                obs5 = load_npz(Path(cache_path))["pressure_bl"]
                obs4 = load_npz(p4_run / "observations.npz")["pressure_bl"]
                check["observations_max_abs_diff_vs_round4_gpu"] = float(
                    np.max(np.abs(obs5 - obs4)))
            check["pass_exact"] = bool(
                check.get("final_model_max_abs_diff_pcs_max", 1) <= 1e-6
                and (check.get("band_objective_final_max_abs_diff") or 0) <= 1e-8
                and check.get("observations_max_abs_diff_vs_round4_gpu", 1) <= 1e-6)
        (out / "baseline_reproduction.json").write_text(
            json.dumps(check, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = {"manifest": str(args.manifest), "n_runs": len(final_rows),
            "layers": {n: [s.start, s.stop] for n, s in LAYERS},
            "center_column": CENTER_COL,
            "display_units": "phi/cc/sw fraction, vp/vs km/s, rho g/cm3"}
    (out / "metrics_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("wrote", out, "runs", len(final_rows), flush=True)


if __name__ == "__main__":
    main()
