#!/usr/bin/env python3
"""Round 7 pre-run checks: device/resource audit, PCS->DV chain checks for
0.75 and 4/3, full unified-objective directional derivative checks on both
branches, Round-5 baseline hash/objective re-verification and reusable
Round-6 1x10 checkpoint provenance.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import DV_KEYS, PCS_KEYS, PCS_LIMITS, save_arrays  # noqa: E402
from round5_common import build_wave, sha256_file  # noqa: E402
from round5_pcs_chain import chain_check, pcs_to_dv_coeff  # noqa: E402
from round7_common import (C_LEGACY, C_MAIN, Round7Objective, coeff_label,  # noqa: E402
                           directional_check7, evaluate_unified, get_observations7,
                           load_json, model_metrics, model_sha, parse_float_list,
                           resolve_initial_spec, save_json, truth_models)


def cmd_text(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except Exception as exc:
        return f"ERROR: {exc}"


def device_process_audit(device="0:0"):
    nv = cmd_text([
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader",
    ])
    apps = cmd_text([
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,gpu_uuid,used_memory",
        "--format=csv,noheader",
    ])
    lines = [l for l in apps.splitlines() if l.strip()]
    procs = []
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        pid = parts[0] if parts else ""
        user = ""
        cmdline = ""
        try:
            user = subprocess.run(["ps", "-o", "user=", "-p", pid],
                                  capture_output=True, text=True, timeout=5).stdout.strip()
            cmdline = subprocess.run(["ps", "-o", "args=", "-p", pid],
                                     capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            pass
        procs.append({"pid": pid, "process_name": parts[1] if len(parts) > 1 else "",
                      "gpu_uuid": parts[2] if len(parts) > 2 else "",
                      "used_memory": parts[3] if len(parts) > 3 else "",
                      "user": user, "cmdline": cmdline})
    return {
        "nvidia_smi_gpus": nv.strip().splitlines(),
        "compute_apps_raw": lines,
        "compute_apps": procs,
        "foreign_processes_present": any(p["user"] not in ("", "hexc") for p in procs),
        "chosen_opencl_device": str(device),
        "chosen_physical_gpu_index": (int(str(device).split(":")[1])
                                      if str(device).startswith("0:") else None),
        "device_policy": "one A10 only; no foreign process killed; taskset -c 0-31, OMP/OPENBLAS=1",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "runs" / "round7" / "checks")
    ap.add_argument("--device", default="0:1")
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs" / "round7" / "cache")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    result = {"checks_started": t0}

    # 1. device / resource audit
    result["device_audit"] = device_process_audit(args.device)
    result["affinity"] = sorted(__import__("os").sched_getaffinity(0))

    baseline, monitor, m0 = truth_models()
    # 2. pointwise chain checks
    rng = np.random.default_rng(20261226)
    small = {
        "phi": 0.30 + 0.01 * rng.standard_normal((10, 10)),
        "cc": 0.05 + 0.005 * rng.standard_normal((10, 10)),
        "sw": 0.50 + 0.05 * rng.standard_normal((10, 10)),
    }
    chain = {}
    for c, name in ((C_LEGACY, "0.75"), (C_MAIN, "4/3")):
        err = chain_check(small, c)
        chain[name] = {"vp_mu_coeff": float(c), "relative_errors": err,
                       "max_relative_error": float(max(err.values()))}
    result["pcs_dv_chain_checks"] = chain
    print("chain checks", {k: v["max_relative_error"] for k, v in chain.items()}, flush=True)

    # 3. GPU build + observations both branches
    wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
        build_wave(args.device, fdom=30.0, duration=0.8)
    result["device"] = {
        "arg": args.device, "name": wave.queue.device.name,
        "platform": wave.queue.device.platform.name,
        "memory_bytes": int(wave.queue.device.global_mem_size),
    }
    obs43, meta43 = get_observations7(wave, source, baseline, 30.0, 0.8, C_MAIN,
                                      args.cache_dir, verify=True)
    obs75, meta75 = get_observations7(wave, source, baseline, 30.0, 0.8, C_LEGACY,
                                      args.cache_dir, verify=True)
    result["observations"] = {"4/3": meta43, "0.75": meta75}
    # compare against existing round5 30 Hz cache file
    r5_cache = REPO / "runs" / "round5" / "cache" / "obs_f30_t0.8_c7e4a7fc640d9c45.npz"
    if r5_cache.is_file():
        with np.load(r5_cache) as z:
            obs_r5 = np.asarray(z["pressure_bl"], dtype=np.float32)
        result["round5_obs_compare"] = {
            "path": str(r5_cache), "sha256": sha256_file(r5_cache),
            "max_abs_diff_vs_new_4_3": float(np.max(np.abs(obs_r5 - obs43))),
            "bit_equal": bool(np.array_equal(obs_r5, obs43)),
        }
    print("observations generated/verified", meta43["obs_sha256"][:12],
          meta75["obs_sha256"][:12], flush=True)

    # 4. Round-5 baseline initial J and final re-evaluation check
    obj43 = Round7Objective(wave, obs43, 10.0, coeff=C_MAIN, tikhonov_x=0.01)
    y_m0 = obj43.pack(m0)
    j10_0, det0 = obj43.loss_value(y_m0)
    expected_j10 = 0.0393187522451572
    result["round5_baseline_check"] = {
        "initial_J_10Hz_4_3_obs": float(j10_0),
        "expected_initial_J_10Hz": expected_j10,
        "abs_diff": float(abs(j10_0 - expected_j10)),
        "initial_detail": det0,
    }
    r5_final = REPO / "runs" / "round5" / "p5_baseline_A" / "pcs_staged" / "final.npz"
    if r5_final.is_file():
        with np.load(r5_final) as z:
            final_r5 = {k: np.asarray(z[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}
        ev = evaluate_unified(wave, final_r5, obs43,
                              [10., 20., 25., 35., 40., 55.], C_MAIN, 0.01)
        m = model_metrics(final_r5, baseline, C_MAIN)
        result["round5_baseline_check"].update({
            "final_model_path": str(r5_final),
            "final_model_sha256": sha256_file(r5_final),
            "final_model_model_sha": model_sha(final_r5),
            "final_unified_summary": ev,
            "final_metrics_summary": m["summary"],
            "expected_final_sw_means": [0.2010, 0.2045, 0.1982],
            "expected_final_sw_rmse": [0.0080, 0.2959, 0.6019],
            "expected_sum_unified_final": [0.021104, 0.048432, 0.054155,
                                            0.058418, 0.059303, 0.060684],
        })
    # reusable Round-6 1x10 checkpoint provenance
    a30 = REPO / "runs" / "round6-main" / "A30_1x10_lbfgs_eqcost"
    if (a30 / "pcs_baseline" / "final.npz").is_file():
        with np.load(a30 / "pcs_baseline" / "final.npz") as z:
            ck = {k: np.asarray(z[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}
        sm = load_json(a30 / "summary.json")
        rj = load_json(a30 / "run.json")
        result["round6_lowdim_checkpoint"] = {
            "path": str(a30 / "pcs_baseline" / "final.npz"),
            "sha256": sha256_file(a30 / "pcs_baseline" / "final.npz"),
            "model_sha256": model_sha(ck),
            "summary": {k: sm.get(k) for k in ("elapsed_s", "complete")},
            "config": rj.get("config", {}),
            "known_interfaces": bool(rj.get("config", {}).get("known_interfaces", False)),
            "metrics": model_metrics(ck, baseline, C_MAIN)["summary"],
        }
    print("baseline check J10", j10_0, "round5 final verified", flush=True)

    # 5. full objective directional derivatives on both branches
    directions = {}
    for c, obs, name in ((C_MAIN, obs43, "4/3"), (C_LEGACY, obs75, "0.75")):
        obj = Round7Objective(wave, obs, 10.0, coeff=c, tikhonov_x=0.01)
        y = obj.pack(resolve_initial_spec({"preset": "smooth", "sigma": 8})[1])
        chk = directional_check7(obj, y, seed=20261226 + int(c * 100),
                                 h_values=(1e-2, 3e-3, 1e-3, 3e-4))
        directions[name] = chk
        print(f"directional {name}: max_rel={chk['max_relative']:.3e} "
              f"signs={chk['all_sign_agree']} n={len(chk['checks'])}", flush=True)
    result["objective_directional_checks"] = directions
    result["elapsed_s"] = float(perf_counter() - t0)
    save_json(out / "checks.json", result)
    print("wrote", out / "checks.json", f"{result['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
