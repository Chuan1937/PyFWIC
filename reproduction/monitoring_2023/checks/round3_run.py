#!/usr/bin/env python3
"""Round 3 driver for layered PCS baseline experiments.

Runs one configuration of the fixed discrete-adjoint layered PCS baseline with
the trial01 weights (xi=0.1, beta=1, tikhonov_x=0.01) and 7 shots.

Experiment variations are explicit on the command line:
  --frequencies   low-pass cutoffs in Hz (default A: 10,20,25,35,40,55)
  --iterations    L-BFGS-B max iterations per band (default 10)
  --active        parameters updated (comma list from phi,cc,sw; default all)

For diagnostic parameter-crosstalk groups, non-active PCS parameters are fixed
at the baseline truth and active parameters start from the original initial
model (M0).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pyopencl as cl
import scipy

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(MON))

from PyFWI import acquisition  # noqa: E402
from PyFWI.wave_propagation import WavePropagator  # noqa: E402

from case import (DT, DV_KEYS, DV_LIMITS, DV_SCALE, FDOM, PCS_KEYS,  # noqa: E402
                  PCS_LIMITS, PCS_SCALE, check_pcs_derivative, layered_models,
                  pcs_to_dv, save_arrays, save_json)
from invert import pressure, run_stage  # noqa: E402

BANDWIDTHS = {
    "A": [10, 20, 25, 35, 40, 55],
    "B": [5, 10, 20, 25, 35, 40, 55],
    "C": [3, 5, 8, 10, 15, 20, 25, 35, 40, 55],
    "D": [2, 3, 5, 8, 10, 15, 20, 25, 35, 40, 55],
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--device", default="0:1")
    ap.add_argument("--frequencies", default="A",
                    help="comma-separated Hz list or sequence label A/B/C/D")
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--active", default="phi,cc,sw",
                    help="comma-separated subset of phi,cc,sw")
    ap.add_argument("--xi", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tikhonov-x", type=float, default=0.01)
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def build_wave(device):
    pcs, elastic, initial_pcs = layered_models()
    shape = pcs[0]["phi"].shape
    dh = 10.0
    parameters = {"dh": dh, "dt": DT, "t": 0.8, "fdom": FDOM, "sdo": 4,
                  "npml": 20, "pmlR": 1e-5, "pml_dir": 2, "rec_dis": dh,
                  "acq_type": 2, "seimogram_shape": "2d",
                  "energy_balancing": False}
    ns = 7
    sources, receivers, nr_surface, nr_well = acquisition.acq_parameters(
        ns, dh, dh * shape[1], dh * shape[0], dh, parameters["sdo"], acq_type=2)
    sources[:, 0] = np.rint(sources[:, 0] / dh) * dh
    receivers[nr_well:nr_well + nr_surface, 1] -= 2 * dh
    source = acquisition.Source(sources, dh, DT)
    source.Ricker(FDOM)
    os.environ["PYOPENCL_CTX"] = device
    wave = WavePropagator(parameters, source, receivers, shape, components=0,
                          chpr=100, n_well_rec=nr_well)
    return wave, pcs, elastic, initial_pcs, parameters, sources, receivers, nr_surface, nr_well, source


def band_summary(out):
    bands = []
    pcs_dir = out / "pcs_baseline"
    for k, band_file in enumerate(sorted(pcs_dir.glob("band_*.npz")), 1):
        with np.load(band_file) as saved:
            csv_path = band_file.with_suffix(".csv")
            evals = list(csv.DictReader(csv_path.open(encoding="utf-8"))) if csv_path.exists() else []
            grad_values = [float(e["gradient_l2"]) for e in evals if e.get("gradient_l2")]
            objective_values = [float(e["objective"]) for e in evals]
            seconds = float(evals[-1]["seconds"]) if evals else None
            status = int(saved["status"])
            message = str(saved["message"])
            if status == 1:
                stop = "max_iterations"
            elif status == 0:
                stop = "convergence"
            elif status == 2:
                stop = "line_search_abnormal"
            else:
                stop = f"status_{status}"
            bands.append({
                "band": k,
                "cutoff_Hz": float(saved["frequency"]),
                "iterations": int(saved["iterations"]),
                "evaluations": int(saved["evaluations"]),
                "objective_initial": float(saved["objective_initial"]),
                "objective_final": float(saved["objective_final"]),
                "objective_last_csv": objective_values[-1] if objective_values else None,
                "gradient_l2_initial": grad_values[0] if grad_values else None,
                "gradient_l2_final": grad_values[-1] if grad_values else None,
                "update_l2": float(saved["update_l2"]),
                "status": status,
                "message": message,
                "stop_reason": stop,
                "seconds": seconds,
            })
    return bands


def main():
    args = parse_args()
    if args.frequencies in BANDWIDTHS:
        frequencies = BANDWIDTHS[args.frequencies]
    else:
        frequencies = [float(v) for v in args.frequencies.split(",") if v.strip()]
        frequencies = [int(v) if float(v).is_integer() else float(v) for v in frequencies]
    active = [k.strip() for k in args.active.split(",") if k.strip()]
    if not active or any(k not in PCS_KEYS for k in active):
        raise ValueError(f"active must be subset of {PCS_KEYS}")
    active = [k for k in PCS_KEYS if k in active]
    if args.iterations < 1:
        raise ValueError("iterations must be positive")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "run.json"
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                            capture_output=True, text=True).stdout.strip()
    wave, pcs, elastic, initial_pcs, parameters, sources, receivers, nr_surface, nr_well, source = build_wave(args.device)
    shape = pcs[0]["phi"].shape
    truth_pcs = {k: np.asarray(pcs[0][k], dtype=np.float64) for k in PCS_KEYS}
    # Active parameters start from the original initial model; inactive ones are
    # fixed at the baseline truth for diagnostic stutter groups.
    start_model = {
        k: (initial_pcs[k].astype(np.float64) if k in active else truth_pcs[k].copy())
        for k in PCS_KEYS
    }
    config = {
        "case": "layered",
        "mode": "round3_pcs_baseline",
        "label": args.label,
        "xi": args.xi,
        "beta": args.beta,
        "tikhonov_x": args.tikhonov_x,
        "iterations_per_band": args.iterations,
        "frequencies_Hz": frequencies,
        "active_parameters": active,
        "truth_fixed_parameters": [k for k in PCS_KEYS if k not in active],
        "truth": "pcs",
        "checkpoint_percentage": 100,
        "forward": parameters,
        "shape_zx": list(shape),
        "sources_xz_m": sources.tolist(),
        "dv_scale": list(DV_SCALE),
        "pcs_scale": list(PCS_SCALE),
        "dv_bounds": [list(b) for b in DV_LIMITS],
        "pcs_bounds": [list(b) for b in PCS_LIMITS],
        "n_well_receivers_per_side": int(nr_well),
    }
    derivative_check = check_pcs_derivative(initial_pcs)
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not args.resume or previous.get("commit") != commit or previous.get("config") != config:
            raise ValueError("输出目录已有不同配置/提交的运行记录；请换目录或 --resume")
    else:
        if any(out.iterdir()):
            raise ValueError("请选择空输出目录")
        save_json(manifest_path, {
            "commit": commit,
            "config": config,
            "device": {"index": args.device, "name": wave.queue.device.name,
                       "platform": wave.queue.device.platform.name,
                       "driver": wave.queue.device.driver_version,
                       "memory_bytes": wave.queue.device.global_mem_size},
            "versions": {"python": sys.version, "numpy": np.__version__,
                         "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                         "pyopencl": cl.VERSION_TEXT},
            "samples": {"nt": wave.nt_ext, "internal_nt": wave.nt,
                        "internal_dt_s": float(wave.dt)},
            "pcs_derivative_relative_error": derivative_check,
        })

    models_path = out / "models.npz"
    obs_path = out / "observations.npz"
    if not (args.resume and models_path.exists()):
        save_arrays(models_path, **{
            f"{prefix}_{key}": values
            for prefix, model in zip(("pcs_bl", "pcs_ml", "dv_bl", "dv_ml",
                                      "initial_dv", "initial_pcs"),
                                     (*pcs, *elastic, pcs_to_dv(initial_pcs), initial_pcs))
            for key, values in model.items()
        })
    if args.resume and obs_path.exists():
        with np.load(obs_path) as saved:
            observations = [saved["pressure_bl"], saved["pressure_ml"]]
    else:
        observations = [pressure(wave, model) for model in elastic]
        save_arrays(obs_path, pressure_bl=observations[0], pressure_ml=observations[1],
                    pressure_delta=observations[1] - observations[0],
                    source_xz_m=sources, receiver_xz_m=receivers,
                    time_s=DT * np.arange(wave.nt_ext))

    print(f"commit {commit} device {args.device}:{wave.queue.device.name}; "
          f"label={args.label} active={active} fixed={config['truth_fixed_parameters']} "
          f"xi={args.xi} beta={args.beta} tikhonov_x={args.tikhonov_x} "
          f"iterations={args.iterations} bands={frequencies}", flush=True)
    started = time.perf_counter()
    scipy_scale = list(PCS_SCALE)
    if set(active) == set(PCS_KEYS):
        pass
    # run_stage uses selected keys in the supplied order and keeps all other
    # PCS keys at their start values.
    run_stage(wave, observations[:1], start_model, active, scipy_scale, PCS_LIMITS,
              frequencies, args.iterations, 0., out / "pcs_baseline", args.resume,
              tikhonov_x=args.tikhonov_x, weights=(1., args.xi, args.beta))
    elapsed = time.perf_counter() - started
    bands = band_summary(out)
    save_json(out / "summary.json", {
        "commit": commit,
        "label": args.label,
        "active_parameters": active,
        "truth_fixed_parameters": config["truth_fixed_parameters"],
        "frequencies_Hz": frequencies,
        "iterations_per_band": args.iterations,
        "elapsed_s": elapsed,
        "bands": bands,
    })
    print(f"完成 {out} 用时 {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
