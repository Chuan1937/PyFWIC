#!/usr/bin/env python3
"""P1 diagnostic: Layered PCS baseline with round-1 trial01 settings and the
corrected exact adjoint (chpr=100).

Fixed settings: xi=0.1, beta=1, tikhonov_x=0.01, 7 shots, six frequency bands
(10/20/25/35/40/55 Hz), <=10 L-BFGS-B iterations per band, original initial model.
No calibration / simulation branch is run.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyopencl as cl
import scipy
import matplotlib

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(MON))

from PyFWI import acquisition  # noqa: E402
from PyFWI.wave_propagation import WavePropagator  # noqa: E402

from case import (DT, DV_KEYS, DV_LIMITS, DV_SCALE, FDOM, PCS_KEYS, PCS_LIMITS,  # noqa: E402
                  PCS_SCALE, check_pcs_derivative, layered_models, pcs_to_dv,
                  save_arrays, save_json)
from invert import pressure, run_stage  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="0:1")
    ap.add_argument("--xi", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tikhonov-x", type=float, default=0.01)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.environ["PYOPENCL_CTX"] = args.device
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "run.json"
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                            capture_output=True, text=True).stdout.strip()
    pcs, elastic, initial_pcs = layered_models()
    initial_dv = pcs_to_dv(initial_pcs)
    derivative_check = check_pcs_derivative(initial_pcs)
    shape = pcs[0]["phi"].shape
    dh = 10.0
    ns = 7
    frequencies = [10, 20, 25, 35, 40, 55]
    parameters = {"dh": dh, "dt": DT, "t": 0.8, "fdom": FDOM, "sdo": 4,
                  "npml": 20, "pmlR": 1e-5, "pml_dir": 2, "rec_dis": dh,
                  "acq_type": 2, "seimogram_shape": "2d",
                  "energy_balancing": False}
    sources, receivers, nr_surface, nr_well = acquisition.acq_parameters(
        ns, dh, dh * shape[1], dh * shape[0], dh, parameters["sdo"], acq_type=2)
    sources[:, 0] = np.rint(sources[:, 0] / dh) * dh
    receivers[nr_well:nr_well + nr_surface, 1] -= 2 * dh
    source = acquisition.Source(sources, dh, DT)
    source.Ricker(FDOM)
    wave = WavePropagator(parameters, source, receivers, shape, components=0,
                          chpr=100, n_well_rec=nr_well)
    config = {"case": "layered", "mode": "pcs_baseline_diagnostic_only",
              "xi": args.xi, "beta": args.beta, "tikhonov_x": args.tikhonov_x,
              "iterations_per_band": args.iterations, "frequencies_Hz": frequencies,
              "truth": "pcs", "checkpoint_percentage": 100, "forward": parameters,
              "shape_zx": list(shape), "sources_xz_m": sources.tolist(),
              "dv_scale": list(DV_SCALE), "pcs_scale": list(PCS_SCALE),
              "dv_bounds": [list(b) for b in DV_LIMITS],
              "pcs_bounds": [list(b) for b in PCS_LIMITS],
              "n_well_receivers_per_side": int(nr_well)}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not args.resume or previous.get("commit") != commit or previous.get("config") != config:
            raise ValueError("输出目录已有不同配置/提交的运行记录；请换目录或 --resume")
    else:
        if any(out.iterdir()):
            raise ValueError("请选择空输出目录")
        save_json(manifest_path, {
            "commit": commit, "config": config,
            "device": {"index": args.device, "name": wave.queue.device.name,
                       "platform": wave.queue.device.platform.name,
                       "driver": wave.queue.device.driver_version,
                       "memory_bytes": wave.queue.device.global_mem_size},
            "versions": {"python": sys.version, "numpy": np.__version__,
                         "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                         "pyopencl": cl.VERSION_TEXT},
            "samples": {"nt": wave.nt_ext, "internal_nt": wave.nt,
                        "internal_dt_s": float(wave.dt)},
            "pcs_derivative_relative_error": derivative_check})

    models_path = out / "models.npz"
    obs_path = out / "observations.npz"
    if not (args.resume and models_path.exists()):
        save_arrays(models_path, **{
            f"{prefix}_{key}": values
            for prefix, model in zip(("pcs_bl", "pcs_ml", "dv_bl", "dv_ml",
                                      "initial_dv", "initial_pcs"),
                                     (*pcs, *elastic, initial_dv, initial_pcs))
            for key, values in model.items()})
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
          f"xi={args.xi} beta={args.beta} tikhonov_x={args.tikhonov_x} "
          f"iterations={args.iterations} bands={frequencies}", flush=True)
    started = time.perf_counter()
    baseline, = run_stage(
        wave, observations[:1], initial_pcs, PCS_KEYS, PCS_SCALE, PCS_LIMITS,
        frequencies, args.iterations, 0., out / "pcs_baseline", args.resume,
        tikhonov_x=args.tikhonov_x, weights=(1., args.xi, args.beta))
    elapsed = time.perf_counter() - started
    bands = []
    for k, cutoff in enumerate(frequencies, 1):
        path = out / "pcs_baseline" / f"band_{k:02d}.npz"
        if not path.exists():
            continue
        with np.load(path) as saved:
            history = out / "pcs_baseline" / f"band_{k:02d}.csv"
            import csv
            evals = list(csv.DictReader(history.open())) if history.exists() else []
            grad_norms = [float(e["gradient_l2"]) for e in evals if e["gradient_l2"]]
            bands.append({"band": k, "cutoff_Hz": cutoff,
                          "iterations": int(saved["iterations"]),
                          "evaluations": int(saved["evaluations"]),
                          "status": int(saved["status"]),
                          "objective_initial": float(saved["objective_initial"]),
                          "objective_final": float(saved["objective_final"]),
                          "update_l2": float(saved["update_l2"]),
                          "gradient_l2_initial": grad_norms[0] if grad_norms else None,
                          "gradient_l2_final": grad_norms[-1] if grad_norms else None,
                          "seconds": float(evals[-1]["seconds"]) if evals else None})
    summary_path = out / "summary.json"
    summary = {"commit": commit, "elapsed_s": elapsed, "bands": bands}
    if summary_path.exists():
        prior = json.loads(summary_path.read_text(encoding="utf-8"))
        if prior.get("commit") == commit and args.resume:
            summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        else:
            summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    else:
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print("Wrote", out, flush=True)


if __name__ == "__main__":
    main()
