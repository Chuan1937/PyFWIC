#!/usr/bin/env python3
"""Native archived-PyFWI rerun for Round 5 Section 2.

1. Reproduce the literal archive example call pattern and log any interface
   errors (duplicate `components` argument in the archived __main__ example).
2. Run a minimal native DV inversion on the archive's own ModelGenerator
   ('louboutin') configuration with corrected keyword arguments.
"""
import argparse
import json
import sys
import traceback
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(MON))

import PyFWI  # noqa: E402
from PyFWI import acquisition as acq  # noqa: E402
from PyFWI import fwi_tools as tools  # noqa: E402
from PyFWI import model_dataset as md  # noqa: E402
from PyFWI.fwi import FWI  # noqa: E402
from PyFWI.processing import prepare_residual  # noqa: E402
from PyFWI.wave_propagation import WavePropagator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=MON / "results_round5" / "archive_native")
    ap.add_argument("--iterations", type=int, default=3)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    report = {"runtime": {"python_prefix": sys.prefix, "PyFWI_file": PyFWI.__file__,
                          "wave_file": sys.modules["PyFWI.wave_propagation"].__file__,
                          "fwi_file": sys.modules["PyFWI.fwi"].__file__}}
    model_gen = md.ModelGenerator("louboutin")
    model = model_gen()
    model["vs"] *= 0
    model_shape = model[[*model][0]].shape
    inpa = {"npml": 20, "pmlR": 1e-5, "pml_dir": 2,
            "energy_balancing": False, "seisout": 0, "platform": 1, "device": 0}
    chpr, sdo, fdom = 100, 4, 25
    inpa["fn"] = 125
    vp = model["vp"]
    D = tools.Fdm(order=sdo)
    inpa["dh"] = 2.0
    inpa["dt"] = float(D.dt_computation(vp.max(), inpa["dh"]))
    inpa["t"] = 0.36
    offsetx = inpa["dh"] * model_shape[1]
    depth = inpa["dh"] * model_shape[0]
    inpa["rec_dis"] = 2.0
    ns = 1
    inpa["acq_type"] = 0
    src_loc, rec_loc, n_surface_rec, n_well_rec = acq.acq_parameters(
        ns, inpa["rec_dis"], offsetx, depth, inpa["dh"], sdo,
        inpa["acq_type"])
    report["native_config"] = {
        "model": "ModelGenerator('louboutin')", "shape": list(model_shape),
        "inpa": inpa, "sources": src_loc.tolist(), "n_receivers": int(len(rec_loc)),
        "n_well_rec": int(n_well_rec), "n_surface_rec": int(n_surface_rec),
        "fdom": fdom, "chpr": chpr,
    }
    src = acq.Source(src_loc, inpa["dh"], inpa["dt"])
    src.Ricker(fdom)
    # Literal archive __main__ example call pattern
    literal = {}
    try:
        WavePropagator(inpa, src, rec_loc, model_shape, n_well_rec, chpr=0,
                       components=inpa["seisout"])
        literal["wave_constructor"] = "no error"
    except Exception as e:
        literal["wave_constructor"] = f"{type(e).__name__}: {e}"
        literal["wave_traceback"] = traceback.format_exc()
    try:
        FWI({}, inpa, src, rec_loc, model_shape, n_well_rec, chpr=chpr,
            components=4, param_functions=None)
        literal["fwi_constructor"] = "no error"
    except Exception as e:
        literal["fwi_constructor"] = f"{type(e).__name__}: {e}"
        literal["fwi_traceback"] = traceback.format_exc()
    report["literal_archive_example"] = literal
    print("literal example errors:", {k: v for k, v in literal.items() if "traceback" not in k},
          flush=True)

    # Native-compatible run with keyword arguments
    t0 = perf_counter()
    try:
        wave = WavePropagator(inpa, src, rec_loc, model_shape,
                              components=0, n_well_rec=n_well_rec, chpr=0)
        d_obs = wave.forward_modeling(model, False)
        d_obs = prepare_residual(d_obs, 1)
        report["native_forward_seconds"] = perf_counter() - t0
        report["native_observation_shapes"] = {
            k: list(np.asarray(v).shape) for k, v in d_obs.items()}
        report["native_observation_nonzero"] = {
            k: float(np.max(np.abs(v))) for k, v in d_obs.items()}
        # native archive smoothing=True (sigma 1)
        m0 = model_gen(vintage=1, smoothing=True)
        # Ensure all 3 DV fields present; only vp is updated in archive example
        t1 = perf_counter()
        fwi = FWI(d_obs, inpa, src, rec_loc, model_shape,
                  components=0, chpr=chpr, n_well_rec=n_well_rec,
                  param_functions=None)
        fwi_inv, rms = fwi(m0, method="lbfgs", freqs=[25],
                           iter=[args.iterations], n_params=1, k_0=1, k_end=2)
        report["native_inversion"] = {
            "status": "ok", "seconds": perf_counter() - t1,
            "rms_history": [float(np.asarray(x)) for x in np.asarray(rms).ravel()],
            "vp_change_max_abs": float(np.max(np.abs(
                np.asarray(fwi_inv["vp"], float) - np.asarray(m0["vp"], float)))),
            "vp_min": float(np.min(fwi_inv["vp"])), "vp_max": float(np.max(fwi_inv["vp"])),
            "device": {"name": fwi.queue.device.name,
                       "platform": fwi.queue.device.platform.name},
        }
        print("native compatible inversion OK", report["native_inversion"], flush=True)
    except Exception:
        report["native_inversion"] = {"status": "failed",
                                       "traceback": traceback.format_exc(),
                                       "seconds": perf_counter() - t0}
        print("native compatible inversion FAILED", flush=True)
    (out / "native_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out / "native_report.json", flush=True)


if __name__ == "__main__":
    main()
