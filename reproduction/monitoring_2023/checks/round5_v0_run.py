#!/usr/bin/env python3
"""V0: archived SoftwareX PyFWI 0.1.9 as-is (original backend + original FWI).

Run inside the isolated venv with PYTHONPATH pointing to the extracted
commit 4e0e7270451728a0928284d744f4ebb07022332e.  PCS uses the archive's own
rock_physics.pcs2dv_gassmann (0.75) and grad_switcher gradient (4/3), and the
archive OpenCL kernels (including Grad DzpVx reading vz).  Observations are the
same fixed 30 Hz observations used for V1/V2.
"""
import argparse
import csv
import json
import sys
import traceback
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from scipy.optimize.optimize import MemoizeJac

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(MON))
sys.path.insert(0, str(HERE))

import PyFWI  # noqa: E402
from PyFWI import acquisition  # noqa: E402
from PyFWI import fwi_tools as tools  # noqa: E402
from PyFWI import grad_switcher as gs  # noqa: E402
from PyFWI import rock_physics as rp  # noqa: E402
from PyFWI.fwi import FWI  # noqa: E402
from case import (DT, FDOM, PCS_KEYS, PCS_SCALE, layered_models,  # noqa: E402
                  save_arrays, save_json)

DH = 10.0
NS = 7
CUTOFFS = [10.0, 20.0, 25.0, 35.0, 40.0, 55.0]
ROCK_PROPERTIES = {
    "k_q": 37.0e9, "k_c": 21.0e9, "k_w": 2.25e9, "k_h": 0.04e9,
    "mu_q": 44.0e9, "mu_c": 10.0e9,
    "rho_q": 2650.0, "rho_c": 2550.0, "rho_w": 1000.0, "rho_h": 100.0,
    "cs": 20.0,
}


class MeteredFWI(FWI):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.eval_losses = []
        self.last_lbfgs_info = []

    def fprime(self, m0, freq):
        rms, grad = super().fprime(m0, freq)
        self.eval_losses.append(float(np.asarray(rms).reshape(-1)[0]))
        return rms, grad

    def lbfgs(self, m0, ITER, freq, n_params=1, k0=1, k_end=2):
        n_element = self.nz * self.nx
        mtotal = np.copy(m0)
        rms_hist = []
        fun = MemoizeJac(self.fprime_single)
        jac = fun.derivative
        self.last_lbfgs_info = []
        for k in np.arange(k0, k_end, n_params):
            m_1 = mtotal[:k * n_element]
            m_opt = mtotal[k * n_element: (k + n_params) * n_element]
            m1 = mtotal[(k + n_params) * n_element:]
            m_opt, hist, info = fmin_l_bfgs_b(
                fun, m_opt, jac, args=[m_1, m1, freq], m=10, factr=1e7,
                pgtol=1e-8, iprint=99, bounds=None, maxfun=15000, maxiter=ITER,
                disp=None, callback=None, maxls=10)
            rms_hist.append(hist)
            self.last_lbfgs_info.append(info)
            mtotal = np.hstack((m_1, m_opt, m1))
        return mtotal, rms_hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="p5_V0_archive")
    ap.add_argument("--obs-cache-file", type=Path, required=True)
    ap.add_argument("--obs-cache-key", default="")
    ap.add_argument("--device", default="1:0")
    ap.add_argument("--fn", type=float, default=1000.0)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--bands", type=int, default=6)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run.json").exists():
        raise SystemExit("output dir already has run.json")
    stage_dir = out / "pcs_staged"
    stage_dir.mkdir(parents=True, exist_ok=True)
    pcs, _, uniform_pcs = layered_models()
    truth_pcs = {k: np.asarray(pcs[0][k], dtype=np.float64) for k in PCS_KEYS}
    start_model = {k: np.asarray(uniform_pcs[k], dtype=np.float64).copy() for k in PCS_KEYS}
    shape = truth_pcs["phi"].shape
    with np.load(args.obs_cache_file) as z:
        obs = np.asarray(z["pressure_bl"], dtype=np.float32)
    parameters = {"dh": DH, "dt": DT, "t": 0.8, "fdom": 30.0, "sdo": 4,
                  "npml": 20, "pmlR": 1e-5, "pml_dir": 2, "rec_dis": DH,
                  "acq_type": 2, "seimogram_shape": "2d",
                  "energy_balancing": False, "platform": 1, "device": 0,
                  "fn": float(args.fn), "sd": 1.0}
    sources, receivers, nr_surface, nr_well = acquisition.acq_parameters(
        NS, DH, DH * shape[1], DH * shape[0], DH, parameters["sdo"], acq_type=2)
    sources[:, 0] = np.rint(sources[:, 0] / DH) * DH
    receivers[nr_well:nr_well + nr_surface, 1] -= 2 * DH
    source = acquisition.Source(sources, DH, DT)
    source.Ricker(FDOM)
    props = ROCK_PROPERTIES

    def model_to_dv(model, adapter_args):
        return {k: np.asarray(v, dtype=np.float32)
                for k, v in rp.pcs2dv_gassmann(model, props, "VRH").items()}

    def grad_from_dv(grad_dv, adapter_args, pcs_model):
        return gs.grad_dv2pcs_gassmann(grad_dv, props, pcs_model, "VRH")

    param_functions = {
        "dict2vec": tools.pcs_dict2vec,
        "vec2dict": tools.vec2pcs_dict,
        "model_to_dv": model_to_dv,
        "grad_from_dv": grad_from_dv,
        "args": [],
    }
    d_obs_dict = {"taux": obs, "tauz": obs}
    commit = __import__("subprocess").run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
        text=True).stdout.strip()
    t0 = perf_counter()
    try:
        fwi_obj = MeteredFWI(
            d_obs_dict, parameters, source, receivers, shape,
            components=0, chpr=100, n_well_rec=nr_well,
            param_functions=param_functions)
    except Exception:
        log = traceback.format_exc()
        (out / "failure_init.log").write_text(log, encoding="utf-8")
        print(log, flush=True)
        raise
    queue = fwi_obj.queue
    device_info = {"arg": args.device, "name": queue.device.name,
                   "platform": queue.device.platform.name,
                   "driver": str(getattr(queue.device, "driver_version", "")),
                   "memory_bytes": int(queue.device.global_mem_size)}
    config = {
        "mode": "V0_archive_as_is", "label": args.label,
        "frequencies_Hz": CUTOFFS[: args.bands], "fdom_Hz": [30.0] * args.bands,
        "duration_s": 0.8, "iterations_per_band": int(args.iterations),
        "vp_mu_coeff_forward": 0.75, "vp_mu_coeff_gradient": 4.0 / 3.0,
        "kernel_note": "archive elastic.cl Grad DzpVx reads vz; archive backend as-is",
        "fn": float(args.fn), "residual_norm_sd": 1.0,
        "bounds": None, "regularization": None, "variable_transform": None,
        "gradient_scaling": "raw PCS coordinates; grad_coeff=[1,1,1]",
        "stopping": "scipy fmin_l_bfgs_b maxiter=ITER/maxfun=15000/factr=1e7/pgtol=1e-8/maxls=10",
        "rock_properties_SI": props,
        "observation_cache_file": str(args.obs_cache_file),
        "observation_cache_key": args.obs_cache_key,
        "shape_zx": list(shape), "sources_xz_m": sources.tolist(),
        "initial": "uniform_M0", "parameters": parameters,
    }
    save_json(out / "run.json", {
        "commit": commit, "import_paths": {
            "PyFWI": PyFWI.__file__, "fwi": sys.modules["PyFWI.fwi"].__file__,
            "wave_propagation": sys.modules["PyFWI.wave_propagation"].__file__,
            "rock_physics": sys.modules["PyFWI.rock_physics"].__file__,
            "grad_switcher": sys.modules["PyFWI.grad_switcher"].__file__,
        },
        "python_prefix": sys.prefix, "config": config, "device": device_info,
        "versions": {"python": sys.version, "numpy": np.__version__,
                     "scipy": __import__("scipy").__version__},
    })
    save_arrays(out / "models.npz", **{
        f"{prefix}_{key}": values
        for prefix, model in zip(("pcs_bl", "dv_bl", "start_pcs", "uniform_pcs"),
                                 (truth_pcs, __import__("case").pcs_to_dv(truth_pcs),
                                  start_model, uniform_pcs))
        for key, values in model.items()
    })
    current_model = {k: v.copy() for k, v in start_model.items()}
    bands = []
    failed = False
    history_path = out / "history.csv"
    for bi, cutoff in enumerate(CUTOFFS[: args.bands], 1):
        band_started = perf_counter()
        band_start_model = {k: v.copy() for k, v in current_model.items()}
        fwi_obj.eval_losses = []
        fwi_obj.last_lbfgs_info = []
        error = None
        status_code = None
        message = ""
        try:
            result_model, rms_hist = fwi_obj(
                band_start_model, method="lbfgs", freqs=[cutoff],
                iter=[args.iterations], n_params=3, k_0=1, k_end=4)
            new_model = {k: np.asarray(result_model[k], dtype=np.float64) for k in PCS_KEYS}
            if not all(np.isfinite(v).all() for v in new_model.values()):
                raise FloatingPointError("non-finite model returned by archive FWI")
            info = fwi_obj.last_lbfgs_info[0] if fwi_obj.last_lbfgs_info else {}
            status_code = int(info.get("status", -1))
            message = str(info.get("task", info.get("message", "")))
        except Exception:
            error = traceback.format_exc()
            new_model = {k: v.copy() for k, v in band_start_model.items()}
            status_code = 99
            message = error.splitlines()[-1][:300]
            failed = True
        losses = list(fwi_obj.eval_losses)
        nfev = len(losses)
        update_l2 = float(np.linalg.norm(np.concatenate([
            ((new_model[k] - band_start_model[k]) / PCS_SCALE[PCS_KEYS.index(k)]).ravel()
            for k in PCS_KEYS])))
        stage_entry = {
            "band": bi, "cutoff_Hz": float(cutoff), "fdom_Hz": 30.0,
            "duration_s": 0.8, "stage": 1, "active": ",".join(PCS_KEYS),
            "maxiter": int(args.iterations),
            "iterations_nit": int(fwi_obj.last_lbfgs_info[0].get("nit", -1))
            if fwi_obj.last_lbfgs_info else None,
            "evaluations_nfev": nfev, "evaluations_logged": nfev,
            "diagnostic_evaluations": 0, "total_evaluations_actual": nfev,
            "status": status_code,
            "stop_reason": ("max_iterations" if status_code == 1 else
                            "convergence" if status_code == 0 else
                            "abnormal_or_failed"),
            "message": message,
            "objective_initial": float(losses[0]) if losses else None,
            "objective_final": float(losses[-1]) if losses else None,
            "data_final": float(losses[-1]) if losses else None,
            "penalty_final": 0.0,
            "unified_objective_end": None, "unified_data_end": None,
            "unified_penalty_end": None,
            "seconds": float(perf_counter() - band_started),
            "update_l2": update_l2, "error": error,
        }
        bands.append({"band": bi, "cutoff_Hz": float(cutoff),
                      "band_seconds": float(perf_counter() - band_started),
                      "stages": [stage_entry]})
        save_arrays(stage_dir / f"band_{bi:02d}_stage_01.npz", **{
            **{f"bl_{k}": new_model[k] for k in PCS_KEYS},
            "cutoff": np.array(float(cutoff)), "band": np.array(bi), "stage": np.array(1),
            "iterations": np.array(int(stage_entry["iterations_nit"] or -1)),
            "evaluations": np.array(nfev), "status": np.array(status_code),
            "objective_final": np.array(float(losses[-1]) if losses else np.nan),
            "update_l2": np.array(update_l2),
        })
        save_arrays(stage_dir / f"band_{bi:02d}.npz", **{
            **{f"bl_{k}": new_model[k] for k in PCS_KEYS},
            "cutoff": np.array(float(cutoff)), "band": np.array(bi)})
        with history_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if bi == 1:
                w.writerow(("band", "cutoff_Hz", "evaluation", "original_cost", "seconds"))
            for idx, loss in enumerate(losses):
                w.writerow((bi, cutoff, idx + 1, loss))
        print(f"{args.label} band {bi} cutoff={cutoff:g} nfev={nfev} "
              f"status={status_code} update={update_l2:.3e} "
              f"{stage_entry['seconds']:.1f}s", flush=True)
        current_model = new_model
        save_arrays(stage_dir / "final.npz",
                    **{f"bl_{k}": current_model[k] for k in PCS_KEYS})
        summary = {
            "label": args.label, "commit": commit, "config_hash": None,
            "device": device_info, "bands": bands, "source_audits": [],
            "total_iterations": int(sum(
                (b["stages"][0]["iterations_nit"] or 0) for b in bands)),
            "total_evaluations_nfev": int(sum(
                b["stages"][0]["evaluations_nfev"] for b in bands)),
            "total_evaluations_logged": int(sum(
                b["stages"][0]["evaluations_logged"] for b in bands)),
            "total_diagnostic_evaluations": 0,
            "total_evaluations_actual": int(sum(
                b["stages"][0]["total_evaluations_actual"] for b in bands)),
            "total_stage_seconds": float(sum(
                b["stages"][0]["seconds"] for b in bands)),
            "elapsed_s": float(perf_counter() - t0),
            "failed": failed,
        }
        save_json(out / "summary.json", summary)
        if error:
            (out / f"failure_band_{bi:02d}.log").write_text(error, encoding="utf-8")
            break
    print("V0 finished failed=", failed, "elapsed", perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
