#!/usr/bin/env python3
"""P0: pre-optimization (commit 1434a16) vs current OpenCL kernels, identical inputs.

Driver mode extracts `src/PyFWI` at 1434a16 with `git archive`, runs the same
worker script twice in subprocesses (old / new package on PYTHONPATH), and
compares shot gathers, objective and gradient.  Worker mode is internal.

Cases: Layered (100x100, acq_type=2, 7 shots), Marmousi (96x227, acq_type=2,
7 shots) and Layered surface-only (acq_type=1, 7 shots).
"""
import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
OLD_COMMIT = "1434a16"


def run_worker(out_path, device):
    """Worker: compute data + objective + gradient with the PyFWI on PYTHONPATH."""
    os.environ["PYOPENCL_CTX"] = device
    sys.path.insert(0, str(MON))
    from scipy import fft
    from scipy.signal import butter, sosfreqz
    from PyFWI import acquisition
    from PyFWI.wave_propagation import WavePropagator
    from case import DT, layered_models, load_models, pcs_to_dv

    def lowpass(data, cutoff, dt):
        nt = data.shape[0]
        nfft = fft.next_fast_len(nt + 512)
        sos = butter(3, cutoff, fs=1 / dt, output="sos")
        angular = 2 * np.pi * fft.rfftfreq(nfft)
        _, response = sosfreqz(sos, worN=angular)
        gain = (abs(response) ** 2).astype(np.float32)[:, None]
        spec = fft.rfft(np.asarray(data, np.float32), n=nfft, axis=0)
        return fft.irfft(spec * gain, n=nfft, axis=0)[:nt]

    def build_case(shape, dh, ns, acq_type, t, fdom, elastic):
        parameters = {"dh": dh, "dt": DT, "t": t, "fdom": fdom, "sdo": 4, "npml": 20,
                      "pmlR": 1e-5, "pml_dir": 2, "rec_dis": dh, "acq_type": acq_type,
                      "seimogram_shape": "2d", "energy_balancing": False}
        src, rec, nrs, nrw = acquisition.acq_parameters(
            ns, dh, dh * shape[1], dh * shape[0], dh, 4, acq_type=acq_type)
        src[:, 0] = np.rint(src[:, 0] / dh) * dh
        rec[nrw:nrw + nrs, 1] -= 2 * dh
        source = acquisition.Source(np.asarray(src, np.float32), dh, DT)
        source.Ricker(fdom)
        wave = WavePropagator(parameters, source, rec, shape, components=0,
                              chpr=10, n_well_rec=nrw)
        return wave, src, rec, nrs, nrw

    pcs_l, elastic_l, _ = layered_models()
    pcs_m, elastic_m, _ = load_models("pcs")
    out = {}

    for name, shape, dh, t, fdom, acq_type, elastic in (
            ("layered", pcs_l[0]["phi"].shape, 10.0, 0.8, 30.0, 2, elastic_l),
            ("surface", pcs_l[0]["phi"].shape, 10.0, 0.8, 30.0, 1, elastic_l),
            ("marmousi", pcs_m[0]["phi"].shape, 5.0, 0.55, 30.0, 2, elastic_m)):
        wave, src, rec, nrs, nrw = build_case(shape, dh, 7, acq_type, t, fdom, elastic)
        m_bl = {k: np.ascontiguousarray(v, np.float32) for k, v in elastic[0].items()}
        m_ml = {k: np.ascontiguousarray(v, np.float32) for k, v in elastic[1].items()}
        d_bl = wave.forward_modeling(m_bl)["taux"]
        d_ml = wave.forward_modeling(m_ml)["taux"]
        resid = lowpass(d_ml - d_bl, 10.0, DT)
        adj = np.ascontiguousarray(0.5 * resid, np.float32)
        grad = wave.gradient({"taux": adj, "tauz": adj})
        kw = {"nr": wave.nr, "nr_surface": nrs, "nr_well": nrw,
              "data_bl": d_bl, "data_ml": d_ml}
        for k in ("vp", "vs", "rho"):
            kw[f"grad_{k}"] = np.asarray(grad[k], np.float32)
        out[name] = kw
        print(name, "done", flush=True)
    np.savez(out_path, **{f"{case}__{k}": v for case, kw in out.items()
                          for k, v in kw.items()})


def compare_arrays(a, b):
    denom = max(float(np.linalg.norm(a)), 1e-30)
    return {"rel_l2": float(np.linalg.norm(a - b) / denom),
            "max_abs": float(np.abs(a - b).max())}


def undo_old_flip(old, nr, nr_well, ns):
    """Old kernels returned the left-well block reversed; flip it back for comparison."""
    arr = old.reshape(old.shape[0], ns, nr).copy()
    arr[:, :, :nr_well] = arr[:, :, :nr_well][:, :, ::-1]
    return arr.reshape(old.shape[0], ns * nr)


def driver(out_dir, device):
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="oldpkg_") as tmp:
        tar_path = Path(tmp) / "old.tar"
        subprocess.run(f"git archive {OLD_COMMIT} src/PyFWI > {tar_path}", shell=True,
                       cwd=REPO, check=True)
        with tarfile.open(tar_path) as tf:
            tf.extractall(tmp)
        old_root = Path(tmp) / "src"
        new_root = REPO / "src"
        results = {}
        for tag, root in (("new", new_root), ("old", old_root)):
            out_npz = out_dir / f"kernel_{tag}.npz"
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{root}:{MON}"
            env["MPLBACKEND"] = "Agg"
            env["OMP_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker",
                            "--out", str(out_npz), "--device", device],
                           env=env, check=True)
            results[tag] = dict(np.load(out_npz))

        report = {"old_commit": OLD_COMMIT, "device": device, "cases": {}}
        for case in ("layered", "surface", "marmousi"):
            new = {k.split("__", 1)[1]: v for k, v in results["new"].items() if k.startswith(case + "__")}
            old = {k.split("__", 1)[1]: v for k, v in results["old"].items() if k.startswith(case + "__")}
            nr = int(new["nr"]); nrs = int(new["nr_surface"]); nrw = int(new["nr_well"])
            entry = {}
            for key in ("data_bl", "data_ml"):
                entry[f"{key}_direct"] = compare_arrays(new[key], old[key])
                if nrs and nrw:
                    entry[f"{key}_after_undo_left_flip"] = compare_arrays(
                        new[key], undo_old_flip(old[key], nr, nrw, 7))
            entry["objective_rel_diff"] = float(abs(
                np.linalg.norm(new["data_ml"] - new["data_bl"]) -
                np.linalg.norm(old["data_ml"] - old["data_bl"])) /
                max(np.linalg.norm(new["data_ml"] - new["data_bl"]), 1e-30))
            for key in ("vp", "vs", "rho"):
                entry[f"grad_{key}"] = compare_arrays(new[f"grad_{key}"], old[f"grad_{key}"])
            report["cases"][case] = entry
            print(case, json.dumps(entry, indent=None)[:400], flush=True)
        (out_dir / "kernel_compare.json").write_text(json.dumps(report, indent=2))
    print("Wrote", out_dir, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE.parent / "results_round2" / "p0")
    ap.add_argument("--device", default="0:1")
    args = ap.parse_args()
    if args.worker:
        run_worker(args.out, args.device)
    else:
        driver(args.out, args.device)


if __name__ == "__main__":
    main()
