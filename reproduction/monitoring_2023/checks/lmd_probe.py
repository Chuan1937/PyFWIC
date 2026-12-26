#!/usr/bin/env python3
"""P0 support: FD vs adjoint gradient in (lambda, mu, rho) parameterisation.

The PyFWI package is taken from $PYFWI_SRC (default: repo src).  This is the
minimal probe used to localise the gradient mismatch found by
`gradient_check.py`: same single-shot 10 Hz Layered model, box-shaped
directions in three regions (core / top near-surface / outer border rows),
reported for lambda, mu and rho.  Run with different PYFWI_SRC values to get
"before fix" vs "after fix" evidence.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
SRC = os.environ.get("PYFWI_SRC", str(REPO / "src"))
sys.path.insert(0, SRC)
sys.path.insert(0, str(MON))

os.environ.setdefault("PYOPENCL_CTX", "0:1")

from scipy import fft  # noqa: E402
from scipy.signal import butter, sosfreqz  # noqa: E402
import PyFWI  # noqa: E402
from PyFWI import acquisition  # noqa: E402
from PyFWI.wave_propagation import WavePropagator  # noqa: E402
from case import DT, layered_models, pcs_to_dv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    print("pkg:", PyFWI.__file__, flush=True)
    pcs, _, initial_pcs = layered_models()
    shape = pcs[0]["phi"].shape
    dh = 10.0
    params = {"dh": dh, "dt": DT, "t": 0.8, "fdom": 30.0, "sdo": 4, "npml": 20,
              "pmlR": 1e-5, "pml_dir": 2, "rec_dis": dh, "acq_type": 2,
              "seimogram_shape": "2d", "energy_balancing": False}
    src, rec, nrs, nrw = acquisition.acq_parameters(1, dh, dh * shape[1], dh * shape[0],
                                                    dh, 4, acq_type=2)
    src[:, 0] = np.rint(src[:, 0] / dh) * dh
    rec[nrw:nrw + nrs, 1] -= 2 * dh
    source = acquisition.Source(src, dh, DT)
    source.Ricker(30.0)
    chpr = int(os.environ.get("MONITOR_CHPR", "100"))
    wave = WavePropagator(params, source, rec, shape, components=0, chpr=chpr, n_well_rec=nrw)
    model = {k: np.ascontiguousarray(v, np.float32) for k, v in pcs_to_dv(initial_pcs).items()}
    truth = {k: np.ascontiguousarray(v, np.float32) for k, v in pcs_to_dv(pcs[0]).items()}
    obs = wave.forward_modeling(truth)["taux"]
    nt = obs.shape[0]
    nfft = fft.next_fast_len(nt + 512)
    sos = butter(3, 10.0, fs=1 / DT, output="sos")
    _, resp = sosfreqz(sos, worN=2 * np.pi * fft.rfftfreq(nfft))
    gain = (abs(resp) ** 2).astype(np.float32)[:, None]
    lp = lambda x: fft.irfft(fft.rfft(np.asarray(x, np.float32), n=nfft, axis=0) * gain,
                             n=nfft, axis=0)[:nt]
    weight = 1.0 / float(np.linalg.norm(lp(obs).astype(np.float64)) ** 2)

    def loss(m, want_grad=True):
        typed = {k: np.ascontiguousarray(m[k], np.float32) for k in ("vp", "vs", "rho")}
        d = wave.forward_modeling(typed)["taux"]
        r = lp(d - obs)
        val = weight * 0.5 * float((r.astype(np.float64) ** 2).sum())
        if not want_grad:
            return val, None
        adj = np.ascontiguousarray(lp(r) * (0.5 * weight))
        return val, wave.gradient({"taux": adj, "tauz": adj}, parameterization="lmd")

    L0, gl = loss(model)
    print("L0", L0, flush=True)
    rng = np.random.default_rng(3)
    rho, vp, vs = model["rho"], model["vp"], model["vs"]
    A = 3e7  # delta(lambda), delta(mu) in Pa
    boxes = {"core": (slice(30, 60), slice(30, 60)),
             "top": (slice(2, 20), slice(30, 70)),
             "border": (slice(0, 2), slice(20, 80))}
    rows = []
    for target, amp in (("lam", A), ("mu", A), ("rho", 1.0)):
        for bname, box in boxes.items():
            wb = rng.standard_normal((box[0].stop - box[0].start,
                                      box[1].stop - box[1].start)).astype(np.float32)
            dfull = np.zeros(shape, np.float32)
            dfull[box] = amp * wb
            if target == "lam":
                d = {"vp": dfull / (2 * rho * vp), "vs": np.zeros(shape, np.float32),
                     "rho": np.zeros(shape, np.float32)}
                gf = gl["lam"]
            elif target == "mu":
                d = {"vp": dfull / (rho * vp), "vs": dfull / (2 * rho * vs),
                     "rho": np.zeros(shape, np.float32)}
                gf = gl["mu"]
            else:
                d = {"vp": (-dfull * vp / (2 * rho)).astype(np.float32),
                     "vs": (-dfull * vs / (2 * rho)).astype(np.float32),
                     "rho": dfull}
                gf = gl["rho"]
            gv = float(np.sum(gf.astype(np.float64) * dfull.astype(np.float64)))
            Lp, _ = loss({k: model[k] + d[k] for k in model}, False)
            Lm, _ = loss({k: model[k] - d[k] for k in model}, False)
            fd = (Lp - Lm) / 2.0
            rel = abs(fd - gv) / max(abs(fd), abs(gv), 1e-30)
            rows.append([target, bname, fd, gv, rel])
            print(f"  {target:4s} {bname:6s} fd={fd:+.4e} g.v={gv:+.4e} rel={rel:.3f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["parameter", "box", "fd", "grad_dot", "rel_error"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
