#!/usr/bin/env python3
"""P0-1 support: multi-step central-difference gradient check in y-space and
physical-parameter box directions (phi / Vp / local rho focus).

Uses the same single-shot 10 Hz Layered case and data objective as
`gradient_check.py` (chpr=100).  Reports FD, adjoint directional derivative,
sign, relative & absolute errors, stable step-size interval, and lists
near-zero directions separately.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(MON))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import fft  # noqa: E402
from scipy.signal import butter, sosfreqz  # noqa: E402

from PyFWI import acquisition  # noqa: E402
from PyFWI.wave_propagation import WavePropagator  # noqa: E402

from case import (DT, DV_KEYS, DV_LIMITS, DV_SCALE, PCS_KEYS, PCS_LIMITS,  # noqa: E402
                  PCS_SCALE, layered_models, pcs_to_dv)

XI, BETA = 0.1, 1.0
WEIGHTS = (1.0, XI, BETA)


class Case:
    def __init__(self, device):
        os.environ["PYOPENCL_CTX"] = device
        pcs, _, initial_pcs = layered_models()
        shape = pcs[0]["phi"].shape
        dh = 10.0
        parameters = {"dh": dh, "dt": DT, "t": 0.8, "fdom": 30.0, "sdo": 4,
                      "npml": 20, "pmlR": 1e-5, "pml_dir": 2, "rec_dis": dh,
                      "acq_type": 2, "seimogram_shape": "2d",
                      "energy_balancing": False}
        sources, receivers, nr_surface, nr_well = acquisition.acq_parameters(
            1, dh, dh * shape[1], dh * shape[0], dh, 4, acq_type=2)
        sources[:, 0] = np.rint(sources[:, 0] / dh) * dh
        receivers[nr_well:nr_well + nr_surface, 1] -= 2 * dh
        source = acquisition.Source(sources, dh, DT)
        source.Ricker(parameters["fdom"])
        self.wave = WavePropagator(parameters, source, receivers, shape, components=0,
                                   chpr=100, n_well_rec=nr_well)
        self.shape = shape
        self.obs = self.wave.forward_modeling(
            {k: np.ascontiguousarray(v, np.float32) for k, v in pcs_to_dv(pcs[0]).items()})["taux"]
        nt = self.obs.shape[0]
        self.nfft = fft.next_fast_len(nt + 512)
        sos = butter(3, 10.0, fs=1 / DT, output="sos")
        _, response = sosfreqz(sos, worN=2 * np.pi * fft.rfftfreq(self.nfft))
        self.gain = (abs(response) ** 2).astype(np.float32)[:, None]
        self.nt = nt
        self.weight = 1.0 / float(np.linalg.norm(self.lowpass(self.obs).astype(np.float64)) ** 2)
        self.initial_dv = {k: np.ascontiguousarray(v, np.float32)
                           for k, v in pcs_to_dv(initial_pcs).items()}
        self.initial_pcs = {k: np.asarray(v, np.float64) for k, v in initial_pcs.items()}
        self.base_loss = self.loss_dv(self.initial_dv)
        self.g_dv = self.gradient_dv(self.initial_dv)
        self.g_pcs = pcs_to_dv(self.initial_pcs, self.g_dv)

    def lowpass(self, data):
        spec = fft.rfft(np.asarray(data, np.float32), n=self.nfft, axis=0)
        return fft.irfft(spec * self.gain, n=self.nfft, axis=0)[:self.nt]

    def loss_dv(self, model):
        typed = {k: np.ascontiguousarray(model[k], np.float32) for k in DV_KEYS}
        residual = self.lowpass(self.wave.forward_modeling(typed)["taux"] - self.obs)
        return self.weight * 0.5 * float((residual.astype(np.float64) ** 2).sum())

    def loss_pcs(self, model):
        return self.loss_dv({k: np.asarray(v, np.float32) for k, v in pcs_to_dv(model).items()})

    def gradient_dv(self, model):
        typed = {k: np.ascontiguousarray(model[k], np.float32) for k in DV_KEYS}
        calc = self.wave.forward_modeling(typed)["taux"]
        residual = self.lowpass(calc - self.obs)
        adj = np.ascontiguousarray(self.lowpass(residual) * (0.5 * self.weight), np.float32)
        return self.wave.gradient({"taux": adj, "tauz": adj})


def ydirs(selected, shape, seed=20231223):
    keys = list(selected)
    size = int(np.prod(shape))
    rng = np.random.default_rng(seed)
    dirs = {}
    for k, key in enumerate(keys):
        v = np.zeros((len(keys), size))
        v[k, :] = rng.standard_normal(size)
        dirs[key] = (v / np.linalg.norm(v)).ravel()
    v = rng.standard_normal((len(keys), size))
    dirs["random_all"] = (v / np.linalg.norm(v)).ravel()
    return dirs


def summarize_curve(rows, grad_norm, gv):
    best = min(rows, key=lambda r: r["rel_error"])
    stable = [r["h"] for r in rows if r["in_bounds"] and r["rel_error"] <= 0.05]
    near_zero = max([abs(gv)] + [abs(r["fd"]) for r in rows if r["in_bounds"]]) < 1e-4 * max(grad_norm, 1e-30)
    return {"grad_dot_v": float(gv), "gradient_norm": float(grad_norm),
            "best_h": best["h"], "best_fd": best["fd"], "best_rel_error": best["rel_error"],
            "best_abs_error": best["abs_error"], "best_sign_agree": best["sign_agree"],
            "stable_h_range": [min(stable), max(stable)] if stable else [],
            "near_zero": bool(near_zero), "curve": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE.parent / "results_round2" / "p0")
    ap.add_argument("--device", default="0:1")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    case = Case(args.device)
    shape = case.shape
    rows = []
    summary = {"device": args.device, "objective": case.base_loss, "y_space": {},
               "blocks": {}, "near_zero": []}

    def add_row(setting, parameter, region, h, fd, gv, rel, abs_err, sign, inb):
        rows.append([setting, parameter, region, h, float(fd), float(gv), float(rel),
                     float(abs_err), int(sign), int(inb)])

    def is_in_bounds_dv(param, dp, sign):
        lo, hi = dict(zip(DV_KEYS, DV_LIMITS))[param]
        vals = case.initial_dv[param] + sign * dp
        return bool(vals.min() >= lo and vals.max() <= hi)

    def is_in_bounds_pcs(param, dp, sign):
        lo, hi = dict(zip(PCS_KEYS, PCS_LIMITS))[param]
        vals = case.initial_pcs[param] + sign * dp
        return bool(vals.min() >= lo and vals.max() <= hi)

    # ---- A. full-domain y-space directions (same seed as gradient_check) ----
    hs_y = (0.1, 0.03, 0.01, 0.003, 0.001)
    for label, selected, scale, keys_all, g in (
            ("dv", DV_KEYS, DV_SCALE, DV_KEYS, case.g_dv),
            ("pcs", PCS_KEYS, PCS_SCALE, PCS_KEYS, case.g_pcs)):
        size = int(np.prod(shape))
        coeff = dict(zip(keys_all, scale))
        diag = {k: float(np.sqrt(WEIGHTS[keys_all.index(k)])) for k in selected}
        grad_norm = float(np.linalg.norm(np.concatenate(
            [(g[k].astype(np.float64) * coeff[k] * diag[k]).ravel() for k in selected])))
        for dname, v in ydirs(selected, shape).items():
            vblk = v.reshape(len(selected), size)
            gv = sum(float(np.dot((g[k].astype(np.float64) * coeff[k] * diag[k]).ravel(), vblk[i]))
                     for i, k in enumerate(selected))
            curve = []
            for h in hs_y:
                dp = {k: (h * vblk[i]).reshape(shape) * diag[k] * coeff[k]
                      for i, k in enumerate(selected)}
                if label == "dv":
                    inb = all(is_in_bounds_dv(k, dp[k], 1) and is_in_bounds_dv(k, dp[k], -1)
                              for k in selected)
                    lp = case.loss_dv({**case.initial_dv,
                                       **{k: case.initial_dv[k] + np.asarray(dp[k], np.float32)
                                          for k in selected}})
                    lm = case.loss_dv({**case.initial_dv,
                                       **{k: case.initial_dv[k] - np.asarray(dp[k], np.float32)
                                          for k in selected}})
                else:
                    inb = all(is_in_bounds_pcs(k, dp[k], 1) and is_in_bounds_pcs(k, dp[k], -1)
                              for k in selected)
                    mp = {**case.initial_pcs, **{k: case.initial_pcs[k] + dp[k] for k in selected}}
                    mm = {**case.initial_pcs, **{k: case.initial_pcs[k] - dp[k] for k in selected}}
                    lp, lm = case.loss_pcs(mp), case.loss_pcs(mm)
                fd = (lp - lm) / (2 * h)
                abs_err = abs(fd - gv)
                rel = abs_err / max(abs(fd), abs(gv), 1e-30)
                sign = int(np.sign(fd) == np.sign(gv))
                add_row(f"y_{label}", dname, "full", h, fd, gv, rel, abs_err, sign, inb)
                curve.append({"h": h, "fd": float(fd), "rel_error": float(rel),
                              "abs_error": float(abs_err), "sign_agree": sign,
                              "in_bounds": bool(inb)})
            entry = summarize_curve(curve, grad_norm, gv)
            summary["y_space"][f"{label}/{dname}"] = entry
            if entry["near_zero"]:
                summary["near_zero"].append(f"y_{label}/{dname}")
            print(f"  Y {label}/{dname:10s} gv={gv:+.4e} minrel={entry['best_rel_error']:.4f}"
                  f"@h={entry['best_h']:g} abs={entry['best_abs_error']:.2e} "
                  f"sign={entry['best_sign_agree']} stable={entry['stable_h_range']}"
                  f"{' [near-zero]' if entry['near_zero'] else ''}", flush=True)

    # ---- B. regional directions (gradient-aligned inside each region) ----
    # Using the computed gradient direction restricted to a region gives a
    # non-small directional derivative and checks pattern, sign and scale in
    # core / near-surface / PML-border regions without float32-loss noise.
    regions = {
        "core": (slice(35, 65), slice(35, 65)),
        "mid": (slice(20, 40), slice(30, 70)),
        "deep": (slice(65, 95), slice(30, 70)),
        "top": (slice(2, 15), slice(20, 80)),
        "border_top": (slice(0, 2), slice(20, 80)),
        "border_bottom": (slice(98, 100), slice(20, 80)),
        "border_left": (slice(20, 80), slice(0, 2)),
        "border_right": (slice(20, 80), slice(98, 100)),
    }
    param_scale = {"vp": 2100.0, "vs": 1200.0, "rho": 1935.5,
                   "phi": 0.3, "cc": 0.05, "sw": 0.2}
    rel_hs = (0.06, 0.02, 0.006, 0.002, 0.0006)
    for label, selected, limits, loss_fn, grad, initial in (
            ("dv", DV_KEYS, DV_LIMITS, case.loss_dv, case.g_dv, case.initial_dv),
            ("pcs", PCS_KEYS, PCS_LIMITS, case.loss_pcs, case.g_pcs, case.initial_pcs)):
        for pidx, param in enumerate(selected):
            g_arr = grad[param].astype(np.float64)
            grad_norm = float(np.linalg.norm(g_arr))
            lo, hi = limits[pidx]
            max_gv = 0.0
            entries = {}
            for bname, box in regions.items():
                d = np.zeros(shape, np.float64)
                blk = g_arr[box]
                nblk = float(np.linalg.norm(blk))
                if nblk == 0:
                    continue
                d[box] = blk / nblk
                gv = float(nblk)
                max_gv = max(max_gv, abs(gv))
                curve = []
                for rh in rel_hs:
                    h = rh * param_scale[param]
                    dp = h * d
                    inb = bool((initial[param] + dp).min() >= lo
                               and (initial[param] + dp).max() <= hi
                               and (initial[param] - dp).min() >= lo
                               and (initial[param] - dp).max() <= hi)
                    if label == "dv":
                        mp = {**initial, param: initial[param] + np.asarray(dp, np.float32)}
                        mm = {**initial, param: initial[param] - np.asarray(dp, np.float32)}
                    else:
                        mp = {**initial, param: initial[param] + dp}
                        mm = {**initial, param: initial[param] - dp}
                    lp, lm = loss_fn(mp), loss_fn(mm)
                    fd = (lp - lm) / (2 * h)
                    abs_err = abs(fd - gv)
                    rel = abs_err / max(abs(fd), abs(gv), 1e-30)
                    sign = int(np.sign(fd) == np.sign(gv))
                    add_row(f"region_{label}", param, bname, h, fd, gv, rel, abs_err, sign, inb)
                    curve.append({"h": h, "fd": float(fd), "rel_error": float(rel),
                                  "abs_error": float(abs_err), "sign_agree": sign,
                                  "in_bounds": bool(inb)})
                entries[bname] = (curve, gv)
            for bname, (curve, gv) in entries.items():
                near_zero = bool(abs(gv) < 1e-2 * max(max_gv, 1e-30))
                best = min(curve, key=lambda r: r["rel_error"])
                stable = [r["h"] for r in curve if r["in_bounds"] and r["rel_error"] <= 0.05]
                entry = {"grad_dot_v": gv, "gradient_norm": grad_norm,
                         "best_h": best["h"], "best_fd": best["fd"],
                         "best_rel_error": best["rel_error"],
                         "best_abs_error": best["abs_error"],
                         "best_sign_agree": best["sign_agree"],
                         "stable_h_range": [min(stable), max(stable)] if stable else [],
                         "near_zero": near_zero, "curve": curve}
                summary["blocks"][f"{label}/{param}/{bname}"] = entry
                if near_zero:
                    summary["near_zero"].append(f"region_{label}/{param}/{bname}")
                print(f"  REG {label}/{param:4s}/{bname:13s} gv={gv:+.3e} "
                      f"minrel={entry['best_rel_error']:.4f}@h={entry['best_h']:g} "
                      f"abs={entry['best_abs_error']:.2e} sign={entry['best_sign_agree']} "
                      f"stable={entry['stable_h_range']}"
                      f"{' [near-zero]' if near_zero else ''}", flush=True)

    with (out / "gradient_layers.csv").open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["setting", "parameter", "region", "h", "fd", "grad_dot_v",
                    "rel_error", "abs_error", "sign_agree", "in_bounds"])
        w.writerows(rows)
    (out / "gradient_layers.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # error curves for selected focus directions
    fig, axes = plt.subplots(1, 1, figsize=(8, 5))
    ax = axes
    for key, entry in summary["blocks"].items():
        if entry["near_zero"]:
            continue
        if not any(key.startswith(p) for p in ("dv/vp/", "dv/rho/", "pcs/phi/")):
            continue
        hs = [c["h"] for c in entry["curve"]]
        es = [max(c["rel_error"], 1e-12) for c in entry["curve"]]
        ax.loglog(hs, es, "o-", lw=0.8, ms=3, label=key)
    ax.set_xlabel("step size h")
    ax.set_ylabel("relative error")
    ax.set_title("local box directions: Vp / rho / phi")
    ax.grid(True, which="both", alpha=.3)
    ax.legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(out / "gradient_layers_error.png", dpi=200)
    fig.savefig(out / "gradient_layers_error.pdf")
    plt.close(fig)
    print("near-zero directions:", summary["near_zero"], flush=True)
    print("Wrote", out, flush=True)


if __name__ == "__main__":
    main()
