#!/usr/bin/env python3
"""P0-1: central-difference directional-derivative check of the monitoring objective.

Single-shot 10 Hz Layered case.  The exact objective closure that
`invert.run_stage` builds for L-BFGS-B is used: `invert.minimize` is replaced
by a fake minimizer that runs the finite-difference study while run_stage's
history file is still open (the same patching style as `test_monitor.py`).

Settings (same optimization variable and normalization as production):
  dv_baseline          vp,vs,rho   1 vintage
  dv_simultaneous      vp,vs,rho   2 vintages + coupling
  pcs_baseline         phi,cc,sw   1 vintage
  pcs_sw_simultaneous  sw only     2 vintages + coupling
Each setting is checked twice: data term only, and the total objective with
horizontal Tikhonov regularization and (for two-vintage settings) the temporal
coupling penalty.  Production weights of the selected trial01 calibration
(xi=0.1, beta=1, tikhonov_x=0.01, coupling=0.001) are used.
"""
import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
SRC_ROOT = Path(os.environ.get("PYFWI_SRC", str(REPO / "src")))
sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(MON))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from PyFWI import acquisition  # noqa: E402
from PyFWI.wave_propagation import WavePropagator  # noqa: E402

import invert  # noqa: E402
from case import (DT, DV_KEYS, DV_LIMITS, DV_SCALE, PCS_KEYS, PCS_LIMITS,  # noqa: E402
                  PCS_SCALE, layered_models, pcs_to_dv)
from invert import pressure  # noqa: E402

XI, BETA, TIKHONOV, COUPLING = 0.1, 1.0, 0.01, 1e-3
WEIGHTS = (1.0, XI, BETA)
HS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5)


def build_case(device):
    os.environ["PYOPENCL_CTX"] = device
    pcs, elastic, initial_pcs = layered_models()
    shape = pcs[0]["phi"].shape
    dh = 10.0
    parameters = {
        "dh": dh, "dt": DT, "t": 0.8, "fdom": 30.0, "sdo": 4, "npml": 20,
        "pmlR": 1e-5, "pml_dir": 2, "rec_dis": dh, "acq_type": 2,
        "seimogram_shape": "2d", "energy_balancing": False,
    }
    sources, receivers, nr_surface, nr_well = acquisition.acq_parameters(
        1, dh, dh * shape[1], dh * shape[0], dh, parameters["sdo"], acq_type=2)
    sources[:, 0] = np.rint(sources[:, 0] / dh) * dh
    receivers[nr_well:nr_well + nr_surface, 1] -= 2 * dh
    source = acquisition.Source(sources, dh, DT)
    source.Ricker(parameters["fdom"])
    chpr = int(os.environ.get("MONITOR_CHPR", "100"))
    wave = WavePropagator(parameters, source, receivers, shape, components=0,
                          chpr=chpr, n_well_rec=nr_well)
    observations = [pressure(wave, model) for model in elastic]
    return wave, observations, shape, pcs_to_dv(initial_pcs), initial_pcs


def make_directions(selected, n_vint, size, seed=20231223):
    """Unit-norm directions in the scaled variable y (layout: vintage x selected)."""
    rng = np.random.default_rng(seed)
    keys = list(selected)
    dirs = {}
    for k, key in enumerate(keys):
        v = np.zeros((n_vint, len(keys), size))
        v[:, k, :] = rng.standard_normal(size)
        dirs[key] = (v / np.linalg.norm(v)).ravel()
    v = rng.standard_normal((n_vint, len(keys), size))
    dirs["random_all"] = (v / np.linalg.norm(v)).ravel()
    if n_vint == 2:
        v = np.zeros((2, len(keys), size))
        base = rng.standard_normal((len(keys), size))
        v[0], v[1] = base, -base
        dirs["antiphase"] = (v / np.linalg.norm(v)).ravel()
    return dirs


def unpack_values(y, diagonal, selected, coeff, shape, n_vint):
    x = diagonal * y
    blocks = x.reshape(n_vint, len(selected), *shape)
    return [[blk * coeff[key] for key, blk in zip(selected, group)] for group in blocks]


def within_bounds(y, diagonal, selected, coeff, limits, shape, n_vint):
    lim = dict(zip(selected, limits))
    for group in unpack_values(y, diagonal, selected, coeff, shape, n_vint):
        for key, model in zip(selected, group):
            if model.min() < lim[key][0] or model.max() > lim[key][1]:
                return False
    return True


def run_setting(wave, observations, initial, selected, scale, limits, cutoff,
                coupling, tikhonov_x, shape, n_vint, keys_all, directions, hs,
                rows):
    size = int(np.prod(shape))
    diagonal = np.tile(np.repeat([np.sqrt(WEIGHTS[keys_all.index(k)]) for k in selected],
                                 size), n_vint)
    coeff = dict(zip(keys_all, scale))
    result = {"curves": {}}
    real_minimize = invert.minimize
    tmp = tempfile.mkdtemp(prefix="gradcheck_")

    def fake_minimize(fun, x0, *args, **kwargs):
        x0 = np.array(x0, dtype=np.float64, copy=True)
        result["x0"] = x0
        f0, g0 = fun(x0)
        result["objective"] = float(f0)
        result["gradient_l2"] = float(np.linalg.norm(g0))
        margin = {}
        for key, vals in zip(selected, unpack_values(x0, diagonal, selected, coeff, shape, n_vint)[0]):
            lo, hi = dict(zip(selected, limits))[key]
            margin[key] = [float(vals.min() - lo), float(hi - vals.max())]
        result["bound_margin"] = margin
        grad_norm = float(np.linalg.norm(g0))
        result["curves"] = {}
        for dname, v in directions.items():
            gv = float(g0 @ v)
            curve = []
            for h in hs:
                inb = (within_bounds(x0 + h * v, diagonal, selected, coeff, limits, shape, n_vint)
                       and within_bounds(x0 - h * v, diagonal, selected, coeff, limits, shape, n_vint))
                fp, _ = fun(x0 + h * v)
                fm, _ = fun(x0 - h * v)
                fd = (fp - fm) / (2 * h)
                abs_err = abs(fd - gv)
                rel = abs_err / max(abs(fd), abs(gv), 1e-30)
                sign = int(np.sign(fd) == np.sign(gv))
                curve.append({"h": h, "fd": float(fd), "grad_dot_v": gv,
                              "rel_error": float(rel), "abs_error": float(abs_err),
                              "sign_agree": sign, "in_bounds": bool(inb)})
                rows.append(["", "", dname, h, float(fd), gv, float(rel), float(abs_err),
                             sign, int(inb)])
            best = min(curve, key=lambda c: c["rel_error"])
            stable = [c["h"] for c in curve if c["in_bounds"] and c["rel_error"] <= 0.05]
            near_zero = bool(max(abs(gv), max(abs(c["fd"]) for c in curve if c["in_bounds"]))
                             < 1e-4 * max(grad_norm, 1e-30))
            result["curves"][dname] = {
                "grad_dot_v": gv, "curve": curve,
                "best_h": best["h"], "best_fd": best["fd"],
                "best_rel_error": best["rel_error"], "best_abs_error": best["abs_error"],
                "best_sign_agree": best["sign_agree"],
                "stable_h_range": [min(stable), max(stable)] if stable else [],
                "near_zero": near_zero, "gradient_l2": grad_norm}
        # dummy result so run_stage finishes its cleanup without another objective call
        return SimpleNamespace(x=x0 * (1.0 + 1e-13), nit=1, nfev=1, status=0,
                               fun=float(f0), message="captured")

    invert.minimize = fake_minimize
    try:
        invert.run_stage(wave, observations, initial, selected, scale, limits,
                         [cutoff], 1, coupling, Path(tmp), False,
                         tikhonov_x=tikhonov_x, weights=WEIGHTS)
    finally:
        invert.minimize = real_minimize
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE.parent / "results_round2" / "p0")
    ap.add_argument("--device", default="0:1")
    ap.add_argument("--only", default="", help="comma list of setting names (default all)")
    ap.add_argument("--hs", default="", help="comma list of step sizes (default HS)")
    args = ap.parse_args()
    hs_grid = tuple(float(x) for x in args.hs.split(",")) if args.hs else HS
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    wave, observations, shape, initial_dv, initial_pcs = build_case(args.device)
    device_name = wave.queue.device.name
    print(f"device {args.device}: {device_name}; single shot 10 Hz; shape {shape}; "
          f"nt_ext {wave.nt_ext}", flush=True)

    settings = [
        dict(name="dv_baseline", selected=DV_KEYS, n_vint=1, scale=DV_SCALE,
             limits=DV_LIMITS, initial=initial_dv),
        dict(name="dv_simultaneous", selected=DV_KEYS, n_vint=2, scale=DV_SCALE,
             limits=DV_LIMITS, initial=initial_dv),
        dict(name="pcs_baseline", selected=PCS_KEYS, n_vint=1, scale=PCS_SCALE,
             limits=PCS_LIMITS, initial=initial_pcs),
        dict(name="pcs_sw_simultaneous", selected=("sw",), n_vint=2, scale=PCS_SCALE,
             limits=PCS_LIMITS, initial=initial_pcs),
    ]

    rows = []
    summary = {"device": device_name, "weight_xi_beta": list(WEIGHTS),
               "tikhonov_x": TIKHONOV, "coupling": COUPLING, "hs": list(hs_grid),
               "pkg": str(SRC_ROOT),
               "case": "Layered single shot 10 Hz", "settings": {}}

    only = [x for x in args.only.split(",") if x]
    if only:
        settings = [s for s in settings if s["name"] in only]
    for st in settings:
        name, selected, n_vint = st["name"], tuple(st["selected"]), st["n_vint"]
        keys_all = PCS_KEYS if "sw" in st["initial"] else DV_KEYS
        size = int(np.prod(shape))
        obs = observations[:2] if n_vint == 2 else observations[:1]
        for variant, coupling, tik in (("data", 0.0, 0.0),
                                       ("total", COUPLING if n_vint == 2 else 0.0,
                                        TIKHONOV)):
            dirs = make_directions(selected, n_vint, size)
            rows_before = len(rows)
            res = run_setting(wave, obs, st["initial"], selected, st["scale"],
                              st["limits"], 10.0, coupling, tik, shape, n_vint,
                              keys_all, dirs, hs_grid, rows)
            for r in rows[rows_before:]:
                r[0], r[1] = name, variant
            res.pop("x0", None)
            res["name"], res["variant"] = name, variant
            summary["settings"][f"{name}/{variant}"] = res
            print(f"[{name}/{variant}] J={res['objective']:.6e} |g|={res['gradient_l2']:.3e}", flush=True)
            for dname, d in res["curves"].items():
                tag = " [near-zero]" if d["near_zero"] else ""
                print(f"    {dname:12s} g.v={d['grad_dot_v']:+.3e}  "
                      f"min rel err={d['best_rel_error']:.2e} @h={d['best_h']:g}  "
                      f"abs={d['best_abs_error']:.2e} sign={d['best_sign_agree']}  "
                      f"stable={d['stable_h_range']}{tag}", flush=True)

    with (out / "gradient_check.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "variant", "direction", "h", "fd", "grad_dot_v",
                    "rel_error", "abs_error", "sign_agree", "in_bounds"])
        w.writerows(rows)
    (out / "gradient_check.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    for key, entry in summary["settings"].items():
        name, variant = key.split("/")
        fig, ax = plt.subplots(figsize=(6, 4))
        for dname, d in entry["curves"].items():
            hs = [c["h"] for c in d["curve"]]
            es = [c["rel_error"] for c in d["curve"]]
            ax.loglog(hs, es, "o-", label=dname, lw=1.2, ms=4)
        ax.set_xlabel("step size h (scaled variable y)")
        ax.set_ylabel("|FD - g.v| / max(|FD|, |g.v|)")
        ax.set_title(f"{name} / {variant}")
        ax.grid(True, which="both", alpha=.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"gradient_error_{name}_{variant}.png", dpi=200)
        fig.savefig(out / f"gradient_error_{name}_{variant}.pdf")
        plt.close(fig)
    print("ok", flush=True)


if __name__ == "__main__":
    main()
