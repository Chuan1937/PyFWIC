#!/usr/bin/env python3
"""Round 7 shared utilities for Layered PCS initialization, Vp coefficient and
time-lapse diagnostics.

Truth usage: baseline/monitor PCS are used only to synthesize observations,
for explicitly labelled truth-assisted initial models (smoothed baseline PCS,
linear blend, or fixed true background diagnostic), and for post-hoc metrics.
The hand-set trend and all uniform-M0 runs never read truth layer values.
Every forward, adjoint, observation, evaluation and display path records its
own vp_mu_coeff; the global default in ``case.py`` is not modified.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import (CS, DH, DT, DV_KEYS, FDOM, PCS_KEYS, PCS_LIMITS, PCS_SCALE,  # noqa: E402
                  layered_models, pcs_to_dv, save_arrays)
from invert import Lowpass, pressure  # noqa: E402
from round5_common import (backend_fingerprint, build_wave, gather_diagnostics,  # noqa: E402
                           sha256_arrays, sha256_file, wavelet_diagnostics)
from round5_pcs_chain import chain_check, pcs_to_dv_coeff  # noqa: E402

C_MAIN = 4.0 / 3.0
C_LEGACY = 0.75
COEFF_LABELS = {4.0 / 3.0: "4/3", 0.75: "0.75"}
CUTOFFS_DEFAULT = (10.0, 20.0, 25.0, 35.0, 40.0, 55.0)
NS = 7
NR = 288
N_WELL = 96
N_SURFACE = 96
DEPTH_SLICE = {"top": slice(0, 37), "middle": slice(37, 65), "deep": slice(65, 100)}
LAYER_NAMES = ("top", "middle", "deep")
CENTER_COL = 50
DH_KM = DH * 100.0 / 1000.0  # 1.0 km for 100 cells at 10 m
PX_KM = DH / 1000.0
XX_KM = 0.5 * (DH / 1000.0)  # cell-centre x=0.5 km
# Rows adjacent to the two true interfaces are used only for post-hoc metrics.
INTERFACE_ROWS = np.zeros(100, dtype=bool)
for _c in (37, 65):
    INTERFACE_ROWS[max(0, _c - 2):min(100, _c + 3)] = True


# ---------------------------------------------------------------------------
# JSON / hash / paths
# ---------------------------------------------------------------------------

def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(data), ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def load_json(path, default=None):
    p = Path(path)
    if not p.is_file():
        return {} if default is None else default
    return json.loads(p.read_text(encoding="utf-8"))


def save_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fields is None:
        fields = []
        seen = set()
        for row in rows:
            for k in row:
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def config_hash(config):
    return hashlib.sha256(json.dumps(_jsonable(config), sort_keys=True,
                                     ensure_ascii=False).encode()).hexdigest()


def model_sha(model):
    arr = {}
    for k in PCS_KEYS:
        arr[f"{k}"] = np.ascontiguousarray(np.asarray(model[k], dtype=np.float64))
    return sha256_arrays(**arr)


def coeff_tag(coeff):
    coeff = float(coeff)
    if abs(coeff - C_MAIN) < 1e-9:
        return "43"
    if abs(coeff - C_LEGACY) < 1e-9:
        return "075"
    return ("%g" % coeff).replace(".", "p")


def coeff_label(coeff):
    coeff = float(coeff)
    if abs(coeff - C_MAIN) < 1e-9:
        return "4/3"
    if abs(coeff - C_LEGACY) < 1e-9:
        return "0.75"
    return "%g" % coeff


def parse_float_list(text):
    if isinstance(text, (list, tuple)):
        return [float(x) for x in text]
    return [float(x) for x in str(text).replace(";", ",").split(",") if str(x).strip()]


def parse_shot_list(text):
    if text is None or (isinstance(text, str) and not text.strip()):
        return []
    if isinstance(text, (list, tuple)):
        vals = [int(x) for x in text]
    else:
        vals = [int(x) for x in str(text).replace(";", ",").split(",")
                if str(x).strip() != ""]
    if len(set(vals)) != len(vals) or any(not 0 <= v < NS for v in vals):
        raise ValueError(f"invalid held-out shots {vals}")
    return vals


# ---------------------------------------------------------------------------
# Truth, smoothing and initial models
# ---------------------------------------------------------------------------

def truth_models():
    pcs_list, _, uniform = layered_models()
    baseline = {k: np.asarray(pcs_list[0][k], dtype=np.float64).copy() for k in PCS_KEYS}
    monitor = {k: np.asarray(pcs_list[1][k], dtype=np.float64).copy() for k in PCS_KEYS}
    m0 = {k: np.asarray(uniform[k], dtype=np.float64).copy() for k in PCS_KEYS}
    return baseline, monitor, m0


def clip_pcs(model):
    return {k: np.clip(np.asarray(model[k], dtype=np.float64),
                       PCS_LIMITS[i][0], PCS_LIMITS[i][1])
            for i, k in enumerate(PCS_KEYS)}


def smooth_model_depth(model, sigma, mode="reflect"):
    sigma = float(sigma)
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    if sigma == 0:
        return {k: np.asarray(model[k], dtype=np.float64).copy() for k in PCS_KEYS}
    out = {k: gaussian_filter1d(np.asarray(model[k], dtype=np.float64), sigma,
                                axis=0, mode=mode) for k in PCS_KEYS}
    return clip_pcs(out)


def linear_trend_model(scale=1.0, phicc_only=False, target=(0.18, 0.11, 0.55)):
    """Hand-set linear depth trend from M0 to target; no truth layers read."""
    _, _, m0 = truth_models()
    t = (np.arange(100, dtype=np.float64) / 99.0)[:, None] * np.ones((1, 100))
    out = {}
    for i, k in enumerate(PCS_KEYS):
        base = np.asarray(m0[k], dtype=np.float64)
        tend = base + float(scale) * t * (float(target[i]) - base)
        if phicc_only and k == "sw":
            tend = base.copy()
        out[k] = tend
    return clip_pcs(out)


def shift_model_depth(model, shift):
    """Shift depth rows by integer cells, nearest-edge fill, never wrap."""
    shift = int(shift)
    out = {}
    for k in PCS_KEYS:
        a = np.asarray(model[k], dtype=np.float64)
        b = np.empty_like(a)
        if shift == 0:
            b[:] = a
        elif shift > 0:
            n = min(shift, 99)
            b[:n] = a[0:1, :]
            b[n:] = a[:-n, :]
        else:
            n = min(-shift, 99)
            b[-n:] = a[-1:, :]
            b[:-n] = a[n:, :]
        out[k] = b
    return clip_pcs(out)


def lowfreq_perturb_model(model, amplitude=0.05, ky=1.0, kx=2.0):
    """Deterministic low-order 2-D cosine perturbation, no truth structure."""
    z = (np.arange(100, dtype=np.float64) + 0.5) / 100.0
    x = (np.arange(100, dtype=np.float64) + 0.5) / 100.0
    pat = np.cos(np.pi * ky * z)[:, None] * np.cos(2.0 * np.pi * kx * x)[None, :]
    out = {}
    for i, k in enumerate(PCS_KEYS):
        lo, hi = PCS_LIMITS[i]
        a = np.asarray(model[k], dtype=np.float64)
        out[k] = a + float(amplitude) * (hi - lo) * pat
    return clip_pcs(out)


def fit_pcs_to_dv(target_dv, coeff=C_MAIN, start=None, iterations=40,
                  bounds=PCS_LIMITS, ridge=1e-6):
    """Bounded pointwise nonlinear least squares PCS -> target DV (SI)."""
    if start is None:
        _, _, start = truth_models()
    model = clip_pcs(start)
    scales = np.array([2200.0, 1450.0, 1400.0], dtype=np.float64)  # vp,vs,rho SI
    target = np.stack([np.asarray(target_dv[k], dtype=np.float64) for k in DV_KEYS], axis=0)
    history = []
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    for it in range(int(iterations)):
        cur = pcs_to_dv_coeff(model, coeff)
        dv = np.stack([cur[k] for k in DV_KEYS], axis=0)
        r = (dv - target) / scales[:, None, None]
        rms = float(np.sqrt(np.mean(r * r)))
        history.append({"iteration": it, "dv_fit_rms_normalized": rms,
                        "max_abs_normalized": float(np.max(np.abs(r)))})
        if rms < 1e-10:
            break
        # analytic derivative of normalized DV residual wrt PCS (3x3 per cell)
        Jcols = {}
        for j, dvk in enumerate(DV_KEYS):
            w = {q: np.zeros((100, 100), dtype=np.float64) for q in DV_KEYS}
            w[dvk] = np.ones((100, 100), dtype=np.float64)
            g = pcs_to_dv_coeff(model, coeff, gradient=w)
            for i, pk in enumerate(PCS_KEYS):
                Jcols[(j, i)] = g[pk] / scales[j]
        M = np.stack([model[k] for k in PCS_KEYS], axis=0)  # 3,100,100
        r3 = r.reshape(3, -1)  # 3, N
        J = np.empty((3, 3, 10000), dtype=np.float64)
        for j in range(3):
            for i in range(3):
                J[j, i] = Jcols[(j, i)].ravel()
        # normal equations per cell, batched
        JTJ = np.einsum("jin,jkn->nik", J, J)  # N,3,3
        JTr = np.einsum("jin,jn->ni", J, r3)   # N,3
        diag = np.maximum(JTJ[:, np.arange(3), np.arange(3)], 1e-12)
        JTJ[:, np.arange(3), np.arange(3)] += ridge * diag
        try:
            dx_n = -np.linalg.solve(JTJ, JTr[..., None])[..., 0]  # N,3
            dx = dx_n.T.reshape(3, 100, 100)
        except np.linalg.LinAlgError:
            dx = np.zeros_like(M)
        # backtracking with bounds
        cur_m = np.stack([model[k] for k in PCS_KEYS], axis=0)
        cur_rms = rms
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial = np.clip(cur_m + alpha * dx, lo[:, None, None], hi[:, None, None])
            trial_model = {k: trial[i] for i, k in enumerate(PCS_KEYS)}
            try:
                td = pcs_to_dv_coeff(trial_model, coeff)
                tr = np.stack([(td[k] - target[j]) / scales[j]
                               for j, k in enumerate(DV_KEYS)], axis=0)
                trms = float(np.sqrt(np.mean(tr * tr)))
            except FloatingPointError:
                continue
            if trms < cur_rms:
                model = trial_model
                accepted = True
                break
        if not accepted:
            model = clip_pcs(model)
            break
    cur = pcs_to_dv_coeff(model, coeff)
    residual_err = {k: float(np.sqrt(np.mean(np.square(cur[k] - target_dv[k]))))
                    for k in DV_KEYS}
    return model, {"iterations": len(history), "history": history,
                   "final_history": history[-1] if history else None,
                   "dv_fit_rmse_si": residual_err,
                   "dv_fit_rms_normalized": history[-1]["dv_fit_rms_normalized"] if history else None}


def dv_smooth_fit_initial(sigma, mode="reflect", coeff=C_MAIN):
    baseline, _, m0 = truth_models()
    dv_base = pcs_to_dv_coeff(baseline, coeff)
    target_dv = {k: gaussian_filter1d(np.asarray(dv_base[k], dtype=np.float64),
                                      float(sigma), axis=0, mode=mode)
                 for k in DV_KEYS}
    start = smooth_model_depth(m0, 0.0)
    model, diag = fit_pcs_to_dv(target_dv, coeff=coeff, start=start)
    return model, diag


def resolve_initial_spec(spec):
    """Normalize an initial-model spec dict and return (spec, model, meta)."""
    if spec is None:
        spec = {"preset": "M0"}
    spec = dict(spec)
    preset = str(spec.get("preset", "M0"))
    sigma = float(spec.get("sigma", 8.0))
    mode = str(spec.get("smooth_mode", "reflect"))
    baseline, monitor, m0 = truth_models()
    extra = {}
    if preset in ("M0", "uniform"):
        model = {k: m0[k].copy() for k in PCS_KEYS}
        desc = "uniform paper M0=(0.30,0.05,0.20)"
    elif preset == "smooth":
        model = smooth_model_depth(baseline, sigma, mode)
        desc = f"baseline PCS depth Gaussian smooth sigma={sigma:g} mode={mode}"
    elif preset == "smooth_sw_uniform":
        sm = smooth_model_depth(baseline, sigma, mode)
        model = {k: sm[k].copy() for k in PCS_KEYS}
        model["sw"] = m0["sw"].copy()
        desc = (f"baseline PCS smooth phi/cc sigma={sigma:g} mode={mode}, uniform Sw=0.20")
    elif preset == "uniform_phicc_smooth_sw":
        sm = smooth_model_depth(baseline, sigma, mode)
        model = {k: m0[k].copy() for k in PCS_KEYS}
        model["sw"] = sm["sw"].copy()
        desc = f"uniform phi/cc M0, baseline PCS smooth Sw sigma={sigma:g} mode={mode}"
    elif preset == "smooth_phi_only":
        sm = smooth_model_depth(baseline, sigma, mode)
        model = {"phi": sm["phi"].copy(), "cc": m0["cc"].copy(), "sw": m0["sw"].copy()}
        desc = f"smooth phi only sigma={sigma:g} mode={mode}, uniform C=0.05, Sw=0.20"
    elif preset == "smooth_cc_only":
        sm = smooth_model_depth(baseline, sigma, mode)
        model = {"phi": m0["phi"].copy(), "cc": sm["cc"].copy(), "sw": m0["sw"].copy()}
        desc = f"smooth C only sigma={sigma:g} mode={mode}, uniform phi=0.30, Sw=0.20"
    elif preset == "trend":
        scale = float(spec.get("trend_scale", 1.0))
        phicc_only = bool(spec.get("trend_phicc_only", False))
        model = linear_trend_model(scale=scale, phicc_only=phicc_only)
        desc = (f"hand-set linear depth trend M0->(0.18,0.11,0.55) scale={scale:g} "
                f"phicc_only={phicc_only}")
    elif preset == "alpha_sw":
        alpha = float(spec["alpha"])
        sm = smooth_model_depth(baseline, sigma, mode)
        model = {k: sm[k].copy() for k in PCS_KEYS}
        model["sw"] = m0["sw"] + alpha * (sm["sw"] - m0["sw"])
        model = clip_pcs(model)
        desc = (f"smooth phi/cc sigma={sigma:g} mode={mode}, "
                f"Sw0=0.20+{alpha:g}(S_sigma(Sw_truth)-0.20)")
    elif preset == "const_sw":
        sm = smooth_model_depth(baseline, sigma, mode)
        if spec.get("const_sw") in ("mean", None):
            val = float(np.mean(sm["sw"]))
        else:
            val = float(spec["const_sw"])
        model = {k: sm[k].copy() for k in PCS_KEYS}
        model["sw"] = np.full_like(model["sw"], val)
        model = clip_pcs(model)
        desc = (f"fixed smooth phi/cc sigma={sigma:g} mode={mode}, "
                f"constant Sw={val:.6f}")
        extra["const_sw_resolved"] = val
    elif preset == "shift":
        sm = smooth_model_depth(baseline, sigma, mode)
        shift = int(spec.get("shift", 0))
        model = shift_model_depth(sm, shift)
        desc = (f"smooth baseline sigma={sigma:g} mode={mode}, depth shift={shift:+d} cells "
                f"(nearest edge fill, no wrap)")
    elif preset == "amp_scale":
        sm = smooth_model_depth(baseline, sigma, mode)
        amp = float(spec.get("amp_scale", 1.0))
        model = {k: m0[k] + amp * (sm[k] - m0[k]) for k in PCS_KEYS}
        model = clip_pcs(model)
        desc = f"smooth baseline sigma={sigma:g} scaled around M0 by {amp:g}"
    elif preset == "widen":
        sm = smooth_model_depth(baseline, sigma, mode)
        extra_sigma = float(spec.get("extra_sigma", 4.0))
        model = smooth_model_depth(sm, extra_sigma, mode)
        desc = (f"smooth baseline sigma={sigma:g} then extra widen sigma={extra_sigma:g} "
                f"mode={mode}")
    elif preset == "lo_freq":
        sm = smooth_model_depth(baseline, sigma, mode)
        amp = float(spec.get("pert_amp", 0.05))
        ky = float(spec.get("ky", 1.0))
        kx = float(spec.get("kx", 2.0))
        model = lowfreq_perturb_model(sm, amplitude=amp, ky=ky, kx=kx)
        desc = (f"smooth baseline sigma={sigma:g} + low-frequency perturbation "
                f"amp={amp:g}*range ky={ky:g} kx={kx:g}")
    elif preset == "dv_smooth_fit":
        model, fit_diag = dv_smooth_fit_initial(sigma, mode, coeff=C_MAIN)
        extra["dv_fit_diag"] = fit_diag
        desc = (f"smooth DV (4/3) sigma={sigma:g} mode={mode} then bounded pointwise "
                f"nonlinear fit back to PCS")
    elif preset == "smooth_pcs_boundary":
        model = smooth_model_depth(baseline, sigma, mode)
        desc = f"PCS depth Gaussian smooth sigma={sigma:g} mode={mode} (initialization mode A)"
    elif preset == "truth_phicc_sw0":
        model = {"phi": baseline["phi"].copy(), "cc": baseline["cc"].copy(),
                 "sw": m0["sw"].copy()}
        desc = "DIAGNOSTIC upper bound: true phi/cc frozen, Sw starts from uniform 0.20"
        extra["truth_assisted"] = True
    else:
        raise ValueError(f"unknown initial preset {preset!r}")
    model = clip_pcs(model)
    for i, k in enumerate(PCS_KEYS):
        lo, hi = PCS_LIMITS[i]
        arr = np.asarray(model[k], dtype=np.float64)
        if arr.shape != (100, 100) or not np.isfinite(arr).all() or \
                arr.min() < lo - 1e-9 or arr.max() > hi + 1e-9:
            raise ValueError(f"invalid initial model {k}")
    meta = {"preset": preset, "description": desc, "sigma": sigma,
            "smooth_mode": mode, "spec": spec, "extra": extra,
            "initial_model_sha256": model_sha(model),
            "uses_baseline_truth_smooth": preset in (
                "smooth", "smooth_sw_uniform", "uniform_phicc_smooth_sw",
                "smooth_phi_only", "smooth_cc_only", "alpha_sw", "const_sw",
                "shift", "amp_scale", "widen", "lo_freq", "dv_smooth_fit",
                "smooth_pcs_boundary", "truth_phicc_sw0")}
    return spec, model, meta


# ---------------------------------------------------------------------------
# Metrics (post-hoc only)
# ---------------------------------------------------------------------------

def rms(a):
    a = np.asarray(a, dtype=np.float64)
    return float(np.sqrt(np.mean(a * a))) if a.size else 0.0


def model_metrics(model, truth, coeff=C_MAIN):
    out = {"pcs": {}, "dv": {}, "summary": {}}
    near = np.broadcast_to(INTERFACE_ROWS[:, None], (100, 100))
    for i, k in enumerate(PCS_KEYS):
        a = np.asarray(model[k], dtype=np.float64)
        t = np.asarray(truth[k], dtype=np.float64)
        err = a - t
        entry = {
            "rmse": rms(err),
            "nrmse": rms(err) / float(np.ptp(t)) if np.ptp(t) > 0 else 0.0,
            "max_abs": float(np.max(np.abs(err))),
            "center_rmse": rms(err[:, CENTER_COL]),
            "center_mean_abs": float(np.mean(np.abs(err[:, CENTER_COL]))),
            "near_interface_rmse": rms(err[near]),
            "in_layer_rmse": rms(err[~near]),
            "layers": {},
        }
        for ln, sl in DEPTH_SLICE.items():
            e = err[sl]
            entry["layers"][ln] = {
                "mean": float(np.mean(a[sl])), "std": float(np.std(a[sl])),
                "rmse": rms(e), "truth_mean": float(np.mean(t[sl])),
                "truth_std": float(np.std(t[sl])),
                "in_layer_rmse": rms(e[~INTERFACE_ROWS[sl]]),
                "near_interface_rmse": rms(e[INTERFACE_ROWS[sl]]) if INTERFACE_ROWS[sl].any() else 0.0,
            }
        lo, hi = PCS_LIMITS[i]
        entry["bounds"] = {
            "min": float(a.min()), "max": float(a.max()),
            "touch_fraction": float(np.mean((a <= lo + 1e-6) | (a >= hi - 1e-6))),
            "near_fraction": float(np.mean((a <= lo + 0.01 * (hi - lo)) |
                                           (a >= hi - 0.01 * (hi - lo)))),
        }
        out["pcs"][k] = entry
    dv_model = pcs_to_dv_coeff(model, coeff)
    dv_truth = pcs_to_dv_coeff(truth, coeff)
    for k in DV_KEYS:
        a = np.asarray(dv_model[k], dtype=np.float64)
        t = np.asarray(dv_truth[k], dtype=np.float64)
        err = a - t
        out["dv"][k] = {
            "rmse": rms(err),
            "nrmse": rms(err) / float(np.ptp(t)) if np.ptp(t) > 0 else 0.0,
            "max_abs": float(np.max(np.abs(err))),
            "layers": {ln: {"rmse": rms(err[sl]), "mean": float(np.mean(a[sl])),
                            "truth_mean": float(np.mean(t[sl]))}
                       for ln, sl in DEPTH_SLICE.items()},
        }
    sums = {}
    for k in PCS_KEYS:
        for ln in LAYER_NAMES:
            sums[f"{k}_{ln}_mean"] = out["pcs"][k]["layers"][ln]["mean"]
            sums[f"{k}_{ln}_rmse"] = out["pcs"][k]["layers"][ln]["rmse"]
            sums[f"{k}_{ln}_std"] = out["pcs"][k]["layers"][ln]["std"]
        sums[f"rmse_{k}"] = out["pcs"][k]["rmse"]
        sums[f"nrmse_{k}"] = out["pcs"][k]["nrmse"]
        sums[f"near_interface_rmse_{k}"] = out["pcs"][k]["near_interface_rmse"]
        sums[f"in_layer_rmse_{k}"] = out["pcs"][k]["in_layer_rmse"]
        sums[f"bounds_touch_{k}"] = out["pcs"][k]["bounds"]["touch_fraction"]
    for k in DV_KEYS:
        sums[f"rmse_{k}"] = out["dv"][k]["rmse"]
        sums[f"nrmse_{k}"] = out["dv"][k]["nrmse"]
    sums["sw_top_mean"] = sums["sw_top_mean"]
    sums["sw_top_rmse"] = sums["sw_top_rmse"]
    sums["sw_middle_mean"] = sums["sw_middle_mean"]
    sums["sw_middle_rmse"] = sums["sw_middle_rmse"]
    sums["sw_deep_mean"] = sums["sw_deep_mean"]
    sums["sw_deep_rmse"] = sums["sw_deep_rmse"]
    sums["sw_rmse"] = sums["rmse_sw"]
    sums["sw_nrmse"] = sums["nrmse_sw"]
    sums["mean_six_nrmse"] = float(np.mean([out["pcs"][k]["nrmse"] for k in PCS_KEYS] +
                                           [out["dv"][k]["nrmse"] for k in DV_KEYS]))
    sums["bounds_touch_max"] = float(max(out["pcs"][k]["bounds"]["touch_fraction"]
                                         for k in PCS_KEYS))
    sums["bounds_near_max"] = float(max(out["pcs"][k]["bounds"]["near_fraction"]
                                        for k in PCS_KEYS))
    out["summary"] = sums
    return out


def flat_metrics(metrics, prefix=""):
    row = {}
    for key, v in metrics.get("summary", {}).items():
        row[f"{prefix}{key}"] = v
    return row


def compare_init_final(initial, final, truth):
    """Per-parameter initial/final error, update angle and truth-correction info."""
    rows = []
    for i, k in enumerate(PCS_KEYS):
        a = np.asarray(initial[k], dtype=np.float64)
        b = np.asarray(final[k], dtype=np.float64)
        t = np.asarray(truth[k], dtype=np.float64)
        ei, ef, corr, upd = a - t, b - t, t - a, b - a
        ri, rf = rms(ei), rms(ef)
        denom = float(np.linalg.norm(upd) * np.linalg.norm(corr))
        cos = float(np.sum(upd * corr) / denom) if denom > 1e-30 else None
        row = {
            "param": k, "initial_rmse": ri, "final_rmse": rf,
            "abs_change": ri - rf,
            "relative_reduction": (ri - rf) / ri if ri > 1e-15 else None,
            "initial_nrmse": ri / float(np.ptp(t)) if np.ptp(t) > 0 else 0.0,
            "final_nrmse": rf / float(np.ptp(t)) if np.ptp(t) > 0 else 0.0,
            "update_l2": float(np.linalg.norm(upd)),
            "truth_correction_l2": float(np.linalg.norm(corr)),
            "update_truth_correction_cosine": cos,
            "center_initial_rmse": rms(ei[:, CENTER_COL]),
            "center_final_rmse": rms(ef[:, CENTER_COL]),
            "near_interface_initial_rmse": rms(ei[np.broadcast_to(INTERFACE_ROWS[:, None], (100, 100))]),
            "near_interface_final_rmse": rms(ef[np.broadcast_to(INTERFACE_ROWS[:, None], (100, 100))]),
            "in_layer_initial_rmse": rms(ei[~np.broadcast_to(INTERFACE_ROWS[:, None], (100, 100))]),
            "in_layer_final_rmse": rms(ef[~np.broadcast_to(INTERFACE_ROWS[:, None], (100, 100))]),
        }
        for ln, sl in DEPTH_SLICE.items():
            row[f"sw_{ln}_initial_rmse"] = rms(ei[sl]) if k == "sw" else None
            row[f"sw_{ln}_final_rmse"] = rms(ef[sl]) if k == "sw" else None
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Observations, unified evaluation and trace weights
# ---------------------------------------------------------------------------

def get_observations7(wave, source, truth_pcs, fdom, duration, coeff,
                      cache_dir, verify=True):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    source.Ricker(float(fdom))
    truth_dv = pcs_to_dv_coeff(truth_pcs, coeff)
    key_data = {
        "fdom": np.array([float(fdom)]),
        "duration": np.array([float(duration)]),
        "dh": np.array([DH]), "dt": np.array([DT]),
        "srcx": np.asarray(wave.srcx, dtype=np.int64),
        "srcz": np.asarray(wave.srcz, dtype=np.int64),
        "recx": np.asarray(wave.rec_loc[:, 0], dtype=np.float64),
        "recz": np.asarray(wave.rec_loc[:, 1], dtype=np.float64),
        "source_t": np.asarray(source.t, dtype=np.float64),
        "source_w": np.asarray(source.w, dtype=np.float64),
        "vp_mu_coeff": np.array([float(coeff)]),
        "backend": np.frombuffer(json.dumps(backend_fingerprint(), sort_keys=True).encode(),
                                 dtype=np.uint8),
    }
    for k in DV_KEYS:
        key_data[f"truth_{k}"] = np.asarray(truth_dv[k], dtype="<f8")
    key = sha256_arrays(**key_data)
    tag = coeff_tag(coeff)
    stem = f"obs_f{float(fdom):g}_t{float(duration):g}_c{tag}_{key[:16]}"
    path = cache_dir / f"{stem}.npz"
    meta_path = cache_dir / f"{stem}.json"
    hit = path.exists()
    verified_diff = None
    if hit:
        with np.load(path) as saved:
            obs = np.array(saved["pressure_bl"], dtype=np.float32)
            saved_key = str(saved["cache_key"]) if "cache_key" in saved else ""
            saved_sha = str(saved["obs_sha256"]) if "obs_sha256" in saved else ""
            saved_coeff = float(saved["vp_mu_coeff"]) if "vp_mu_coeff" in saved else None
        if saved_key != key:
            raise RuntimeError(f"observation cache key mismatch {path}")
        if saved_coeff is not None and abs(saved_coeff - float(coeff)) > 1e-12:
            raise RuntimeError(f"observation cache coeff mismatch {path}")
        if sha256_arrays(obs=obs) != saved_sha:
            raise RuntimeError(f"observation cache sha mismatch {path}")
        if verify:
            recomputed = pressure(wave, truth_dv)
            verified_diff = float(np.max(np.abs(recomputed - obs)))
            if verified_diff != 0.0:
                raise RuntimeError(f"cached observation differs from fresh forward: {verified_diff}")
            del recomputed
    else:
        obs = pressure(wave, truth_dv)
        save_arrays(path, pressure_bl=obs, pressure_delta=obs,
                    time_s=DT * np.arange(wave.nt_ext),
                    cache_key=np.array(key), obs_sha256=np.array(sha256_arrays(obs=obs)),
                    fdom=np.array(float(fdom)), duration=np.array(float(duration)),
                    vp_mu_coeff=np.array(float(coeff)))
    obs_sha = sha256_arrays(obs=obs)
    meta = {
        "fdom_Hz": float(fdom), "duration_s": float(duration),
        "vp_mu_coeff_observation": float(coeff),
        "vp_mu_coeff_label": coeff_label(coeff),
        "forward_pressure_vp_coeff": float(coeff),
        "cache_path": str(path), "cache_key": key, "cache_hit": bool(hit),
        "cache_verified_max_abs_diff": verified_diff,
        "obs_sha256": obs_sha,
        "wavelet": wavelet_diagnostics(source, fdom, duration, wave.nt_ext),
        "gather": gather_diagnostics(obs, duration, nr=int(wave.nr)),
    }
    meta_path.write_text(json.dumps(_jsonable(meta), ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    return obs, meta


def receiver_groups(nr=NR):
    if nr != 288:
        raise ValueError("fixed Layered acquisition has 288 receivers")
    g = np.empty(288, dtype=int)
    g[0:96] = 0       # left well x=40 m
    g[96:192] = 1     # surface z=20 m
    g[192:288] = 2    # right well x=960 m
    return g


def trace_group_ids(nr=NR, ns=NS):
    return np.tile(receiver_groups(nr), ns)


def trace_shot_ids(nr=NR, ns=NS):
    return np.repeat(np.arange(ns), nr)


def make_trace_weights(obs, cutoff, mode="raw", heldout_shots=()):
    """Observation-only trace weights for one cutoff.

    raw: training mask / training LP energy (baseline).
    equal3: surface and two wells each receive equal normalized energy weight,
            with held-out shots masked and energies recomputed on training.
    """
    obs = np.asarray(obs, dtype=np.float32)
    ntr = obs.shape[1]
    lp = Lowpass(obs.shape[0], cutoff)
    o = lp.apply(obs).astype(np.float64)
    shots = trace_shot_ids(NR, NS)
    train_mask = np.ones(ntr, dtype=np.float64)
    for s in heldout_shots:
        train_mask[shots == int(s)] = 0.0
    if not np.any(train_mask):
        raise ValueError("no training traces")
    if mode == "raw":
        E = float(np.sum(train_mask[None, :] * o * o))
        w = train_mask / max(E, 1e-30)
    elif mode == "equal3":
        groups = trace_group_ids(NR, NS)
        floor = max(1e-4 * float(np.sum(train_mask[None, :] * o * o)), 1e-30)
        w = np.zeros(ntr, dtype=np.float64)
        for g in (0, 1, 2):
            sel = groups == g
            Eg = float(np.sum(train_mask[None, sel] * o[:, sel] ** 2)) + floor
            w[sel] = train_mask[sel] / (3.0 * Eg)
    elif mode == "surface_wells":
        groups = trace_group_ids(NR, NS)
        floor = max(1e-4 * float(np.sum(train_mask[None, :] * o * o)), 1e-30)
        w = np.zeros(ntr, dtype=np.float64)
        for name, sel in (("surface", groups == 1), ("wells", groups != 1)):
            Eg = float(np.sum(train_mask[None, sel] * o[:, sel] ** 2)) + floor
            w[sel] = train_mask[sel] / (2.0 * Eg)
    else:
        raise ValueError(f"unknown trace weight mode {mode}")
    return w, {"mode": mode, "heldout_shots": list(heldout_shots),
               "train_traces": float(train_mask.sum()),
               "heldout_traces": float((1 - train_mask).sum()),
               "weight_sum": float(w.sum())}


class Round7Objective:
    """Full 2-D PCS waveform L2 + unified horizontal Tikhonov objective.

    Variables y are transformed per-parameter PCS coordinates: model_k = D_k*y_k
    with D=sqrt(1, xi, beta).  All forward/adjoint/evaluation conversions use
    the explicitly recorded vp_mu_coeff.
    """

    def __init__(self, wave, obs, cutoff, coeff=C_MAIN, xi=0.1, beta=1.0,
                 tikhonov_x=0.01, trace_weight_mode="raw", heldout_shots=(),
                 pred_offset=None, obs_diff=None, normalize_by_obs_diff=True):
        self.wave = wave
        self.obs = np.asarray(obs, dtype=np.float32)
        self.cutoff = float(cutoff)
        self.coeff = float(coeff)
        self.shape = (100, 100)
        self.size_one = 10000
        self.active_all = list(PCS_KEYS)
        self.offsets = {k: slice(i * self.size_one, (i + 1) * self.size_one)
                        for i, k in enumerate(PCS_KEYS)}
        self.d_scalar = {"phi": np.sqrt(1.0), "cc": np.sqrt(float(xi)),
                         "sw": np.sqrt(float(beta))}
        self.lo = np.concatenate([np.full(self.size_one, PCS_LIMITS[i][0] / self.d_scalar[k])
                                  for i, k in enumerate(PCS_KEYS)])
        self.hi = np.concatenate([np.full(self.size_one, PCS_LIMITS[i][1] / self.d_scalar[k])
                                  for i, k in enumerate(PCS_KEYS)])
        self.tikhonov_x = float(tikhonov_x)
        self.reg_factor = self.tikhonov_x / (len(PCS_KEYS) * 100 * 99)
        self.lp = Lowpass(self.obs.shape[0], self.cutoff)
        self.pred_offset = None if pred_offset is None else np.asarray(pred_offset, dtype=np.float32)
        self.obs_for_energy = self.obs if obs_diff is None else np.asarray(obs_diff, dtype=np.float32)
        self.pred_offset = pred_offset
        # Data offset is folded into obs: residual = pred - obs_eff where
        # obs_eff = obs + pred_offset (for difference data, obs_diff = obs_mon-obs_base).
        if self.pred_offset is not None:
            if obs_diff is None:
                raise ValueError("pred_offset requires obs_diff target")
            self.obs_eff = (np.asarray(obs_diff, dtype=np.float64) +
                            np.asarray(self.pred_offset, dtype=np.float64)).astype(np.float32)
        else:
            self.obs_eff = self.obs
        self.trace_weights, self.trace_meta = make_trace_weights(
            self.obs_for_energy, self.cutoff, trace_weight_mode, heldout_shots)
        self.B = np.broadcast_to(self.trace_weights[None, :], self.obs.shape).astype(np.float64)
        # Normalization via weights; if difference data with normalizing energy
        # the caller supplies obs_diff already normalized by its own trace weights.
        self.nf = 0
        self.na = 0

    def pack(self, model):
        return np.concatenate([
            (np.asarray(model[k], dtype=np.float64) / self.d_scalar[k]).ravel()
            for k in PCS_KEYS])

    def unpack(self, y, active_positions=None):
        y = np.asarray(y, dtype=np.float64)
        if y.size != 30000:
            raise ValueError("Round7Objective uses full 100x100x3 variables")
        out = {}
        for k in PCS_KEYS:
            d = self.d_scalar[k]
            out[k] = (y[self.offsets[k]] * d).reshape(100, 100)
        return out

    def penalty(self, model):
        f = self.reg_factor
        val = 0.0
        grad = {}
        for k in PCS_KEYS:
            a = np.asarray(model[k], dtype=np.float64)
            dx = np.diff(a, axis=-1)
            val += 0.5 * f * float(np.sum(dx * dx))
            g = np.zeros_like(a)
            g[:, :-1] -= f * dx
            g[:, 1:] += f * dx
            grad[k] = g
        return float(val), grad

    def predict(self, y):
        model = self.unpack(y)
        dv = pcs_to_dv_coeff(model, self.coeff)
        self.nf += 1
        return model, dv, pressure(self.wave, dv)

    def loss_value(self, y):
        model, dv, pred = self.predict(y)
        resid = np.asarray(pred, dtype=np.float32) - self.obs_eff
        r = self.lp.apply(resid).astype(np.float64)
        data = 0.5 * float(np.sum(self.B * r * r))
        pen, _ = self.penalty(model)
        loss = data + pen
        if not np.isfinite(loss):
            raise FloatingPointError("nonfinite objective")
        return float(loss), {"data": float(data), "penalty": float(pen)}

    def fg(self, y):
        model, dv, pred = self.predict(y)
        resid = np.asarray(pred, dtype=np.float32) - self.obs_eff
        r = self.lp.apply(resid).astype(np.float32)
        r64 = r.astype(np.float64)
        data = 0.5 * float(np.sum(self.B * r64 * r64))
        q = self.lp.apply((self.B * r64).astype(np.float32)).astype(np.float64)
        grad_dv = self.wave.gradient({"taux": (0.5 * q).astype(np.float32),
                                      "tauz": (0.5 * q).astype(np.float32)})
        grad_model = pcs_to_dv_coeff(model, self.coeff, gradient=grad_dv)
        pen, grad_pen = self.penalty(model)
        loss = data + pen
        grad_y = np.concatenate([
            ((np.asarray(grad_model[k], dtype=np.float64) + grad_pen[k]) *
             self.d_scalar[k]).ravel() for k in PCS_KEYS])
        self.na += 1
        if not np.isfinite(loss) or not np.isfinite(grad_y).all():
            raise FloatingPointError("nonfinite objective/gradient")
        return float(loss), grad_y, {"data": float(data), "penalty": float(pen)}


def solve_lbfgs7(obj, y0, iterations, active_keys=None, time_prefix="", log=True):
    """Bounded L-BFGS-B on a subset of transformed PCS variables."""
    from scipy.optimize import minimize
    y0 = np.asarray(y0, dtype=np.float64).copy()
    if active_keys is None or active_keys == "all":
        active = list(PCS_KEYS)
    elif isinstance(active_keys, str):
        toks = [x.strip() for x in active_keys.split(",") if x.strip()]
        chosen = []
        for tok in toks:
            if tok == "all":
                chosen.extend(PCS_KEYS)
            elif tok == "phi_cc":
                chosen.extend(["phi", "cc"])
            elif tok in PCS_KEYS:
                chosen.append(tok)
            else:
                raise ValueError(f"invalid active token {tok}")
        active = [k for k in PCS_KEYS if k in chosen]
    else:
        active = [k for k in PCS_KEYS if k in list(active_keys)]
    if not active:
        raise ValueError("empty active parameter set")
    idx = np.concatenate([np.arange(y0.size)[obj.offsets[k]] for k in active])
    z0 = y0[idx].copy()
    lo, hi = obj.lo[idx], obj.hi[idx]
    bounds = list(zip(lo.tolist(), hi.tolist()))
    history = []
    last = {"loss": None, "grad": None}
    t0 = perf_counter()

    def fg_z(z):
        y = y0.copy()
        y[idx] = z
        try:
            loss, grad, detail = obj.fg(y)
        except FloatingPointError:
            if last["loss"] is None:
                raise
            history.append({"rejected": True, "forward": obj.nf, "adjoint": obj.na})
            return 100.0 * last["loss"], last["grad"].copy()
        last["loss"], last["grad"] = float(loss), np.asarray(grad[idx], dtype=np.float64).copy()
        history.append({"objective": float(loss), "data": detail["data"],
                        "penalty": detail["penalty"],
                        "gradient_l2_active": float(np.linalg.norm(last["grad"])),
                        "forward": obj.nf, "adjoint": obj.na})
        if log:
            print(f"{time_prefix} iter log: J={loss:.6e} d={detail['data']:.6e} "
                  f"p={detail['penalty']:.3e} |g|={np.linalg.norm(last['grad']):.3e} "
                  f"fwd={obj.nf} adj={obj.na}", flush=True)
        return float(loss), last["grad"]

    res = minimize(fg_z, z0, method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"maxiter": int(iterations), "maxls": 20,
                            "ftol": 1e-10, "gtol": 1e-9})
    y = y0.copy()
    y[idx] = res.x
    # Endpoint value without extra adjoint (objective only)
    end_loss, end_detail = obj.loss_value(y)
    hist = {
        "active": active, "maxiter": int(iterations), "nit": int(res.nit),
        "nfev": int(res.nfev), "status": int(res.status),
        "message": str(res.message), "objective_initial": (
            history[0]["objective"] if history and "objective" in history[0] else None),
        "objective_final": float(end_loss), "objective_minimize": float(res.fun),
        "data_final": end_detail["data"], "penalty_final": end_detail["penalty"],
        "iterations_logged": len(history),
        "forward_total": obj.nf, "adjoint_total": obj.na,
        "seconds": float(perf_counter() - t0), "history": history,
    }
    return y, hist


def evaluate_unified(wave, model, obs30_c43, cutoffs=CUTOFFS_DEFAULT,
                     coeff_eval=C_MAIN, tikhonov_x=0.01):
    """Unified 4/3-objective evaluation on one 30 Hz observation, one forward."""
    pred = pressure(wave, pcs_to_dv_coeff(model, coeff_eval)).copy()
    obs = np.asarray(obs30_c43, dtype=np.float32)
    pen = 0.0
    f = float(tikhonov_x) / (len(PCS_KEYS) * 100 * 99)
    for k in PCS_KEYS:
        dx = np.diff(np.asarray(model[k], dtype=np.float64), axis=-1)
        pen += 0.5 * f * float(np.sum(dx * dx))
    rows = []
    for co in cutoffs:
        lp = Lowpass(obs.shape[0], co)
        o_lp = lp.apply(obs).astype(np.float64)
        r_lp = lp.apply(pred - obs).astype(np.float64)
        E = float(np.sum(o_lp * o_lp))
        data = 0.5 * float(np.sum(r_lp * r_lp)) / max(E, 1e-30)
        rows.append({"cutoff_Hz": float(co), "unified": float(data + pen),
                     "data": float(data), "penalty": float(pen),
                     "obs_energy": float(E)})
    return {
        "evaluation_vp_mu_coeff": float(coeff_eval),
        "evaluation_truth_obs_vp_mu_coeff": float(C_MAIN),
        "forward": 1, "adjoint": 0, "bands": rows,
        "sum_unified": float(sum(r["unified"] for r in rows)),
        "sum_data": float(sum(r["data"] for r in rows)),
        "penalty": float(pen),
    }


def directional_check7(obj, y, seed=2023, h_values=(1e-3, 3e-4, 1e-4, 3e-5)):
    """Central finite-difference directional derivative check per PCS param."""
    rng = np.random.default_rng(seed)
    loss, grad_y, detail = obj.fg(y)
    rows = []
    for i, key in enumerate(PCS_KEYS):
        idx = np.arange(y.size)[obj.offsets[key]]
        v_phys = rng.choice([-1.0, 1.0], size=idx.size)
        d = obj.d_scalar[key]
        v_y = np.zeros_like(y)
        v_y[idx] = v_phys / d
        exact = float(np.dot(grad_y, v_y))
        for h in h_values:
            yp, ym = y + h * v_y, y - h * v_y
            if np.any(yp < obj.lo - 1e-12) or np.any(yp > obj.hi + 1e-12) or \
                    np.any(ym < obj.lo - 1e-12) or np.any(ym > obj.hi + 1e-12):
                continue
            try:
                fp, _ = obj.loss_value(yp)
                fm, _ = obj.loss_value(ym)
            except FloatingPointError:
                continue
            fd = float((fp - fm) / (2.0 * h))
            rel = abs(fd - exact) / max(abs(fd), abs(exact), 1e-15)
            rows.append({"param": key, "h": float(h), "adjoint": exact,
                         "fd": fd, "relative": float(rel),
                         "sign_agree": bool(np.sign(fd) == np.sign(exact) or abs(fd) < 1e-15)})
    return {
        "vp_mu_coeff": float(obj.coeff),
        "objective": float(loss), "data": detail["data"], "penalty": detail["penalty"],
        "gradient_l2_y": float(np.linalg.norm(grad_y)),
        "checks": rows, "forward": obj.nf, "adjoint": obj.na,
        "max_relative": float(max((r["relative"] for r in rows), default=0.0)),
        "all_sign_agree": bool(all(r["sign_agree"] for r in rows)),
    }


# ---------------------------------------------------------------------------
# Display / figures helpers (explicit coeff labels in audits)
# ---------------------------------------------------------------------------

def display_model(model, coeff=C_MAIN):
    dv = pcs_to_dv_coeff(model, coeff)
    out = {}
    for k in PCS_KEYS:
        out[k] = np.asarray(model[k], dtype=np.float64).copy()
    for k in DV_KEYS:
        out[k] = np.asarray(dv[k], dtype=np.float64) / 1000.0
    return out


def _paper_figures(out_dir, model, truth, initial, coeff_plot=C_MAIN):
    from figures import Paper, display
    out = Path(out_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    models = [display_model(truth, coeff_plot),
              display_model(initial, coeff_plot),
              display_model(model, coeff_plot)]
    delta = {k: np.zeros_like(models[0][k]) for k in models[0]}
    paper = Paper(out, False, delta)
    paper.maps(4, [("Final", models[-1], 0, "base"), ("Final", models[-1], 3, "base")])
    paper.curves(5, models)
    paper.audit["vp_mu_coeff_plot"] = float(coeff_plot)
    paper.audit["plot_source"] = "truth/initial/final converted with recorded plot vp_mu_coeff"
    save_json(out / "audit.json", paper.audit)
    return paper.audit


def write_matrix_run_outputs(out, model, truth, initial, coeff_inv, coeff_obs,
                             coeff_eval=C_MAIN, coeff_plot=C_MAIN, extra_summary=None,
                             plot=True):
    from figures import KEYS
    out = Path(out)
    metrics = model_metrics(model, truth, coeff_eval)
    extra_summary = dict(extra_summary or {})
    extra_summary.update({
        "metrics": metrics,
        "vp_mu_coeff_inversion_forward": float(coeff_inv),
        "vp_mu_coeff_inversion_gradient": float(coeff_inv),
        "vp_mu_coeff_observation": float(coeff_obs),
        "vp_mu_coeff_evaluation": float(coeff_eval),
        "vp_mu_coeff_plot": float(coeff_plot),
        "truth_used_for": "observations, explicitly labelled initial smooth/truth diagnostic, posthoc metrics only",
        "complete": True,
    })
    (out / "pcs_baseline").mkdir(parents=True, exist_ok=True)
    (out / "pcs_staged").mkdir(parents=True, exist_ok=True)
    save_arrays(out / "pcs_baseline" / "final.npz",
                **{f"bl_{k}": np.asarray(model[k], dtype=np.float64) for k in PCS_KEYS})
    save_arrays(out / "pcs_staged" / "final.npz",
                **{f"bl_{k}": np.asarray(model[k], dtype=np.float64) for k in PCS_KEYS})
    if plot:
        audit = _paper_figures(out, model, truth, initial, coeff_plot)
        save_json(out / "figures" / "figure_meta.json",
                  {"vp_mu_coeff_plot": float(coeff_plot),
                   "panel_audit_rows": sum(len(v) if isinstance(v, dict) else 0
                                           for v in [audit.get("panels", {})])})
    return extra_summary


def init_run_metadata(out, config, script_path, wave, device):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                            capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO,
                                capture_output=True, text=True).stdout.strip())
    import matplotlib
    import pyopencl as cl
    import scipy
    device_info = {
        "arg": str(device),
        "name": getattr(getattr(wave, "queue", None), "device", None).name
        if getattr(wave, "queue", None) is not None else None,
        "platform": getattr(getattr(wave, "queue", None), "device", None).platform.name
        if getattr(wave, "queue", None) is not None else None,
        "memory_bytes": int(wave.queue.device.global_mem_size) if wave.queue is not None else None,
    }
    env = {
        "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__, "pyopencl": cl.VERSION_TEXT,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "PYOPENCL_CTX": os.environ.get("PYOPENCL_CTX"),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
        "OCL_ICD_VENDORS": os.environ.get("OCL_ICD_VENDORS"),
        "sched_affinity": sorted(os.sched_getaffinity(0)),
    }
    meta = {
        "commit": commit, "git_dirty_at_run": dirty,
        "script": str(script_path), "script_sha256": sha256_file(Path(script_path)),
        "backend_fingerprint": backend_fingerprint(),
        "config": config, "config_hash": config_hash(config),
        "device": device_info, "environment": env,
        "created_wall_time": time.strftime("%Y-%m-%d %H:%M:%S%z"),
        "pcs_bounds": [list(x) for x in PCS_LIMITS],
        "note": "Round 7; global case.py default vp_mu_coeff unchanged.",
    }
    save_json(out / "run.json", meta)
    return meta


def validate_or_resume(out, config, allow_resume):
    out = Path(out)
    rj = out / "run.json"
    if rj.is_file():
        if not allow_resume:
            raise ValueError(f"output directory already has run.json: {out}")
        prev = load_json(rj)
        if prev.get("config_hash") != config_hash(config):
            raise ValueError(f"resume config hash mismatch at {out}")
        return prev, True
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output directory must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    return None, False


def completed_run(out):
    out = Path(out)
    sp = out / "summary.json"
    if not sp.is_file():
        return False
    try:
        sm = load_json(sp)
    except Exception:
        return False
    if not sm.get("complete"):
        return False
    return (out / "pcs_baseline" / "final.npz").is_file() and (out / "pcs_staged" / "final.npz").is_file()


# ---------------------------------------------------------------------------
# Custom truth|initial|final|update map figure for reporting
# ---------------------------------------------------------------------------

def plot_truth_initial_final_update(out_path, truth, initial, final,
                                     coeff_plot=C_MAIN, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from figures import BASE, DELTA, SYMBOL

    models = [display_model(truth, coeff_plot), display_model(initial, coeff_plot),
              display_model(final, coeff_plot)]
    upd = {k: models[2][k] - models[1][k] for k in PCS_KEYS}
    cols = ["Truth", "Initial", "Final", "Update"]
    fig, axes = plt.subplots(3, 4, figsize=(12.2, 9.2), layout="constrained")
    audit = {}
    for r, key in enumerate(PCS_KEYS):
        base_lim = BASE[0].split()[r].split(":")
        lo, hi = map(float, base_lim)
        dlim = DELTA[0].split()[r].split(":")
        dlo, dhi = map(float, dlim)
        j = PCS_KEYS.index(key)
        for c, (label, arr) in enumerate(zip(cols, [models[0][key], models[1][key],
                                                     models[2][key], upd[key]])):
            ax = axes[r, c]
            if c < 3:
                vmin, vmax = lo, hi
            else:
                vmin, vmax = dlo, dhi
            im = ax.imshow(arr, extent=(0, DH_KM, DH_KM, 0), cmap="jet",
                           aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax)
            ax.set_title(f"{label}: ${SYMBOL[j]}$")
            if r == 2:
                ax.set_xlabel("X (km)")
            if c == 0:
                ax.set_ylabel("Z (km)")
            audit[f"{out_path.stem}_{key}_{label}"] = {
                "param": key, "column": label,
                "actual_min": float(np.min(arr)), "actual_max": float(np.max(arr)),
                "limit_lo": float(vmin), "limit_hi": float(vmax),
                "clipped_fraction": float(np.mean((arr < vmin - 1e-12) |
                                                   (arr > vmax + 1e-12))),
                "vp_mu_coeff_plot": float(coeff_plot), "axes": "PCS (phi/cc/sw)",
            }
            cb = fig.colorbar(im, ax=ax, shrink=.8)
            cb.ax.tick_params(labelsize=7)
    fig.suptitle(title or "Truth | Initial | Final | Update (PCS, fixed paper scales)", fontsize=11)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=170)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return audit
