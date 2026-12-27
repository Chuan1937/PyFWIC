#!/usr/bin/env python3
"""Round 9 time-lapse monitoring: joint two-vintage / double-difference Sw update.

Implements, with truth used only to synthesize observations and post-hoc score:
  * fixed-background Sw-only update (delta) and shared-background (b, delta)
    updates where baseline b=(phi,C,s) and monitor sw=clip(s+delta,0,1);
  * raw normalized two-vintage residuals (0.5 base + 0.5 monitor) plus
    separately normalized double-difference residual with weights 0/0.1/1,
    and a pure double-difference objective;
  * no / L1 / smooth-TV / L1+TV regularization on 2-D delta;
  * estimate-derived support fixed amplitude re-evaluation;
  * synthetic scenarios: default reservoir, interface depth/value change,
    laterally undulating background, two opposite-sign anomalies, negative
    no-change control; optional independent noise and wavelet mismatch.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import DH, PCS_KEYS, PCS_LIMITS, pcs_to_dv, save_arrays  # noqa: E402
from invert import Lowpass, pressure  # noqa: E402
from round5_common import build_wave  # noqa: E402
from round5_pcs_chain import pcs_to_dv_coeff  # noqa: E402
from round7_common import (C_MAIN, get_observations7, save_json, truth_models)  # noqa: E402
from round7_monitor import anomaly_stats  # noqa: E402
from round9_core import add_noise_to_obs, make_trace_mask  # noqa: E402
from round9_metrics import full_metrics, load_model_npz  # noqa: E402


def make_scenario(name):
    """Return baseline_truth, monitor_truth, score_region, description."""
    truth, mon, _ = truth_models()
    zz, xx = np.ogrid[:100, :100]
    if name == "default":
        region = (zz >= 37) & ((zz - 37) ** 2 + (xx - 50) ** 2 < 8 ** 2)
        return truth, mon, region, "default layered baseline and monitor (Sw*1.25 in reservoir)"
    if name == "negative":
        return ({k: v.copy() for k, v in truth.items()},
                {k: v.copy() for k, v in truth.items()},
                np.zeros((100, 100), dtype=bool), "no-change negative control")
    if name == "interface":
        base = {k: v.copy() for k, v in truth.items()}
        m = {k: v.copy() for k, v in truth.items()}
        # move second interface from 65 to 75 and change layer values
        m["phi"][65:75] = 0.10
        m["cc"][65:75] = 0.15
        m["sw"][65:75] = 0.80
        m["phi"][65:] = 0.10
        m["cc"][65:] = 0.15
        m["sw"][65:] = 0.70
        # also small parameter change in middle
        m["phi"][37:65] = 0.19
        m["cc"][37:65] = 0.11
        m["sw"][37:65] = 0.54
        region = np.zeros((100, 100), dtype=bool)
        region[37:100] = True
        return base, m, region, "interface depth (65->75) and layer values changed"
    if name == "undulating":
        base = {k: np.zeros((100, 100), dtype=np.float64) for k in PCS_KEYS}
        x = np.arange(100, dtype=np.float64)[None, :]
        z = np.arange(100, dtype=np.float64)[:, None]
        if1 = 34.0 + 3.0 * np.sin(2.0 * np.pi * x / 100.0)
        if2 = 63.0 + 4.0 * np.sin(2.0 * np.pi * x / 100.0 + 0.7)
        top = z < if1
        mid = (z >= if1) & (z < if2)
        deep = z >= if2
        for k, (a, b, c) in zip(PCS_KEYS, ((0.20, 0.10, 0.10),
                                            (0.10, 0.15, 0.15),
                                            (0.50, 0.80, 0.80))):
            base[k] = np.where(top, a, np.where(mid, b, c)).astype(np.float64)
        # Note tuple ordering above fixed explicitly below
        base["phi"] = np.where(top, 0.20, np.where(mid, 0.10, 0.10)).astype(np.float64)
        # keep slightly varied undulating phi/cc values
        base["phi"] = np.clip(base["phi"] + 0.004 * np.sin(2*np.pi*z/80.0), *PCS_LIMITS[0])
        base["cc"] = np.where(top, 0.10, np.where(mid, 0.15, 0.15)).astype(np.float64)
        base["sw"] = np.where(top, 0.50, np.where(mid, 0.80, 0.80)).astype(np.float64)
        # use more standard values: top (.20,.10,.50), mid (.10,.15,.80)? swap phi values
        base["phi"] = np.where(top, 0.20, np.where(mid, 0.10, 0.10)).astype(np.float64)
        base["cc"] = np.where(top, 0.10, np.where(mid, 0.15, 0.15)).astype(np.float64)
        base["sw"] = np.where(top, 0.20, np.where(mid, 0.50, 0.80)).astype(np.float64)
        mon = {k: v.copy() for k, v in base.items()}
        r2 = (z - 48.0) ** 2 + (x - 55.0) ** 2
        g = np.exp(-r2 / (2.0 * 5.0 ** 2))
        mon["sw"] = np.clip(mon["sw"] + 0.18 * g, 0.0, 1.0)
        region = g > 0.05
        return base, mon, region, "laterally undulating background + Gaussian Sw anomaly"
    if name == "two_anomalies":
        base = {k: v.copy() for k, v in truth.items()}
        mon = {k: v.copy() for k, v in truth.items()}
        r1 = (zz - 30.0) ** 2 + (xx - 30.0) ** 2
        r2 = (zz - 58.0) ** 2 + (xx - 72.0) ** 2
        g1 = np.exp(-r1 / (2.0 * 5.0 ** 2))
        g2 = np.exp(-r2 / (2.0 * 6.0 ** 2))
        mon["sw"] = np.clip(mon["sw"] + 0.18 * g1 - 0.14 * g2, 0.0, 1.0)
        region = (g1 > 0.05) | (g2 > 0.05)
        return base, mon, region, "two Gaussian Sw anomalies: +0.18 at (z30,x30), -0.14 at (z58,x72)"
    raise ValueError(f"unknown scenario {name}")


class MonitorObjective:
    def __init__(self, wave, obs_base, obs_mon, cutoff, baseline_model, fixed_bg=True,
                 dd_weight=0.0, pure_dd=False, reg_l1=0.0, reg_tv=0.0,
                 pred_base_cached=None, tikhonov_x=0.01):
        self.wave = wave
        self.obs_base = np.asarray(obs_base, dtype=np.float32)
        self.obs_mon = np.asarray(obs_mon, dtype=np.float32)
        self.tikhonov_x = float(tikhonov_x)
        self.obs_diff = (self.obs_mon.astype(np.float64) -
                         self.obs_base.astype(np.float64)).astype(np.float32)
        self.cutoff = float(cutoff)
        self.lp = Lowpass(self.obs_base.shape[0], self.cutoff)
        self.fixed_bg = bool(fixed_bg)
        self.dd_weight = float(dd_weight)
        self.pure_dd = bool(pure_dd)
        self.reg_l1 = float(reg_l1)
        self.reg_tv = float(reg_tv)
        self.baseline = {k: np.asarray(baseline_model[k], dtype=np.float64).copy()
                         for k in PCS_KEYS}
        self.pred_base_cached = None if pred_base_cached is None else \
            np.asarray(pred_base_cached, dtype=np.float32)
        r_b = self.lp.apply(self.obs_base).astype(np.float64)
        r_m = self.lp.apply(self.obs_mon).astype(np.float64)
        r_d = self.lp.apply(self.obs_diff).astype(np.float64)
        self.E_base = max(float(np.sum(r_b * r_b)), 1e-30)
        self.E_mon = max(float(np.sum(r_m * r_m)), 1e-30)
        self.E_diff_raw = float(np.sum(r_d * r_d))
        # lower bound near noise floor for difference-energy denominator
        self.E_diff_floor = 1e-4 * max(self.E_base, self.E_mon, 1e-30)
        self.E_diff = max(self.E_diff_raw, self.E_diff_floor)
        self.nf = self.na = 0
        self.n_forward = 1 if self.fixed_bg else 2
        self.n_adjoint = 1 if self.fixed_bg else 2
        self.last = {}

    def unpack(self, x):
        x = np.asarray(x, dtype=np.float64)
        size = 10000
        if self.fixed_bg:
            if x.size != size:
                raise ValueError("fixed-bg objective expects 10000 delta variables")
            delta = x.reshape(100, 100)
            b0 = {k: self.baseline[k].copy() for k in PCS_KEYS}
            return b0, delta
        if x.size != 4 * size:
            raise ValueError("shared-bg objective expects 40000 variables")
        b = {"phi": x[0:size].reshape(100, 100).copy(),
             "cc": x[size:2*size].reshape(100, 100).copy(),
             "sw": x[2*size:3*size].reshape(100, 100).copy()}
        delta = x[3*size:4*size].reshape(100, 100).copy()
        return b, delta

    def pack(self, b, delta):
        if self.fixed_bg:
            return np.asarray(delta, dtype=np.float64).ravel()
        return np.concatenate([np.asarray(b[k], dtype=np.float64).ravel()
                               for k in PCS_KEYS] +
                              [np.asarray(delta, dtype=np.float64).ravel()])

    def bounds(self):
        if self.fixed_bg:
            return [(-1.0, 1.0)] * 10000
        lo, hi = [], []
        for i, k in enumerate(PCS_KEYS):
            lo_k, hi_k = PCS_LIMITS[i]
            lo.append(np.full(10000, lo_k)); hi.append(np.full(10000, hi_k))
        lo.append(np.full(10000, -1.0)); hi.append(np.full(10000, 1.0))
        return list(zip(np.concatenate(lo).tolist(), np.concatenate(hi).tolist()))

    def _smooth_penalty(self, model):
        f = self.tikhonov_x / (len(PCS_KEYS) * 100 * 99)
        val = 0.0
        grads = {}
        for k in PCS_KEYS:
            a = np.asarray(model[k], dtype=np.float64)
            dx = np.diff(a, axis=-1)
            val += 0.5 * f * float(np.sum(dx * dx))
            g = np.zeros_like(a)
            g[:, :-1] -= f * dx
            g[:, 1:] += f * dx
            grads[k] = g
        return float(val), grads

    def _reg(self, delta):
        val = 0.0
        grad = np.zeros_like(delta)
        n = delta.size
        if self.reg_l1 > 0:
            eps = 1e-6
            r = np.sqrt(delta * delta + eps * eps)
            val += self.reg_l1 * float(np.mean(r))
            grad += self.reg_l1 * (delta / r) / n
        if self.reg_tv > 0:
            eps = 1e-6
            # isotropic TV on the common (99 x 99) forward-difference grid
            dx = delta[1:, 1:] - delta[1:, :-1]
            dz = delta[1:, 1:] - delta[:-1, 1:]
            r = np.sqrt(dx * dx + dz * dz + eps * eps)
            val += self.reg_tv * float(np.mean(r))
            gx = dx / r
            gz = dz / r
            g = np.zeros_like(delta)
            g[1:, 1:] += gx; g[1:, :-1] -= gx
            g[1:, 1:] += gz; g[:-1, 1:] -= gz
            grad += self.reg_tv * g / r.size
        return float(val), grad

    def _raw_loss_grad(self, pred, obs):
        resid = (np.asarray(pred, dtype=np.float32) -
                 np.asarray(obs, dtype=np.float32)).astype(np.float32)
        r = self.lp.apply(resid).astype(np.float64)
        loss = 0.5 * float(np.sum(r * r))
        q = self.lp.apply(r.astype(np.float32)).astype(np.float64)
        return loss, q

    def _dd_loss_grad(self, pred_diff):
        resid = (np.asarray(pred_diff, dtype=np.float32) -
                 self.obs_diff).astype(np.float32)
        r = self.lp.apply(resid).astype(np.float64)
        loss = 0.5 * float(np.sum(r * r))
        q = self.lp.apply(r.astype(np.float32)).astype(np.float64)
        return loss, q

    def _grad_from_q(self, model, q):
        dv_grad = self.wave.gradient({"taux": (0.5 * q).astype(np.float32),
                                      "tauz": (0.5 * q).astype(np.float32)})
        gm = pcs_to_dv_coeff(model, C_MAIN, gradient=dv_grad)
        return {k: np.asarray(gm[k], dtype=np.float64) for k in PCS_KEYS}

    def fg(self, x):
        b, delta = self.unpack(x)
        # monitor model sw = clip(b_sw + delta, 0, 1)
        sw_raw = b["sw"] + delta
        mon_sw = np.clip(sw_raw, 0.0, 1.0)
        active = ((sw_raw > 0.0) & (sw_raw < 1.0)).astype(np.float64)
        mon_model = {"phi": b["phi"], "cc": b["cc"], "sw": mon_sw}
        if self.fixed_bg and self.pred_base_cached is not None:
            pred_base = self.pred_base_cached
        else:
            pred_base = pressure(self.wave, pcs_to_dv_coeff(b, C_MAIN)).copy()
            self.nf += 1
        pred_mon = pressure(self.wave, pcs_to_dv_coeff(mon_model, C_MAIN)).copy()
        self.nf += 1
        comps = {}
        loss_base_raw = q_base_total = None
        if not self.pure_dd:
            lb, qb = self._raw_loss_grad(pred_base, self.obs_base)
            lm, qm = self._raw_loss_grad(pred_mon, self.obs_mon)
            lb /= self.E_base; qb /= self.E_base
            lm /= self.E_mon; qm /= self.E_mon
            comps.update({"base_raw_norm": float(lb), "mon_raw_norm": float(lm),
                          "E_base": self.E_base, "E_mon": self.E_mon})
            q_base_total = 0.5 * qb
            q_mon_total = 0.5 * qm
            data_loss = 0.5 * lb + 0.5 * lm
        else:
            q_base_total = np.zeros_like(self.obs_base, dtype=np.float64)
            q_mon_total = np.zeros_like(self.obs_base, dtype=np.float64)
            data_loss = 0.0
        if self.pure_dd or self.dd_weight > 0:
            pred_diff = (pred_mon.astype(np.float64) -
                         pred_base.astype(np.float64)).astype(np.float32)
            ld, qd = self._dd_loss_grad(pred_diff)
            ld /= self.E_diff; qd /= self.E_diff
            w = 1.0 if self.pure_dd else self.dd_weight
            data_loss += w * ld
            q_mon_total = q_mon_total + w * qd
            q_base_total = q_base_total - w * qd
            comps.update({"dd_norm": float(ld), "dd_weight_effective": float(w),
                          "E_diff_raw": self.E_diff_raw,
                          "E_diff_used": self.E_diff,
                          "E_diff_floor": self.E_diff_floor,
                          "dd_floor_active": bool(self.E_diff_raw < self.E_diff_floor)})
        loss = float(data_loss)
        grad_delta = np.zeros((100, 100), dtype=np.float64)
        spen, sgrad = self._smooth_penalty(mon_model)
        loss += spen
        grad_phi = sgrad["phi"].copy()
        grad_cc = sgrad["cc"].copy()
        sw_smooth_grad = sgrad["sw"] * active
        if self.fixed_bg:
            gm = self._grad_from_q(mon_model, q_mon_total)
            self.na += 1
            grad_delta = gm["sw"] * active + sw_smooth_grad
        else:
            gb = self._grad_from_q(b, q_base_total)
            gm = self._grad_from_q(mon_model, q_mon_total)
            self.na += 2
            mon_sw_grad_b = gm["sw"] * active
            mon_sw_grad_d = gm["sw"] * active
            grad_phi = gb["phi"] + gm["phi"] + sgrad["phi"]
            grad_cc = gb["cc"] + gm["cc"] + sgrad["cc"]
            grad_bs = gb["sw"] + mon_sw_grad_b + sw_smooth_grad
            grad_delta = mon_sw_grad_d + sw_smooth_grad
        pv, pg = self._reg(delta)
        loss += pv
        grad_delta = grad_delta + pg
        comps["smooth_tikhonov"] = float(spen)
        comps["regularization"] = float(pv)
        if self.fixed_bg:
            grad = grad_delta.ravel()
        else:
            grad = np.concatenate([grad_phi.ravel(), grad_cc.ravel(),
                                   grad_bs.ravel(), grad_delta.ravel()])
        self.last = {"data": float(data_loss), "penalty": float(pv),
                     "components": comps,
                     "max_boundary_fraction": float(np.mean(active < 0.5))}
        if not np.isfinite(loss) or not np.isfinite(grad).all():
            raise FloatingPointError("nonfinite monitor objective")
        return loss, grad


def check_monitor_directional(obj, x, h_values=(3e-4, 1e-4), seed=9911):
    rng = np.random.default_rng(seed)
    loss, grad = obj.fg(x)
    rows = []
    groups = []
    if obj.fixed_bg:
        groups = [("delta", np.arange(0, 10000))]
    else:
        groups = [("phi", np.arange(0, 10000)),
                  ("cc", np.arange(10000, 20000)),
                  ("sw_baseline", np.arange(20000, 30000)),
                  ("delta", np.arange(30000, 40000))]
    for gname, idx in groups:
        v = rng.choice([-1.0, 1.0], size=idx.size)
        vfull = np.zeros_like(x); vfull[idx] = v / np.linalg.norm(v)
        exact = float(np.dot(grad, vfull))
        for h in h_values:
            if np.any(x + h * vfull < -1e9):
                continue
            fp, _ = obj.fg(x + h * vfull)
            fm, _ = obj.fg(x - h * vfull)
            fd = float((fp - fm) / (2.0 * h))
            rows.append({"group": gname, "h": float(h), "adjoint": exact,
                         "fd": fd,
                         "relative": abs(fd - exact) / max(abs(fd), abs(exact), 1e-15),
                         "sign_agree": bool(np.sign(fd) == np.sign(exact) or abs(fd) < 1e-15)})
    return {"checks": rows,
            "all_sign_agree": bool(all(r["sign_agree"] for r in rows)),
            "max_relative": float(max((r["relative"] for r in rows), default=0.0)),
            "objective": float(loss)}


def solve_monitor(obj, x0, bounds, iterations, log_prefix="", fixed_bg=True):
    t0 = perf_counter()
    x0 = np.asarray(x0, dtype=np.float64).copy()
    hist = {"evals": []}
    nf0, na0 = obj.nf, obj.na

    def fun(x):
        try:
            loss, grad = obj.fg(x)
        except FloatingPointError:
            hist["evals"].append({"rejected": True, "forward": obj.nf, "adjoint": obj.na})
            return 1e30, np.zeros_like(x)
        hist["evals"].append({"objective": float(loss),
                              "components": obj.last.get("components", {}),
                              "penalty": obj.last.get("penalty", 0.0),
                              "gradient_l2": float(np.linalg.norm(grad)),
                              "forward": obj.nf, "adjoint": obj.na})
        return float(loss), grad

    res = minimize(fun, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"maxiter": int(iterations), "maxls": 20,
                            "ftol": 1e-10, "gtol": 1e-9})
    # final value without adjoint by fg already at res.x? call fg once for details
    try:
        final_loss, _ = obj.fg(res.x)
    except FloatingPointError:
        final_loss = float(res.fun)
    return res.x, {
        "nit": int(res.nit), "nfev": int(res.nfev), "status": int(res.status),
        "message": str(res.message), "objective_initial": (
            hist["evals"][0]["objective"] if hist["evals"] else None),
        "objective_final": float(final_loss),
        "forward": int(obj.nf - nf0), "adjoint": int(obj.na - na0),
        "seconds": float(perf_counter() - t0),
        "evaluations": hist["evals"],
    }


def delta_metrics(delta, true_delta, region, extra_outside=True):
    delta = np.asarray(delta, dtype=np.float64)
    td = np.asarray(true_delta, dtype=np.float64)
    err = delta - td
    region = np.asarray(region, dtype=bool)
    out = {
        "whole_rmse": float(np.sqrt(np.mean(err ** 2))),
        "truth_delta_rms": float(np.sqrt(np.mean(td ** 2))),
        "truth_delta_max_abs": float(np.max(np.abs(td))),
        "estimate_delta_max_abs": float(np.max(np.abs(delta))),
        "truth_delta_mean": float(np.mean(td)),
        "estimate_delta_mean": float(np.mean(delta)),
        "relative_l2_whole": float(np.linalg.norm(err) /
                                   max(np.linalg.norm(td), 1e-30)),
        "relative_l2_region": float(np.linalg.norm(err[region]) /
                                    max(np.linalg.norm(td[region]), 1e-30))
        if region.any() else None,
        "n_region_truth": int(np.sum(np.abs(td) > 1e-4)),
    }
    if region.any():
        out.update({
            "region_rmse": float(np.sqrt(np.mean(err[region] ** 2))),
            "region_estimate_mean": float(np.mean(delta[region])),
            "region_truth_mean": float(np.mean(td[region])),
            "outside_region_rmse": float(np.sqrt(np.mean(err[~region] ** 2)))
            if (~region).any() else 0.0,
            "outside_region_estimate_max_abs": float(np.max(np.abs(delta[~region])))
            if (~region).any() else 0.0,
            "outside_region_estimate_rms": float(np.sqrt(np.mean(delta[~region] ** 2)))
            if (~region).any() else 0.0,
        })
    else:
        out.update({"region_rmse": None, "region_estimate_mean": None,
                    "region_truth_mean": None,
                    "outside_region_rmse": out["whole_rmse"],
                    "outside_region_estimate_max_abs": out["estimate_delta_max_abs"],
                    "outside_region_estimate_rms": float(np.sqrt(np.mean(delta ** 2)))})
    # anomaly localization for nonempty truth support
    if np.max(np.abs(td)) > 1e-12:
        out["anomaly"] = anomaly_stats(delta, td, region if region.any() else np.ones_like(region))
        if (~region).any():
            # outside-region max, peak location error per sign
            out["outside_region_abs_max"] = float(np.max(np.abs(delta[~region])))
            out["outside_region_rms"] = float(np.sqrt(np.mean(delta[~region] ** 2)))
    else:
        # negative control: false anomaly statistics over whole grid
        out["false_positive"] = {
            "estimate_max_abs": float(np.max(np.abs(delta))),
            "estimate_rms": float(np.sqrt(np.mean(delta ** 2))),
            "estimate_abs_mean": float(np.mean(np.abs(delta))),
            "estimate_peak_row_col": [int(np.unravel_index(np.argmax(np.abs(delta)),
                                                            delta.shape)[0]),
                                      int(np.unravel_index(np.argmax(np.abs(delta)),
                                                            delta.shape)[1])],
        }
    return out


def save_monitor_figure(out, delta_true, delta_est, region, title, baseline_truth,
                        baseline_est, monitor_truth=None, monitor_est=None):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2), layout="constrained")
    extent = (0, 1.0, 1.0, 0)
    vmax = max(float(np.max(np.abs(delta_true))),
               float(np.max(np.abs(delta_est))), 1e-12)
    for ax, arr, ttl in [
        (axes[0, 0], delta_true, "True ΔSw"),
        (axes[0, 1], delta_est, "Estimated ΔSw"),
        (axes[1, 0], delta_est - delta_true, "Error ΔSw"),
    ]:
        im = ax.imshow(arr, extent=extent, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       aspect="auto", interpolation="nearest")
        ax.set_title(ttl); ax.set_xlabel("X (km)"); ax.set_ylabel("Z (km)")
        fig.colorbar(im, ax=ax, shrink=.8)
    # center profile
    ax = axes[1, 1]
    z = np.arange(100) * DH
    ax.plot(delta_true[:, 50], z, "k-", label="True")
    ax.plot(delta_est[:, 50], z, "C0--", label="Estimated")
    ax.invert_yaxis(); ax.grid(alpha=.3)
    ax.set_title("ΔSw profile x=0.5 km"); ax.set_xlabel("ΔSw"); ax.set_ylabel("Depth (m)")
    ax.legend(fontsize=8)
    fig.suptitle(title)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=170)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--device", default="0:1")
    ap.add_argument("--baseline-checkpoint", type=Path, required=True)
    ap.add_argument("--baseline-label", default="baseline")
    ap.add_argument("--scenario", default="default",
                    choices=["default", "negative", "interface", "undulating",
                             "two_anomalies"])
    ap.add_argument("--schedule", default="10:10,20:10,25:10,35:10,40:10,55:10")
    ap.add_argument("--fixed-background", action="store_true")
    ap.add_argument("--dd-weight", type=float, default=0.0)
    ap.add_argument("--pure-dd", action="store_true")
    ap.add_argument("--reg-l1", type=float, default=0.0)
    ap.add_argument("--reg-tv", type=float, default=0.0)
    ap.add_argument("--support-reeval", action="store_true")
    ap.add_argument("--support-threshold-frac", type=float, default=0.1)
    ap.add_argument("--support-reg-scale", type=float, default=0.1)
    ap.add_argument("--noise-mode", default="clean", choices=["clean", "white", "colored"])
    ap.add_argument("--snr-db", type=float, default=30.0)
    ap.add_argument("--noise-seed-base", type=int, default=7000)
    ap.add_argument("--wavelet-mismatch-hz", type=float, default=0.0)
    ap.add_argument("--tikhonov-x", type=float, default=0.01)
    ap.add_argument("--fd-check", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs/round7/cache")
    args = ap.parse_args()
    if not args.label:
        args.label = args.out.name
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    sched = []
    for tok in args.schedule.split(","):
        if tok.strip():
            c, n = tok.strip().split(":")
            sched.append((float(c), int(n)))
    base_truth, mon_truth, region, scenario_desc = make_scenario(args.scenario)
    # save truth models
    save_arrays(out / "models.npz", **{
        **{f"pcs_bl_{k}": base_truth[k] for k in PCS_KEYS},
        **{f"pcs_ml_{k}": mon_truth[k] for k in PCS_KEYS},
        **{f"true_delta_sw": mon_truth["sw"] - base_truth["sw"]},
    })
    baseline_est = load_model_npz(args.baseline_checkpoint)
    local_params = dict(vars(args))
    for k in ("out", "baseline_checkpoint", "cache_dir"):
        local_params.pop(k, None)
    local_params["schedule"] = sched
    local_params["scenario_description"] = scenario_desc
    local_params["baseline_checkpoint"] = str(args.baseline_checkpoint)
    summary = {"label": args.label, "round": 9, "config": local_params,
               "baseline_checkpoint": str(args.baseline_checkpoint),
               "baseline_label": args.baseline_label,
               "truth_used_for": "synthesize observations and post-hoc scores/figures only",
               "bands": [], "complete": False}
    save_json(out / "monitor9_summary.json", summary)
    wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
        build_wave(args.device, fdom=30.0, duration=0.8)
    source.Ricker(30.0)
    obs_base_clean, meta_b = get_observations7(
        wave, source, base_truth, 30.0, 0.8, C_MAIN, args.cache_dir, verify=False)
    if args.wavelet_mismatch_hz and abs(args.wavelet_mismatch_hz) > 1e-12:
        fmon = 30.0 + float(args.wavelet_mismatch_hz)
        source.Ricker(fmon)
        obs_mon_clean, meta_m = get_observations7(
            wave, source, mon_truth, fmon, 0.8, C_MAIN, args.cache_dir, verify=False)
        source.Ricker(30.0)
        meta_m["wavelet_mismatch_requested_Hz"] = float(args.wavelet_mismatch_hz)
    else:
        obs_mon_clean, meta_m = get_observations7(
            wave, source, mon_truth, 30.0, 0.8, C_MAIN, args.cache_dir, verify=False)
    shot_ids = np.repeat(np.arange(7), 288)
    if args.noise_mode != "clean":
        obs_base, nb = add_noise_to_obs(
            obs_base_clean, shot_ids, mode=args.noise_mode, snr_db=args.snr_db,
            seed=args.noise_seed_base, holdout_shots=())
        obs_mon, nm = add_noise_to_obs(
            obs_mon_clean, shot_ids, mode=args.noise_mode, snr_db=args.snr_db,
            seed=args.noise_seed_base + 1000, holdout_shots=())
        noise_info = {"baseline": nb, "monitor": nm,
                      "independent_streams": True,
                      "seed_definition": "baseline seed_base, monitor seed_base+1000"}
    else:
        obs_base = obs_base_clean.astype(np.float32)
        obs_mon = obs_mon_clean.astype(np.float32)
        noise_info = {"mode": "clean", "dedicated_streams": True,
                      "seed_base": int(args.noise_seed_base)}
    # cache baseline raw prediction for fixed-background mode
    pred_base_raw_fixed = None
    if args.fixed_background:
        pred_base_raw_fixed = pressure(
            wave, pcs_to_dv_coeff(baseline_est, C_MAIN)).copy()
    # parameter vector init
    x0_b = {k: baseline_est[k].copy() for k in PCS_KEYS}
    delta0 = np.zeros((100, 100), dtype=np.float64)
    if args.fixed_background:
        x = delta0.ravel()
    else:
        x = np.concatenate([x0_b[k].ravel() for k in PCS_KEYS] + [delta0.ravel()])
    bounds = None
    # bounds built via prototype objective below per band; constant for all bands
    cache_fd = None
    model_base_final = x0_b
    delta_final = delta0
    for bi, (cutoff, nit) in enumerate(sched, 1):
        obj = MonitorObjective(
            wave, obs_base, obs_mon, cutoff, baseline_est,
            fixed_bg=args.fixed_background, dd_weight=args.dd_weight,
            pure_dd=args.pure_dd, reg_l1=args.reg_l1, reg_tv=args.reg_tv,
            pred_base_cached=pred_base_raw_fixed, tikhonov_x=args.tikhonov_x)
        if bounds is None:
            bounds = obj.bounds()
        if args.fd_check and bi == 1 and cache_fd is None:
            cache_fd = check_monitor_directional(obj, x)
        # compute metrics before
        b_before, d_before = obj.unpack(x)
        x, h = solve_monitor(obj, x, bounds, nit,
                             log_prefix=f"{args.label} b{bi}", fixed_bg=args.fixed_background)
        loss_end, _ = obj.fg(x)
        b_cur, d_cur = obj.unpack(x)
        row = {
            "band": bi, "cutoff_Hz": cutoff, "iterations_requested": nit,
            "iterations_nit": h["nit"], "status": h["status"],
            "message": h["message"],
            "objective_initial": h["objective_initial"],
            "objective_final": float(loss_end),
            "forward": int(h["forward"]), "adjoint": int(h["adjoint"]),
            "forward_including_check_and_final": int(obj.nf),
            "adjoint_including_check_and_final": int(obj.na),
            "seconds": h["seconds"],
            "components_final": obj.last.get("components", {}),
            "max_boundary_fraction": obj.last.get("max_boundary_fraction"),
            "delta_metrics_band": delta_metrics(d_cur, mon_truth["sw"] - base_truth["sw"],
                                                region),
        }
        summary["bands"].append(row)
        summary["complete"] = bool(bi == len(sched))
        save_json(out / "monitor9_summary.json", summary)
        save_arrays(out / f"band_{bi:02d}_model.npz",
                    **{f"bl_{k}": ({"phi": b_cur["phi"], "cc": b_cur["cc"],
                                    "sw": np.clip(b_cur["sw"] + d_cur, 0, 1)}[k])
                       for k in PCS_KEYS})
        save_arrays(out / f"band_{bi:02d}_delta.npz",
                    delta=d_cur, b_phi=b_cur["phi"], b_cc=b_cur["cc"], b_sw=b_cur["sw"])
        print(f"{args.label} band {bi} cutoff={cutoff:g} J={loss_end:.5e} "
              f"nit={h['nit']} d_rmse={row['delta_metrics_band']['whole_rmse']:.4f} "
              f"sec={h['seconds']:.1f}", flush=True)
        delta_final = d_cur
        model_base_final = b_cur
    # support-fixed amplitude re-evaluation (support from own estimate only)
    support_info = None
    if args.support_reeval:
        dd = np.asarray(delta_final, dtype=np.float64)
        thresh = float(args.support_threshold_frac) * max(float(np.max(np.abs(dd))), 1e-30)
        support = np.abs(dd) >= thresh
        # 1-cell dilation for boundary transition, still only estimate-derived
        from scipy.ndimage import binary_dilation
        support_d = binary_dilation(support, iterations=1)
        support_info = {"threshold_fraction_of_max": float(args.support_threshold_frac),
                        "threshold": float(thresh), "support_cells_before_dilation": int(support.sum()),
                        "support_cells_after_dilation": int(support_d.sum()),
                        "definition": "|delta_estimate| >= frac*max|delta_estimate| then 1-cell dilation; no truth"}
        # Optimize only delta inside support with weakened regularization;
        # outside support frozen at current values? use amplitude re-eval with support mask,
        # here set outside to 0 and optimize inside with reduced reg.
        delta_sup0 = np.where(support_d, dd, 0.0)
        # only optimize delta variables inside support, baseline frozen at current
        base_for_sup = {k: model_base_final[k].copy() for k in PCS_KEYS}
        pred_base_sup = pressure(wave, pcs_to_dv_coeff(base_for_sup, C_MAIN)).copy()
        active_idx = np.where(support_d.ravel())[0]
        x_sup = delta_sup0.ravel()[active_idx].copy()
        # build dummy global vector mapping? Use reduced objective wrapper via mask
        class MaskedObjective(MonitorObjective):
            def unpack(self, xs):
                xs = np.asarray(xs, dtype=np.float64)
                if xs.size == 10000:
                    return MonitorObjective.unpack(self, xs)
                full = np.zeros(10000, dtype=np.float64)
                full[active_idx] = xs
                return MonitorObjective.unpack(self, full)
            def fg(self, xs):
                full = np.zeros(10000, dtype=np.float64)
                full[active_idx] = np.asarray(xs, dtype=np.float64)
                loss, grad = MonitorObjective.fg(self, full)
                return loss, grad[active_idx]
            def bounds(self):
                return [(-1.0, 1.0)] * active_idx.size
        sup_rows = []
        for bi, (cutoff, nit) in enumerate(sched, 1):
            sobj = MaskedObjective(
                wave, obs_base, obs_mon, cutoff, base_for_sup,
                fixed_bg=True, dd_weight=args.dd_weight, pure_dd=args.pure_dd,
                reg_l1=args.reg_l1 * float(args.support_reg_scale),
                reg_tv=args.reg_tv * float(args.support_reg_scale),
                pred_base_cached=pred_base_sup, tikhonov_x=args.tikhonov_x)
            x_sup, h = solve_monitor(sobj, x_sup, sobj.bounds(), nit,
                                     log_prefix=f"{args.label} sup b{bi}", fixed_bg=True)
            full = np.zeros(10000); full[active_idx] = x_sup
            sup_rows.append({"band": bi, "cutoff_Hz": cutoff,
                             "iterations_nit": h["nit"],
                             "objective_final": h["objective_final"],
                             "forward": int(h["forward"] + 1),
                             "adjoint": int(h["adjoint"]),
                             "precomputed_base_forward": 1,
                             "seconds": h["seconds"]})
            delta_final = full.reshape(100, 100)
            print(f"{args.label} support band {bi} cutoff={cutoff:g} "
                  f"d_rmse={delta_metrics(delta_final, mon_truth['sw'] - base_truth['sw'], region)['whole_rmse']:.4f} "
                  f"sec={h['seconds']:.1f}", flush=True)
        support_info["bands"] = sup_rows
    # final metrics/models
    mon_model_final = {"phi": model_base_final["phi"],
                       "cc": model_base_final["cc"],
                       "sw": np.clip(model_base_final["sw"] + delta_final, 0, 1)}
    true_delta = mon_truth["sw"] - base_truth["sw"]
    met = delta_metrics(delta_final, true_delta, region)
    # residual metrics at final
    obj_final = MonitorObjective(
        wave, obs_base, obs_mon, sched[-1][0] if sched else 10.0, model_base_final,
        fixed_bg=True, dd_weight=args.dd_weight, pure_dd=args.pure_dd,
        tikhonov_x=args.tikhonov_x)
    # note: this objective treats model_base_final as baseline and delta=delta_final
    lf, _ = obj_final.fg(delta_final.ravel())
    summary.update({
        "noise": noise_info,
        "baseline_observation_meta": {k: meta_b.get(k) for k in
                                      ("fdom_Hz", "duration_s", "vp_mu_coeff_observation",
                                       "obs_sha256", "wavelet")},
        "monitor_observation_meta": {k: meta_m.get(k) for k in
                                     ("fdom_Hz", "duration_s", "vp_mu_coeff_observation",
                                      "obs_sha256", "wavelet", "wavelet_mismatch_requested_Hz")},
        "fd_check": cache_fd,
        "support_reeval": support_info,
        "final_delta_metrics": met,
        "baseline_est_metrics": full_metrics(baseline_est, base_truth)["summary"],
        "monitor_est_metrics": full_metrics(mon_model_final, mon_truth)["summary"],
        "final_objective_last_band": float(lf),
        "final_components": obj_final.last.get("components", {}),
        "forward_total": int(sum(b.get("forward_including_check_and_final", b["forward"])
                                 for b in summary["bands"]) +
                             sum(b["forward"] for b in (support_info or {}).get("bands", [])) +
                             (1 if pred_base_raw_fixed is not None else 0) +
                             1 + (1 if support_info else 0)),
        "adjoint_total": int(sum(b.get("adjoint_including_check_and_final", b["adjoint"])
                                 for b in summary["bands"]) +
                             sum(b["adjoint"] for b in (support_info or {}).get("bands", [])) + 1),
        "seconds_total": float(perf_counter() - t0),
        "complete": True,
    })
    save_arrays(out / "final_model.npz",
                **{f"bl_{k}": mon_model_final[k] for k in PCS_KEYS})
    save_arrays(out / "final_delta.npz", delta=delta_final,
                baseline_phi=model_base_final["phi"],
                baseline_cc=model_base_final["cc"],
                baseline_sw=model_base_final["sw"])
    save_json(out / "monitor9_summary.json", summary)
    save_monitor_figure(out / "figures" / "monitor9_delta", true_delta, delta_final,
                        region, f"{args.label} ({args.scenario}) ΔSw",
                        base_truth, baseline_est, mon_truth, mon_model_final)
    print(f"monitor done {args.label}: scenario={args.scenario} "
          f"d_rmse={met['whole_rmse']:.4f} rel_l2={met['relative_l2_whole']:.3f} "
          f"sec={summary['seconds_total']:.1f}", flush=True)


if __name__ == "__main__":
    main()
