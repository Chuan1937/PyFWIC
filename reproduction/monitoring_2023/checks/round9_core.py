#!/usr/bin/env python3
"""Round 9 shared spectral-compensation, objective, noise and solver utilities.

Truth usage: truth models are used only to synthesize observations and for
explicitly labelled post-hoc metrics.  Optimizers, weights, preprocessing,
windows, filters, noise-cap estimates, holdout masks and model-selection scores
never read truth layer values, interface rows or reservoir masks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import fft
from scipy.optimize import minimize
from scipy.signal import butter, sosfreqz

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import DT, DV_KEYS, PCS_KEYS, PCS_SCALE, save_arrays  # noqa: E402
from invert import pressure  # noqa: E402
from round5_pcs_chain import pcs_to_dv_coeff  # noqa: E402
from round6_core import (AdditiveGrid6, Grid6, basis_matrix, cosine_modes,  # noqa: E402
                         make_grid_from_token)

C_MAIN = 4.0 / 3.0
NS = 7
NR = 288


def next_fast_len(n):
    return int(fft.next_fast_len(int(n)))


def default_nfft(nt):
    # same default padding as invert.Lowpass / round8 SpectralWhiteningOperator
    return next_fast_len(int(nt) + 512)


def make_window(nt, taper_frac=0.0):
    """Symmetric Tukey-style cosine taper at both record ends."""
    frac = float(taper_frac)
    w = np.ones(int(nt), dtype=np.float32)
    if frac <= 0:
        return w
    n = int(round(frac * int(nt)))
    if n <= 0:
        return w
    n = min(n, int(nt) // 2)
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(n, dtype=np.float64) + 0.5) / n)
    w[:n] = ramp.astype(np.float32)
    w[-n:] = ramp[::-1].astype(np.float32)
    return w


def lowpass_response(nt, cutoff, nfft):
    sos = butter(3, float(cutoff), fs=1.0 / DT, output="sos")
    angular = 2.0 * np.pi * fft.rfftfreq(int(nfft))
    _, response = sosfreqz(sos, worN=angular)
    return (abs(response) ** 2).astype(np.float32)


def build_gain(source, nfft, cutoff, variant="deconv", eps=0.01, floor=0.01,
               cap=100.0, fmin=2.0, fmax_extra=2.0, source_weight=None):
    """Zero-phase frequency gain from the actual source amplitude spectrum.

    Variants
    --------
    raw      : 1
    sqrt     : 1/sqrt(max(a, floor))
    deconv   : 1/max(a, floor)                  (Round-8 d1 baseline)
    wiener   : a/(a^2 + eps^2)                  (regularised inverse amplitude)
    invsqrt  : 1/sqrt(a^2 + eps^2)              (regularised inverse sqrt power)
    where a = |rfft(source.w, nfft)| / max |rfft|.
    """
    w = np.asarray(source.w, dtype=np.float64)
    spec = np.abs(fft.rfft(w, n=nfft))
    spec = spec / max(float(spec.max()), 1e-30)
    freq = fft.rfftfreq(int(nfft), DT)
    gain = np.zeros_like(freq)
    if variant == "raw":
        gain[:] = 1.0
        raw = gain.copy()
    elif variant == "sqrt":
        raw = np.clip(1.0 / np.sqrt(np.maximum(spec, float(floor))), 0.0, float(cap))
    elif variant == "deconv":
        raw = np.clip(1.0 / np.maximum(spec, float(floor)), 0.0, float(cap))
    elif variant == "wiener":
        raw = np.clip(spec / (spec * spec + float(eps) ** 2), 0.0, float(cap))
    elif variant == "invsqrt":
        raw = np.clip(1.0 / np.sqrt(spec * spec + float(eps) ** 2), 0.0, float(cap))
    else:
        raise ValueError(f"unknown spectral variant {variant}")
    if variant == "raw":
        gain[:] = 1.0
    else:
        active = freq >= float(fmin)
        ramp = np.clip((freq - float(fmin)) / max(0.5 * float(fmin), 1e-12), 0.0, 1.0)
        gain[:] = raw * ramp
        if fmax_extra > 0:
            f_hi = float(cutoff) + float(fmax_extra)
            w_t = np.clip((f_hi - freq) / max(f_hi - float(cutoff), 1e-12), 0.0, 1.0)
            gain *= 0.5 - 0.5 * np.cos(np.pi * w_t)
    # record values of source spectrum and gain at fixed diagnostic frequencies
    diag_freqs = [0.0, 1.25, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 40.0, 55.0]
    diag = {}
    for f in diag_freqs:
        idx = int(np.argmin(np.abs(freq - f)))
        diag[f"{f:g}Hz"] = {"source_amp_norm": float(spec[idx]),
                           "gain": float(gain[idx])}
    meta = {
        "variant": variant, "eps": float(eps), "floor": float(floor),
        "cap": float(cap), "fmin": float(fmin), "fmax_extra": float(fmax_extra),
        "cutoff_Hz": float(cutoff), "nfft": int(nfft),
        "df_fft_Hz": float(1.0 / (int(nfft) * DT)),
        "nominal_independent_df_Hz": float(1.0 / (float(len(w)) * 0.0 + 0.0)) if False else None,
        "gain_min": float(gain.min()), "gain_max": float(gain.max()),
        "gain_median": float(np.median(gain)),
        "source_spec_max": float(spec.max()),
        "diagnostic_bins": diag,
    }
    return gain[:, None], meta


class Pipeline:
    """Exact linear residual pipeline with explicit reverse-order adjoint.

    Forward:  x --P(demean)--> x --W(window)--> x --L(zero-padded lowpass)-->
              x --S(zero-phase spectral gain)--> z
    Adjoint:  g --S--> g --L--> g --W--> g --P--> q
    L and S each zero-pad to the configured FFT length and truncate to nt,
    exactly as in invert.Lowpass / round6 SpectralWhiteningOperator.  The
    order and per-stage truncation are preserved in the adjoint.
    """

    def __init__(self, nt, cutoff, gain, variant="deconv", eps=0.01, floor=0.01,
                 cap=100.0, fmin=2.0, fmax_extra=2.0, taper_frac=0.0,
                 demean=False, nfft=None, source=None):
        self.nt = int(nt)
        self.cutoff = float(cutoff)
        self.nfft = int(nfft) if nfft is not None else default_nfft(self.nt)
        self.demean = bool(demean)
        self.taper_frac = float(taper_frac)
        self.window = make_window(self.nt, self.taper_frac)
        self.lp_gain = lowpass_response(self.nt, self.cutoff, self.nfft).astype(np.float64)
        if gain is None:
            if source is None:
                raise ValueError("Pipeline needs gain or source")
            gain, meta = build_gain(source, self.nfft, cutoff, variant, eps, floor,
                                    cap, fmin, fmax_extra)
            arr = np.asarray(gain, dtype=np.float64)
            self.gain = arr[:, 0] if (arr.ndim == 2 and arr.shape[1] == 1) else arr
            self.gain_meta = meta
        else:
            arr = np.asarray(gain, dtype=np.float64)
            self.gain = arr[:, 0] if (arr.ndim == 2 and arr.shape[1] == 1) else arr
            self.gain_meta = {"variant": variant, "eps": eps, "floor": floor,
                              "cap": cap, "fmin": fmin, "fmax_extra": fmax_extra,
                              "cutoff_Hz": self.cutoff, "nfft": self.nfft,
                              "gain_min": float(self.gain.min()),
                              "gain_max": float(self.gain.max()),
                              "gain_median": float(np.median(self.gain))}
        if self.gain.ndim == 1 and self.gain.shape[0] != self.nfft // 2 + 1:
            raise ValueError("spectral gain bin count mismatch")
        if self.gain.ndim == 2 and self.gain.shape[0] != self.nfft // 2 + 1:
            raise ValueError("spectral gain bin count mismatch")
        if not np.isfinite(self.gain).all() or np.any(self.gain < 0):
            raise ValueError("invalid spectral gain")
        self.npre = 0
        self.nfilt = 0

    def _apply_filter(self, data, gain):
        arr = np.asarray(data, dtype=np.float32)
        spec = fft.rfft(arr, n=self.nfft, axis=0)
        g = np.asarray(gain, dtype=np.float64)
        if g.ndim == 1:
            g = g[:, None]
        # explicit multiply, preserving float32 FFT complex precision like invert.py
        spec = (spec * g).astype(np.complex64)
        out = fft.irfft(spec, n=self.nfft, axis=0)[:self.nt]
        return np.asarray(out, dtype=np.float32)

    def preprocess(self, x):
        arr = np.asarray(x, dtype=np.float32)
        if self.demean:
            arr = (arr - arr.mean(axis=0, keepdims=True)).astype(np.float32)
        if self.taper_frac > 0:
            arr = (arr * self.window[:, None]).astype(np.float32)
        return arr

    def preprocess_adjoint(self, x):
        arr = np.asarray(x, dtype=np.float32)
        if self.taper_frac > 0:
            arr = (arr * self.window[:, None]).astype(np.float32)
        if self.demean:
            arr = (arr - arr.mean(axis=0, keepdims=True)).astype(np.float32)
        return arr

    def forward(self, x):
        self.npre += 1
        y = self.preprocess(x)
        y = self._apply_filter(y, self.lp_gain)
        y = self._apply_filter(y, self.gain)
        return y

    def adjoint(self, y):
        # reverse order: S^T (=S), L^T (=L), W, P
        g = self._apply_filter(y, self.gain)
        g = self._apply_filter(g, self.lp_gain)
        return self.preprocess_adjoint(g)


def make_grid_any(token, basis="linear", xi=0.1, beta=1.0):
    """Parse standard Grid6 tokens plus bg<z>_r<z>_x<modes> and per_<phi>,<cc>,<sw>."""
    token = str(token).strip()
    if token.startswith("bg"):
        # bg{nzb}_r{nzr}_x{nxm}
        parts = token.split("_")
        nzb = int(parts[0][2:])
        nzr = int(parts[1][1:])
        nxm = int(parts[2][1:])
        return AdditiveGrid6(nzb, nzr, nxm, xi=xi, beta=beta)
    if token.startswith("per_"):
        # per_<phi>[,|_|-]<cc>... vertical control counts; lateral 1
        import re
        nums = [int(x) for x in re.split(r"[,|_-]", token[4:]) if x.strip()]
        if len(nums) != 3:
            raise ValueError("per token needs three vertical counts")
        per = {k: f"1x{n}" for k, n in zip(PCS_KEYS, nums)}
        return make_grid_from_token("1x1", basis, xi, beta, per_param=per)
    return make_grid_from_token(token, basis, xi, beta)


def make_pcs_penalty(model, tikhonov_x=0.01):
    """Unified horizontal Tikhonov penalty over full 100x100 physical fields."""
    f = float(tikhonov_x) / (len(PCS_KEYS) * 100 * 99)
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


class Round9Objective:
    """Multi-component normalized waveform objective on a Grid6 model.

    Each component c has weight w_c, a Pipeline, and its own observed energy
    over training traces.  Data loss = sum_c w_c * 0.5 * sum_traces(mask * z_c^2)
    / E_c_train.  Gradient is assembled through the exact reverse adjoint of
    every component before a single adjoint wave propagation.
    """

    def __init__(self, grid, wave, obs, lin, mask=None, active_keys=None,
                 tikhonov_x=0.01, heldout_shots=(), extra_penalty=None):
        self.grid = grid
        self.wave = wave
        self.obs = np.asarray(obs, dtype=np.float32)
        self.cutoffs = [float(c) for c in lin]
        self.mask = (np.ones(self.obs.shape[1], dtype=np.float64) if mask is None
                     else np.asarray(mask, dtype=np.float64).ravel())
        if self.mask.size != self.obs.shape[1]:
            raise ValueError("mask size mismatch")
        self.tikhonov_x = float(tikhonov_x)
        self.heldout_shots = tuple(int(s) for s in heldout_shots)
        self.extra_penalty = extra_penalty
        self.nf = 0
        self.na = 0
        self.details = []
        self.comps = []
        self.weights = [1.0]
        self.lin_gain = []
        self.lin_variant = ["raw"]
        self.lin_meta = [{}]
        self.taper_frac = 0.0
        self.demean = False
        self.nfft = default_nfft(self.obs.shape[0])

    def _prepare_components(self):
        self.comps = []
        for ci, cutoff in enumerate(self.cutoffs):
            gain = self.lin_gain[ci]
            variant = self.lin_variant[ci]
            meta = self.lin_meta[ci]
            pipe = Pipeline(self.obs.shape[0], cutoff, gain, variant=variant,
                            taper_frac=float(getattr(self, "taper_frac", 0.0)),
                            demean=bool(getattr(self, "demean", False)),
                            nfft=int(getattr(self, "nfft", default_nfft(self.obs.shape[0]))))
            pipe.gain_meta = dict(meta)
            z_obs = pipe.forward(self.obs).astype(np.float64)
            E_train = float(np.sum(self.mask[None, :] * z_obs * z_obs))
            if not np.isfinite(E_train) or E_train <= 0:
                raise ValueError("nonpositive filtered observation energy on training traces")
            tw = self.mask / E_train
            # per-shot observed energy on training/heldout (post preprocessing/filter)
            self.comps.append({
                "weight": float(self.weights[ci]), "cutoff": float(cutoff),
                "variant": variant, "pipe": pipe, "meta": meta,
                "z_obs": z_obs.astype(np.float32), "E_train": E_train,
                "tw": tw, "gain": pipe.gain,
            })

    def set_linear(self, cutoffs, weights, gains, variants, metas,
                   taper_frac=0.0, demean=False, nfft=None):
        """(Re)configure objective components; used by continuum/mixed runs."""
        self.cutoffs = [float(c) for c in cutoffs]
        self.weights = [float(w) for w in weights]
        self.lin_gain = []
        for g in gains:
            a = np.asarray(g, dtype=np.float64)
            self.lin_gain.append(a[:, None] if a.ndim == 1 else a)
        self.lin_variant = list(variants)
        self.lin_meta = list(metas)
        self.taper_frac = float(taper_frac)
        self.demean = bool(demean)
        self.nfft = int(nfft) if nfft is not None else default_nfft(self.obs.shape[0])
        self._prepare_components()

    def predict_model(self, y):
        model = self.grid.expand_dict(y)
        dv = pcs_to_dv_coeff(model, C_MAIN)
        self.nf += 1
        pred = pressure(self.wave, dv)
        return model, dv, pred

    def data_loss_grad(self, pred):
        diff = np.asarray(pred, dtype=np.float32) - self.obs
        total_loss = 0.0
        q_total = np.zeros(self.obs.shape, dtype=np.float64)
        comp_details = []
        for c in self.comps:
            pipe = c["pipe"]
            z = pipe.forward(diff).astype(np.float64)
            data = 0.5 * float(np.sum(c["tw"][None, :] * z * z))
            total_loss += c["weight"] * data
            g_in = (c["tw"][None, :] * z).astype(np.float32)
            q = pipe.adjoint(g_in).astype(np.float64)
            q_total += c["weight"] * q
            comp_details.append({
                "cutoff_Hz": c["cutoff"], "variant": c["variant"],
                "weight": c["weight"], "data_unweighted": data,
                "weighted": c["weight"] * data, "E_train": c["E_train"],
                "z_obs_energy_mean": float(np.mean(c["z_obs"] ** 2)),
                "gain_max": c["meta"].get("gain_max"),
                "residual_energy": float(np.mean(z * z)),
                "filter": c["meta"],
            })
        self.details.append(comp_details)
        return float(total_loss), q_total, comp_details

    def penalty(self, model):
        val, grad = make_pcs_penalty(model, self.tikhonov_x)
        if self.extra_penalty is not None:
            pv, pg = self.extra_penalty(model)
            val += float(pv)
            for k in PCS_KEYS:
                grad[k] = grad[k] + np.asarray(pg[k], dtype=np.float64)
        return float(val), grad

    def value(self, y):
        model, dv, pred = self.predict_model(y)
        data, _, _ = self.data_loss_grad(pred)
        pen, _ = self.penalty(model)
        loss = data + pen
        if not np.isfinite(loss):
            raise FloatingPointError("nonfinite objective")
        return float(loss)

    def fg(self, y, need_grad=True):
        model, dv, pred = self.predict_model(y)
        data, q_total, cdet = self.data_loss_grad(pred)
        pen, grad_pen = self.penalty(model)
        loss = data + pen
        if not np.isfinite(loss) or not np.isfinite(q_total).all():
            raise FloatingPointError("nonfinite objective or adjoint source")
        if not need_grad:
            return float(loss), None, {"data": data, "penalty": pen}
        grad_dv = self.wave.gradient({
            "taux": (0.5 * q_total).astype(np.float32),
            "tauz": (0.5 * q_total).astype(np.float32)})
        self.na += 1
        grad_model = pcs_to_dv_coeff(model, C_MAIN, gradient=grad_dv)
        for k in PCS_KEYS:
            grad_model[k] = np.asarray(grad_model[k], dtype=np.float64) + grad_pen[k]
        grad_y = self.grid.transpose(grad_model)
        if not np.isfinite(grad_y).all():
            raise FloatingPointError("nonfinite gradient")
        return float(loss), grad_y, {"data": data, "penalty": pen,
                                     "components": cdet}

    def residual_total(self, y):
        """Vector r such that 0.5*||r||^2 equals full objective (data+penalty)."""
        model, dv, pred = self.predict_model(y)
        diff = np.asarray(pred, dtype=np.float32) - self.obs
        parts = []
        for c in self.comps:
            z = c["pipe"].forward(diff).astype(np.float64)
            # loss contribution = w * 0.5 * sum tw*z^2
            scale = np.sqrt(c["weight"] * c["tw"])[None, :]
            parts.append((scale * z).ravel())
        # penalty residual rows: 0.5*sum rp^2 = penalty
        f = self.tikhonov_x / (len(PCS_KEYS) * 100 * 99)
        sf = np.sqrt(max(f, 0.0))
        for k in PCS_KEYS:
            dx = np.diff(np.asarray(model[k], dtype=np.float64), axis=-1)
            parts.append((sf * dx).ravel())
        return np.concatenate(parts).astype(np.float64)

    def evaluate_traces(self, y, shot_ids=None):
        """Raw and filtered per-shot diagnostics without modifying adjoint counts."""
        model, dv, pred = self.predict_model(y)
        diff = np.asarray(pred, dtype=np.float32) - self.obs
        rows = []
        mask = self.mask
        for s in range(NS):
            sel = np.arange(self.obs.shape[1])[np.repeat(
                np.arange(NS), NR) == s]
            e_obs = float(np.sum(self.obs[:, sel].astype(np.float64) ** 2))
            e_res = float(np.sum(diff[:, sel].astype(np.float64) ** 2))
            row = {"shot": int(s), "train_fraction": float(mask[sel].mean()),
                   "raw_obs_energy": e_obs, "raw_residual_energy": e_res,
                   "raw_norm_l2": float(0.5 * e_res / max(e_obs, 1e-30))}
            for ci, c in enumerate(self.comps):
                z = c["pipe"].forward(diff[:, sel])
                eo = float(np.sum(c["z_obs"][:, sel].astype(np.float64) ** 2))
                ez = float(np.sum(z.astype(np.float64) ** 2))
                row[f"comp{ci}_{c['variant']}_norm_l2"] = float(
                    0.5 * ez / max(eo, 1e-30))
                row[f"comp{ci}_{c['variant']}_filt_obs_energy"] = eo
                row[f"comp{ci}_{c['variant']}_filt_res_energy"] = ez
            rows.append(row)
        return rows


def make_objective(grid, wave, obs, cutoff, variant="deconv", eps=0.01,
                   floor=0.01, cap=100.0, fmin=2.0, fmax_extra=2.0,
                   source=None, gain=None, gain_meta=None, taper_frac=0.0,
                   demean=False, nfft=None, mask=None, tikhonov_x=0.01,
                   weights=None, mixed_raw=False, heldout_shots=(),
                   extra_penalty=None):
    """Convenience constructor for one or mixed normalized components."""
    nfft = int(nfft) if nfft is not None else default_nfft(obs.shape[0])
    weights = [1.0] if weights is None else [float(w) for w in weights]
    comps_gain, comps_var, comps_meta = [], [], []
    if gain is not None:
        g, m = gain, dict(gain_meta or {})
        comps_gain.append(g); comps_var.append(variant); comps_meta.append(m)
    else:
        if source is None:
            raise ValueError("need source or gain")
        g, m = build_gain(source, nfft, cutoff, variant, eps, floor, cap, fmin, fmax_extra)
        comps_gain.append(g); comps_var.append(variant); comps_meta.append(m)
    if mixed_raw:
        if len(weights) == 1:
            lam = float(weights[0])
            weights = [lam, 1.0 - lam]
        elif len(weights) != 2:
            raise ValueError("mixed_raw requires one lambda or two weights")
        g0, m0 = build_gain(source, nfft, cutoff, "raw", eps, floor, cap, fmin, fmax_extra)
        comps_gain.append(g0); comps_var.append("raw"); comps_meta.append(m0)
    cutoffs = [float(cutoff)] * len(comps_gain)
    obj = Round9Objective(grid, wave, obs, cutoffs, mask=mask,
                          tikhonov_x=tikhonov_x, heldout_shots=heldout_shots,
                          extra_penalty=extra_penalty)
    if len(weights) != len(comps_gain):
        raise ValueError("component weight count mismatch")
    obj.set_linear(cutoffs, weights, [g if g.ndim == 2 else g[:, None] for g in comps_gain],
                   comps_var, comps_meta, taper_frac=taper_frac, demean=demean, nfft=nfft)
    return obj


def solve_lbfgs_traj(obj, y0, iterations, active_keys=None, save_steps=(),
                     out=None, step_prefix="iter", time_prefix="", log=False):
    """Bounded L-BFGS-B with optional subset freezing and same-trajectory saves."""
    y0 = np.asarray(y0, dtype=np.float64).copy()
    grid = obj.grid
    if active_keys is None or active_keys in ("all", ["all"]):
        active = list(PCS_KEYS)
    elif isinstance(active_keys, str):
        toks = [x.strip() for x in active_keys.split(",") if x.strip()]
        chosen = []
        for t in toks:
            if t == "all":
                chosen.extend(PCS_KEYS)
            elif t == "phi_cc":
                chosen.extend(["phi", "cc"])
            elif t == "phicc":
                chosen.extend(["phi", "cc"])
            elif t in PCS_KEYS:
                chosen.append(t)
            else:
                raise ValueError(f"invalid active key {t}")
        active = [k for k in PCS_KEYS if k in chosen]
    else:
        active = [k for k in PCS_KEYS if k in list(active_keys)]
    idx = np.concatenate([np.arange(y0.size)[grid.offsets[k]] for k in active]) \
        if active else np.arange(0)
    z0 = y0[idx].copy() if active else np.zeros(0)
    bounds = list(zip(grid.lo[idx].tolist(), grid.hi[idx].tolist())) if active else []
    save_steps = tuple(int(s) for s in save_steps)
    hist = {"evals": []}
    last = {"loss": None, "grad": None}
    it = {"n": 0}
    t0 = perf_counter()

    def unpack_z(z):
        y = y0.copy()
        if active:
            y[idx] = z
        return y

    def fg_z(z):
        y = unpack_z(z)
        try:
            loss, grad, detail = obj.fg(y)
        except FloatingPointError:
            if last["loss"] is None:
                raise
            hist["evals"].append({"rejected": True, "forward": obj.nf,
                                  "adjoint": obj.na})
            return 100.0 * last["loss"], last["grad"].copy()
        gz = np.asarray(grad[idx], dtype=np.float64) if active else np.zeros(0)
        last["loss"], last["grad"] = float(loss), gz.copy()
        hist["evals"].append({"objective": float(loss),
                              "data": detail["data"], "penalty": detail["penalty"],
                              "gradient_l2_active": float(np.linalg.norm(gz)),
                              "forward": obj.nf, "adjoint": obj.na})
        if log:
            print(f"{time_prefix} eval {len(hist['evals']):03d} J={loss:.6e} "
                  f"data={detail['data']:.4e} pen={detail['penalty']:.3e} "
                  f"|g|={np.linalg.norm(gz):.3e} fwd={obj.nf} adj={obj.na}",
                  flush=True)
        return float(loss), gz

    def callback(z):
        it["n"] += 1
        k = it["n"]
        if k in save_steps and out is not None:
            y = unpack_z(z)
            model = grid.expand_dict(y)
            save_arrays(Path(out) / f"{step_prefix}_{k:03d}_model.npz",
                        **{f"bl_{key}": model[key] for key in PCS_KEYS})
            save_arrays(Path(out) / f"{step_prefix}_{k:03d}_controls.npz",
                        y=np.asarray(y, dtype=np.float64))

    res = minimize(fg_z, z0, method="L-BFGS-B", jac=True, bounds=bounds,
                   callback=callback,
                   options={"maxiter": int(iterations), "maxls": 20,
                            "ftol": 1e-10, "gtol": 1e-9})
    y = unpack_z(res.x)
    try:
        end_loss, _, end_det = obj.fg(y, need_grad=False)
    except FloatingPointError:
        end_loss, end_det = float(res.fun), {}
    hist_out = {
        "active": active, "maxiter": int(iterations), "nit": int(res.nit),
        "nfev": int(res.nfev), "status": int(res.status),
        "message": str(res.message),
        "objective_initial": (hist["evals"][0]["objective"] if hist["evals"] else None),
        "objective_final": float(end_loss),
        "data_final": end_det.get("data"),
        "penalty_final": end_det.get("penalty"),
        "iterations_logged": len(hist["evals"]),
        "forward": obj.nf, "adjoint": obj.na,
        "seconds": float(perf_counter() - t0),
        "evaluations": hist["evals"],
        "saved_steps": list(save_steps),
    }
    return y, hist_out


def make_trace_mask(holdout_shots=()):
    """Boolean training mask over 7*288 traces; held-out shots zeroed."""
    ntr = NS * NR
    shot_ids = np.repeat(np.arange(NS), NR)
    mask = np.ones(ntr, dtype=np.float64)
    for s in holdout_shots:
        s = int(s)
        if not 0 <= s < NS:
            raise ValueError("bad holdout shot")
        mask[shot_ids == s] = 0.0
    return mask, shot_ids


def add_noise_to_obs(obs, shot_ids, mode="clean", snr_db=None, seed=9000,
                     holdout_shots=()):
    """Add independent per-shot white or low-frequency coloured noise.

    SNR definition: 10*log10(sum(clean^2)/sum(noise^2)) per shot, computed over
    all traces/receivers of that shot.  Training and held-out shots use
    disjoint deterministic random streams.  Coloured noise has white noise
    filtered in the frequency domain by amplitude 1/sqrt(f+0.5) below 12 Hz
    plus a gentle roll-off to keep it low-frequency dominated.
    """
    obs = np.asarray(obs, dtype=np.float32)
    if mode == "clean" or snr_db is None:
        return obs.copy(), {
            "mode": "clean", "snr_db": None, "definition": "no noise added",
            "seed": int(seed),
        }
    nt, ntr = obs.shape
    out = obs.copy()
    hold = set(int(s) for s in holdout_shots)
    rng = np.random.default_rng(int(seed))
    info = {"mode": mode, "snr_db": float(snr_db), "seed": int(seed),
            "definition": "per-shot 10log10(sum clean^2 / sum noise^2), "
                          "training and held-out shots independent",
            "colored_formula": "white noise * amplitude 1/sqrt(f+0.5Hz) * "
                               "lowpass-like 1/sqrt(1+(f/12Hz)^4), f>0.2Hz",
            "per_shot": []}
    for s in range(NS):
        sel = shot_ids == s
        clean = obs[:, sel].astype(np.float64)
        esig = float(np.sum(clean * clean))
        noise = rng.standard_normal(clean.shape)
        if mode == "colored":
            spec = np.fft.rfft(noise, axis=0)
            f = np.fft.rfftfreq(nt, DT)
            shape = np.zeros_like(f)
            active = f > 0.2
            shape[active] = (1.0 / np.sqrt(f[active] + 0.5)) / \
                            np.sqrt(1.0 + (f[active] / 12.0) ** 4)
            spec *= shape[:, None]
            noise = np.fft.irfft(spec, n=nt, axis=0)
        elif mode != "white":
            raise ValueError(f"unknown noise mode {mode}")
        en = float(np.sum(noise * noise))
        target = esig / (10.0 ** (float(snr_db) / 10.0))
        if en > 0:
            noise *= np.sqrt(target / en)
        noise32 = noise.astype(np.float32)
        out[:, sel] = (obs[:, sel].astype(np.float64) + noise).astype(np.float32)
        # spectral energy check
        nf = np.fft.rfft(noise32.astype(np.float64), axis=0)
        ff = np.fft.rfftfreq(nt, DT)
        pw = np.sum(np.abs(nf) ** 2, axis=1)
        tot = max(float(np.sum(pw)), 1e-30)
        info["per_shot"].append({
            "shot": int(s), "heldout": bool(s in hold),
            "clean_energy": esig, "noise_energy": float(np.sum(noise32.astype(np.float64) ** 2)),
            "realized_snr_db": float(10.0 * np.log10(esig / max(
                float(np.sum(noise32.astype(np.float64) ** 2)), 1e-30))),
            "noise_energy_fraction_below_10Hz": float(pw[ff <= 10.0].sum() / tot),
            "noise_spectral_centroid_Hz": float((ff * pw).sum() / tot),
        })
    return out, info


def raw_validation_error(wave, model, obs, holdout_shots, shot_ids=None):
    """Raw unweighted waveform misfit on held-out shots (selection metric)."""
    if shot_ids is None:
        shot_ids = np.repeat(np.arange(NS), NR)
    val_mask = np.isin(shot_ids, [int(s) for s in holdout_shots])
    if not val_mask.any():
        return {"available": False}
    pred = pressure(wave, pcs_to_dv_coeff(model, C_MAIN)).copy()
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(obs, dtype=np.float64)
    per_shot = []
    for s in holdout_shots:
        sel = shot_ids == int(s)
        eo = float(np.sum(np.asarray(obs, dtype=np.float64)[:, sel] ** 2))
        er = float(np.sum(diff[:, sel] ** 2))
        per_shot.append({"shot": int(s), "obs_energy": eo, "residual_energy": er,
                         "raw_norm_l2": float(0.5 * er / max(eo, 1e-30)),
                         "raw_rmse_amplitude": float(np.sqrt(er / max(sel.sum() * obs.shape[0], 1))) ,
                         "raw_relative_l2": float(np.sqrt(er / max(eo, 1e-30)))})
    er_val = float(np.sum(diff[:, val_mask] ** 2))
    eo_val = float(np.sum(np.asarray(obs, dtype=np.float64)[:, val_mask] ** 2))
    # Also training raw norm (diagnostic only, not used for selection).
    tr_mask = ~val_mask
    er_tr = float(np.sum(diff[:, tr_mask] ** 2))
    eo_tr = float(np.sum(np.asarray(obs, dtype=np.float64)[:, tr_mask] ** 2))
    return {
        "available": True, "holdout_shots": [int(s) for s in holdout_shots],
        "metric_definition": "raw unweighted waveform L2: 0.5*||pred-obs||^2/||obs_val||^2 "
                             "(held-out shots only; no lowpass, no spectral gain, no trace weights)",
        "val_raw_l2": float(0.5 * er_val), "val_obs_energy": eo_val,
        "val_raw_energy": er_val, "val_raw_norm_l2": float(0.5 * er_val / max(eo_val, 1e-30)),
        "val_raw_relative_l2": float(np.sqrt(er_val / max(eo_val, 1e-30))),
        "train_raw_relative_l2": float(np.sqrt(er_tr / max(eo_tr, 1e-30))),
        "per_shot": per_shot, "forward_validation": 1,
    }


def save_json(path, data):
    from round7_common import save_json as sj
    sj(path, data)
