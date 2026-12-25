#!/usr/bin/env python3
"""Shared Round 4 utilities for Layered PCS optimization.

Implements:
  * consistent unified objective (regularization denominator independent of the
    active parameter subset, equal to the original 3-parameter A-group objective),
  * staged L-BFGS-B optimization inside every frequency band,
  * fixed positive diagonal variable transforms (illumination, parameter range
    scaling, approximate pseudo-Hessian diagonal) with bounds transformed,
  * illumination extraction from the forward wavefield checkpoints.
"""
import os

import numpy as np
import pyopencl as cl

from PyFWI import acquisition
from PyFWI.wave_propagation import WavePropagator

from case import (DT, FDOM, PCS_KEYS, PCS_LIMITS, PCS_SCALE, DV_KEYS,
                  layered_models, pcs_to_dv)
from invert import Lowpass, pressure

BASE_WEIGHTS = {"phi": 1.0, "cc": 0.1, "sw": 1.0}


def build_wave(device, energy_balancing_kernel=False):
    """Build the fixed 7-shot Layered acquisition/wave propagator.

    energy_balancing_kernel=True compiles the PyFWI kernel with its
    pseudo-Hessian accumulation code enabled.  The Python attribute
    wave.energy_balancing is immediately set to False so returned gradients
    remain the standard raw adjoint gradients.
    """
    pcs, elastic, initial_pcs = layered_models()
    shape = pcs[0]["phi"].shape
    dh = 10.0
    parameters = {"dh": dh, "dt": DT, "t": 0.8, "fdom": FDOM, "sdo": 4,
                  "npml": 20, "pmlR": 1e-5, "pml_dir": 2, "rec_dis": dh,
                  "acq_type": 2, "seimogram_shape": "2d",
                  "energy_balancing": bool(energy_balancing_kernel)}
    ns = 7
    sources, receivers, nr_surface, nr_well = acquisition.acq_parameters(
        ns, dh, dh * shape[1], dh * shape[0], dh, parameters["sdo"], acq_type=2)
    sources[:, 0] = np.rint(sources[:, 0] / dh) * dh
    receivers[nr_well:nr_well + nr_surface, 1] -= 2 * dh
    source = acquisition.Source(sources, dh, DT)
    source.Ricker(FDOM)
    os.environ["PYOPENCL_CTX"] = device
    wave = WavePropagator(parameters, source, receivers, shape, components=0,
                          chpr=100, n_well_rec=nr_well)
    # Keep the compiled pseudo-Hessian kernel macro if requested, but use the
    # standard (unbalanced) adjoint gradient in gradient_reading().
    wave.energy_balancing = False
    return wave, pcs, elastic, initial_pcs, parameters, sources, receivers, nr_surface, nr_well, source


def make_initial(truth_pcs, uniform_pcs, mode="m0", value=0.0):
    """Construct starting PCS model for Round 4 runs."""
    if mode == "m0":
        return {k: np.asarray(uniform_pcs[k], dtype=np.float64).copy() for k in PCS_KEYS}
    if mode == "alpha":
        alpha = float(value)
        return {k: (1.0 - alpha) * np.asarray(uniform_pcs[k], dtype=np.float64)
                + alpha * np.asarray(truth_pcs[k], dtype=np.float64) for k in PCS_KEYS}
    if mode == "bg_alpha":
        alpha = float(value)
        return {
            "phi": (1.0 - alpha) * np.asarray(uniform_pcs["phi"], dtype=np.float64)
            + alpha * np.asarray(truth_pcs["phi"], dtype=np.float64),
            "cc": (1.0 - alpha) * np.asarray(uniform_pcs["cc"], dtype=np.float64)
            + alpha * np.asarray(truth_pcs["cc"], dtype=np.float64),
            "sw": np.asarray(uniform_pcs["sw"], dtype=np.float64).copy(),
        }
    if mode == "truth_phi_cc_uniform_sw":
        return {
            "phi": np.asarray(truth_pcs["phi"], dtype=np.float64).copy(),
            "cc": np.asarray(truth_pcs["cc"], dtype=np.float64).copy(),
            "sw": np.asarray(uniform_pcs["sw"], dtype=np.float64).copy(),
        }
    raise ValueError(f"unknown initial mode {mode}")


def elastic_from_pcs(model):
    dv = pcs_to_dv(model)
    vp = np.asarray(dv["vp"], dtype=np.float64)
    vs = np.asarray(dv["vs"], dtype=np.float64)
    rho = np.asarray(dv["rho"], dtype=np.float64)
    lam = rho * (vp * vp - 2.0 * vs * vs)
    mu = rho * vs * vs
    return lam, mu, rho


def elastic_sensitivities(model):
    """Central-difference derivatives d(lambda,mu,rho)/d(phi,cc,sw)."""
    sens = {k: {} for k in PCS_KEYS}
    for key in PCS_KEYS:
        idx = PCS_KEYS.index(key)
        lo, hi = PCS_LIMITS[idx]
        h = max(1e-5 * (hi - lo), 1e-6)
        plus = {**model, key: np.asarray(model[key], dtype=np.float64) + h}
        minus = {**model, key: np.asarray(model[key], dtype=np.float64) - h}
        lp, mp, rp = elastic_from_pcs(plus)
        lm, mm, rm = elastic_from_pcs(minus)
        sens[key]["lam"] = (lp - lm) / (2.0 * h)
        sens[key]["mu"] = (mp - mm) / (2.0 * h)
        sens[key]["rho"] = (rp - rm) / (2.0 * h)
    return sens


def fold_halo(arr, wave):
    """Same interior folding used by WavePropagator.gradient_reading."""
    if arr.shape[:2] != (wave.tnz, wave.tnx):
        return arr
    iz = np.clip(np.arange(wave.tnz, dtype=np.int32) - wave.npml, 0, wave.nz - 1)
    ix = np.clip(np.arange(wave.tnx, dtype=np.int32) - wave.npml, 0, wave.nx - 1)
    flat = (iz[:, None] * wave.nx + ix[None, :]).ravel()
    vals = arr.astype(np.float64).ravel()
    out = np.bincount(flat, weights=vals, minlength=wave.nz * wave.nx).reshape(wave.nz, wave.nx)
    return out.astype(np.float32)


def read_precond_buffers(wave):
    """Read pseudo-Hessian buffers (interior shape nz,nx)."""
    out = {}
    for name, attr in (("lam", wave.g_lam_precond_b),
                       ("mu", wave.g_mu_precond_b),
                       ("rho", wave.g_rho_precond_b)):
        raw = np.zeros((wave.tnz, wave.tnx), dtype=np.float32, order="C")
        cl.enqueue_copy(wave.queue, raw, attr)
        wave.queue.finish()
        out[name] = fold_halo(raw, wave)
    return out


def compute_illumination(wave, model_pcs):
    """Time integral of vx^2+vz^2 summed over shots, interior nz x nx."""
    # Forward call fills W_b checkpoints for the current model.
    pressure(wave, pcs_to_dv(model_pcs))
    wave.queue.finish()
    nt, ns = wave.nt, int(wave.ns)
    if wave.nchp != nt:
        raise RuntimeError(f"chpr=100 expected nchp=nt, got {wave.nchp} vs {nt}")
    illum = np.zeros((wave.nz, wave.nx), dtype=np.float64)
    tnz, tnx, npml = wave.tnz, wave.tnx, wave.npml
    nz, nx = wave.nz, wave.nx
    for key in ("vx", "vz"):
        raw = np.empty(nt * ns * tnz * tnx, dtype=np.float32)
        cl.enqueue_copy(wave.queue, raw, wave.W_b[key])
        wave.queue.finish()
        arr = raw.reshape(nt, ns, tnz, tnx)
        for start in range(0, nt, 64):
            block = arr[start:start + 64, :, npml:npml + nz, npml:npml + nx].astype(np.float64)
            illum += np.sum(block * block, axis=(0, 1))
        del raw, arr
    illum *= float(wave.dt)
    if not np.isfinite(illum).all() or illum.max() <= 0:
        raise FloatingPointError("non-finite or empty illumination")
    return illum


def prepare_band_preconditioner(variant, wave, model_at_band_start, obs, cutoff,
                                kernel_supports_hessian):
    """Build per-parameter positive diagonal scale maps for one frequency band.

    Returns (D_map, stats). D_k = BASE_WEIGHT_k * spatial/scalar factors.
    """
    shape = model_at_band_start["phi"].shape
    nz, nx = shape
    variant = variant.lower()
    D = {k: np.full(shape, np.sqrt(BASE_WEIGHTS[k]), dtype=np.float64) for k in PCS_KEYS}
    stats = {"variant": variant, "band_cutoff_Hz": float(cutoff), "factors": {}}
    need_illum = "illum" in variant
    need_hess = "hessian" in variant
    if need_hess and not kernel_supports_hessian:
        raise RuntimeError("hessian preconditioner requires energy_balancing_kernel=True wave")

    if need_hess:
        # One adjoint evaluation populates both forward W_b (illumination) and
        # the pseudo-Hessian buffers (kernel compiled with energy balancing).
        lowpass = Lowpass(obs.shape[0], cutoff)
        energy = float(np.linalg.norm(lowpass.apply(obs).astype(np.float64)) ** 2)
        weight = 1.0 / energy
        # data_term imports are local to avoid circular imports at module load
        from invert import data_term
        data_term(wave, model_at_band_start, obs, lowpass, weight)
        wave.queue.finish()
        if need_illum:
            # W_b now contains the forward field for this same model; extract
            # illumination without another forward run.
            illum = _illumination_from_filled_wave(wave)
        Hd = read_precond_buffers(wave)
        sens = elastic_sensitivities(model_at_band_start)
        H_pcs = {}
        for key in PCS_KEYS:
            H = (np.asarray(sens[key]["lam"], np.float64) ** 2) * Hd["lam"].astype(np.float64)
            H += (np.asarray(sens[key]["mu"], np.float64) ** 2) * Hd["mu"].astype(np.float64)
            H += (np.asarray(sens[key]["rho"], np.float64) ** 2) * Hd["rho"].astype(np.float64)
            H = np.maximum(H, 0.0)
            eps_h = 0.01 * float(np.mean(H)) if float(np.mean(H)) > 0 else 1.0
            w = 1.0 / np.sqrt(H + eps_h)
            med = float(np.median(w))
            w = w / med if med > 0 else w
            stats["factors"][key] = {
                "H_min": float(H.min()), "H_max": float(H.max()),
                "eps_h": float(eps_h), "w_min": float(w.min()),
                "w_median": float(np.median(w)), "w_max": float(w.max()),
            }
            D[key] *= w
    elif need_illum:
        illum = compute_illumination(wave, model_at_band_start)

    if need_illum:
        illum = np.asarray(illum, dtype=np.float64)
        imean = float(np.mean(illum))
        inorm = illum / imean
        eps = 0.01
        w = 1.0 / np.sqrt(inorm + eps)
        med = float(np.median(w))
        w = w / med if med > 0 else w
        stats["factors"]["illum"] = {
            "I_min": float(illum.min()), "I_mean": imean, "I_max": float(illum.max()),
            "eps": eps, "I_norm_min": float(inorm.min()), "I_norm_max": float(inorm.max()),
            "w_min": float(w.min()), "w_median": float(np.median(w)),
            "w_max": float(w.max()),
        }
        for key in PCS_KEYS:
            D[key] *= w

    if "paramscale" in variant:
        ranges = np.array([PCS_LIMITS[i][1] - PCS_LIMITS[i][0] for i in range(3)], dtype=np.float64)
        geo = float(np.exp(np.mean(np.log(ranges))))
        scales = ranges / geo
        stats["factors"]["paramscale"] = {
            "ranges": ranges.tolist(), "geometric_mean": geo,
            "scale_phi_cc_sw": scales.tolist(),
        }
        for i, key in enumerate(PCS_KEYS):
            D[key] *= scales[i]

    for key in PCS_KEYS:
        if not np.isfinite(D[key]).all() or np.any(D[key] <= 0):
            raise FloatingPointError(f"invalid preconditioner for {key}")
    stats["D_min"] = {k: float(D[k].min()) for k in PCS_KEYS}
    stats["D_median"] = {k: float(np.median(D[k])) for k in PCS_KEYS}
    stats["D_max"] = {k: float(D[k].max()) for k in PCS_KEYS}
    stats["D_top_mean"] = {k: float(np.mean(D[k][:37, :])) for k in PCS_KEYS}
    stats["D_middle_mean"] = {k: float(np.mean(D[k][37:65, :])) for k in PCS_KEYS}
    stats["D_deep_mean"] = {k: float(np.mean(D[k][65:, :])) for k in PCS_KEYS}
    return D, stats


def _illumination_from_filled_wave(wave):
    nt, ns = wave.nt, int(wave.ns)
    if wave.nchp != nt:
        raise RuntimeError(f"chpr=100 expected nchp=nt, got {wave.nchp} vs {nt}")
    illum = np.zeros((wave.nz, wave.nx), dtype=np.float64)
    tnz, tnx, npml = wave.tnz, wave.tnx, wave.npml
    nz, nx = wave.nz, wave.nx
    for key in ("vx", "vz"):
        raw = np.empty(nt * ns * tnz * tnx, dtype=np.float32)
        cl.enqueue_copy(wave.queue, raw, wave.W_b[key])
        wave.queue.finish()
        arr = raw.reshape(nt, ns, tnz, tnx)
        for start in range(0, nt, 64):
            block = arr[start:start + 64, :, npml:npml + nz, npml:npml + nx].astype(np.float64)
            illum += np.sum(block * block, axis=(0, 1))
        del raw, arr
    illum *= float(wave.dt)
    return illum


class BandObjective:
    """Unified objective in diagonal-transformed variables y (u = D * y)."""

    def __init__(self, wave, obs, model_start, active_keys, D_map, cutoff,
                 tikhonov_x=0.01, reg_scope="unified"):
        self.wave = wave
        self.obs = obs
        self.active = [k for k in PCS_KEYS if k in active_keys]
        self.shape = model_start["phi"].shape
        self.size = int(np.prod(self.shape))
        self.coeffs = {k: float(PCS_SCALE[PCS_KEYS.index(k)]) for k in PCS_KEYS}
        self.D = {k: np.asarray(D_map[k], dtype=np.float64) for k in self.active}
        self.D_flat = np.concatenate([self.D[k].ravel() for k in self.active])
        self.limits = {k: PCS_LIMITS[PCS_KEYS.index(k)] for k in PCS_KEYS}
        self.frozen = {k: np.asarray(model_start[k], dtype=np.float64).copy()
                       for k in PCS_KEYS if k not in self.active}
        self.shape = self.shape
        self.tikhonov_x = float(tikhonov_x)
        self.reg_scope = reg_scope
        self.lowpass = Lowpass(obs.shape[0], cutoff)
        self.energy = float(np.linalg.norm(self.lowpass.apply(obs).astype(np.float64)) ** 2)
        self.weight = 1.0 / self.energy
        self.n_evals = 0

    def pack(self, model):
        return np.concatenate([(np.asarray(model[k], dtype=np.float64)
                                / self.coeffs[k] / self.D[k]).ravel()
                               for k in self.active]).astype(np.float64)

    def bounds(self):
        lb, ub = [], []
        for k in self.active:
            lo, hi = self.limits[k]
            c = self.coeffs[k]
            lb.append((lo / (c * self.D[k])).ravel())
            ub.append((hi / (c * self.D[k])).ravel())
        lb = np.concatenate(lb)
        ub = np.concatenate(ub)
        return lb, ub

    def unpack(self, y):
        u_flat = self.D_flat * np.asarray(y, dtype=np.float64)
        u = u_flat.reshape(len(self.active), *self.shape)
        model = {k: np.asarray(v, dtype=np.float64) for k, v in self.frozen.items()}
        for i, k in enumerate(self.active):
            model[k] = u[i] * self.coeffs[k]
        return model, u

    def penalty(self, model):
        factor_full = self.tikhonov_x / (len(PCS_KEYS) * self.shape[0] * (self.shape[1] - 1))
        u_all = {k: np.asarray(model[k], dtype=np.float64) / self.coeffs[k] for k in PCS_KEYS}
        if self.reg_scope == "active":
            factor = self.tikhonov_x / (len(self.active) * self.shape[0] * (self.shape[1] - 1))
            penalty = 0.0
            grad_u = {}
            for k in self.active:
                arr = u_all[k]
                dx = np.diff(arr, axis=-1)
                penalty += 0.5 * factor * float(np.sum(dx ** 2))
                g = np.zeros_like(arr)
                g[:, :-1] -= factor * dx
                g[:, 1:] += factor * dx
                grad_u[k] = g
            return penalty, grad_u
        # Unified scope: denominator is always the full 3-parameter size.
        if len(self.active) == len(PCS_KEYS):
            grid = np.stack([u_all[k] for k in PCS_KEYS], axis=0)[None, ...]
            horizontal = np.diff(grid, axis=-1)
            penalty = 0.5 * factor_full * float(np.sum(horizontal ** 2))
            grad_grid = np.zeros_like(grid)
            grad_grid[..., :-1] -= factor_full * horizontal
            grad_grid[..., 1:] += factor_full * horizontal
            grad_u = {k: grad_grid[0, i] for i, k in enumerate(PCS_KEYS)}
            return float(penalty), grad_u
        penalty = 0.0
        grad_u = {k: np.zeros_like(u_all[k]) for k in self.active}
        for k in PCS_KEYS:
            arr = u_all[k]
            dx = np.diff(arr, axis=-1)
            penalty += 0.5 * factor_full * float(np.sum(dx ** 2))
            if k in grad_u:
                grad_conf = np.zeros_like(arr)
                grad_conf[:, :-1] -= factor_full * dx
                grad_conf[:, 1:] += factor_full * dx
                grad_u[k] = grad_conf
        return float(penalty), grad_u

    def evaluate(self, y, need_grad=True):
        """Evaluate J(y), grad_y and component diagnostics."""
        from invert import data_term
        model, _ = self.unpack(y)
        if not need_grad:
            calculated = pressure(self.wave, pcs_to_dv(model))
            residual = self.lowpass.apply(calculated - self.obs)
            data_loss = self.weight * 0.5 * float(
                np.dot(residual.ravel().astype(np.float64), residual.ravel()))
            penalty, _ = self.penalty(model)
            return float(data_loss + penalty), None, {
                "model": model, "data": float(data_loss), "penalty": float(penalty)}
        data_loss, grad_pcs = data_term(self.wave, model, self.obs,
                                         self.lowpass, self.weight)
        penalty, grad_pen_u = self.penalty(model)
        loss = float(data_loss + penalty)
        grad_u_blocks = []
        for k in self.active:
            c = self.coeffs[k]
            gu = grad_pcs[k] * c + grad_pen_u[k]
            grad_u_blocks.append(gu.ravel())
        grad_u = np.concatenate(grad_u_blocks)
        grad_y = grad_u * self.D_flat
        detail = {"model": model, "data": float(data_loss), "penalty": float(penalty),
                  "grad_u_l2": float(np.linalg.norm(grad_u)),
                  "grad_y_l2": float(np.linalg.norm(grad_y))}
        return loss, grad_y, detail


def unified_objective_value(wave, obs, model, cutoff, tikhonov_x=0.01):
    """Data + unified full 3-parameter regularization objective at a model."""
    lowpass = Lowpass(obs.shape[0], cutoff)
    energy = float(np.linalg.norm(lowpass.apply(obs).astype(np.float64)) ** 2)
    weight = 1.0 / energy
    calculated = pressure(wave, pcs_to_dv(model))
    residual = lowpass.apply(calculated - obs)
    data_loss = weight * 0.5 * float(np.dot(residual.ravel().astype(np.float64),
                                             residual.ravel()))
    shape = model["phi"].shape
    factor = tikhonov_x / (len(PCS_KEYS) * shape[0] * (shape[1] - 1))
    penalty = 0.0
    for k in PCS_KEYS:
        u = np.asarray(model[k], dtype=np.float64) / PCS_SCALE[PCS_KEYS.index(k)]
        dx = np.diff(u, axis=-1)
        penalty += 0.5 * factor * float(np.sum(dx ** 2))
    return float(data_loss + penalty), float(data_loss), float(penalty)
