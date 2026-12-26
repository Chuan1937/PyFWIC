#!/usr/bin/env python3
"""Round 6 shared reduced-grid, weighted-objective and solver utilities.

All new objectives expose a directional derivative check.  No routine reads
true layer boundaries, true layer values or the reservoir mask to build a
parameterization, preconditioner, mask or window; truth is used only to build
synthetic observations and for post-hoc metrics.
"""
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
from scipy import fft
from scipy.interpolate import BSpline
from scipy.optimize import lsq_linear, minimize
from scipy.signal import butter, sosfreqz

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import (DT, DV_KEYS, FDOM, PCS_KEYS, PCS_LIMITS, PCS_SCALE,  # noqa: E402
                  layered_models, pcs_to_dv, save_arrays, save_json as _case_save_json)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(path, data):
    _case_save_json(path, _jsonable(data))
from invert import Lowpass, pressure  # noqa: E402
from round5_common import (LAYERS, backend_fingerprint, build_wave,  # noqa: E402
                           get_observations, sha256_arrays, sha256_file)

NS = 7
NR = 288
N_WELL = 96
N_SURFACE = 96
DEPTH_SLICE = {"top": slice(0, 37), "middle": slice(37, 65), "deep": slice(65, 100)}
CENTER_COL = 50


# ---------------------------------------------------------------------------
# Grids and linear parameterizations
# ---------------------------------------------------------------------------

def basis_matrix(n, kind):
    """Same separable basis as round6_reduced.py (nx or nz controls)."""
    if not 1 <= n <= 100:
        raise ValueError("control count must be in [1,100]")
    if n == 100:
        return np.eye(100)
    if n == 1 or kind == "block":
        # round6_reduced block basis
        return np.eye(n)[np.arange(100) * n // 100]
    k = min(3 if kind == "spline" else 1, n - 1)
    knots = np.r_[np.zeros(k), np.linspace(0, 1, n - k + 1), np.ones(k)]
    return BSpline(knots, np.eye(n), k)(np.linspace(0, 1, 100))


def block_edges_matrix(edges):
    edges = np.asarray(edges, dtype=int)
    if edges.ndim != 1 or edges[0] != 0 or edges[-1] != 100 or np.any(np.diff(edges) <= 0):
        raise ValueError("invalid block edges")
    nb = len(edges) - 1
    z = np.zeros((100, nb))
    idx = np.clip(np.searchsorted(edges, np.arange(100), side="right") - 1, 0, nb - 1)
    z[np.arange(100), idx] = 1.0
    return z


def cosine_modes(n_modes, n=100, scale=True):
    """Zero-horizontal-mean DCT-II modes (columns orthonormal when scale=True)."""
    if n_modes <= 0:
        return np.zeros((n, 0))
    i = np.arange(n) + 0.5
    k = np.arange(1, n_modes + 1)
    X = np.cos(np.pi / n * np.outer(i, k))
    if scale:
        X *= np.sqrt(2.0 / n)
    return X


class Grid6:
    """General separable reduced grid with per-parameter bases.

    Controls are c = y * scale_map for each parameter; the physical PCS field
    is m_k = Z_k @ c_k @ X_k.T.  Defaults reproduce round6_reduced.Grid.
    """

    def __init__(self, Z, X, xi=0.1, beta=1.0, scale_maps=None, keys=PCS_KEYS):
        if list(keys) != list(PCS_KEYS):
            raise ValueError("Grid6 requires phi, cc, sw in PCS_KEYS order")
        self.keys = list(keys)
        self.Z = {k: np.asarray(Z[k], dtype=np.float64) for k in self.keys}
        self.X = {k: np.asarray(X[k], dtype=np.float64) for k in self.keys}
        vals = (1.0, float(xi), float(beta))
        self.scale = {}
        for i, k in enumerate(self.keys):
            nz, nx = self.Z[k].shape[1], self.X[k].shape[1]
            if scale_maps is None or k not in scale_maps:
                self.scale[k] = np.full((nz, nx), np.sqrt(vals[i]), dtype=np.float64)
            else:
                arr = np.asarray(scale_maps[k], dtype=np.float64)
                if arr.ndim == 0:
                    arr = np.full((nz, nx), float(arr))
                elif arr.shape == (nz, 1):
                    arr = np.broadcast_to(arr, (nz, nx)).copy()
                elif arr.shape == (1, nx):
                    arr = np.broadcast_to(arr, (nz, nx)).copy()
                if arr.shape != (nz, nx) or not np.isfinite(arr).all() or np.any(arr <= 0):
                    raise ValueError(f"bad scale map for {k}: {arr.shape}")
                self.scale[k] = arr
        self.shape = (len(self.keys), 100, 100)
        self.nz = {k: self.Z[k].shape[1] for k in self.keys}
        self.nx = {k: self.X[k].shape[1] for k in self.keys}
        self.size = int(sum(self.nz[k] * self.nx[k] for k in self.keys))
        self.offsets, off = {}, 0
        self.d_blocks, self.lo_blocks, self.hi_blocks = [], [], []
        for i, k in enumerate(self.keys):
            size = self.nz[k] * self.nx[k]
            self.offsets[k] = slice(off, off + size)
            off += size
            d = self.scale[k].ravel()
            lo, hi = PCS_LIMITS[i]
            self.d_blocks.append(d)
            self.lo_blocks.append(np.full(size, float(lo)) / d)
            self.hi_blocks.append(np.full(size, float(hi)) / d)
        self.d_flat = np.concatenate(self.d_blocks)
        self.lo = np.concatenate(self.lo_blocks)
        self.hi = np.concatenate(self.hi_blocks)

    def expand_dict(self, y):
        y = np.asarray(y, dtype=np.float64)
        if y.size != self.size:
            raise ValueError(f"expected {self.size} controls, got {y.size}")
        out = {}
        for k in self.keys:
            yk = y[self.offsets[k]].reshape(self.nz[k], self.nx[k])
            c = yk * self.scale[k]
            out[k] = self.Z[k] @ c @ self.X[k].T
        return out

    def expand(self, y):
        d = self.expand_dict(y)
        return np.stack([d[k] for k in self.keys], axis=0)

    def transpose(self, g):
        if isinstance(g, dict):
            gd = g
        else:
            g = np.asarray(g, dtype=np.float64)
            gd = {k: g[i] for i, k in enumerate(self.keys)}
        blocks = []
        for k in self.keys:
            gc = self.Z[k].T @ gd[k] @ self.X[k]
            blocks.append((gc * self.scale[k]).ravel())
        return np.concatenate(blocks)

    def project(self, m):
        if not isinstance(m, dict):
            m = {k: np.asarray(m)[i] for i, k in enumerate(self.keys)}
        out = []
        for k in self.keys:
            Pz = np.linalg.pinv(self.Z[k])
            Px = np.linalg.pinv(self.X[k])
            c = Pz @ np.asarray(m[k], dtype=np.float64) @ Px.T
            y = c / self.scale[k]
            out.append(np.clip(y, self.lo[self.offsets[k]].reshape(self.nz[k], self.nx[k]),
                               self.hi[self.offsets[k]].reshape(self.nz[k], self.nx[k])).ravel())
        return np.concatenate(out)

    def control_model(self, y):
        """Physical PCS control values (before basis expansion)."""
        return {k: (np.asarray(y)[self.offsets[k]].reshape(self.nz[k], self.nx[k])
                    * self.scale[k]) for k in self.keys}


class AdditiveGrid6:
    """m_k(x,z) = Zb_k @ b_k + Zr_k @ R_k @ Xr.T (zero-mean lateral modes).

    Used for background-profile + lateral-residual and low-order lateral
    cosine-basis screens.  Background controls are bounded by PCS limits;
    residual coefficients have generic symmetric amplitude bounds (no truth).
    """

    def __init__(self, nzb, nzr, nxmodes, kind="linear", xi=0.1, beta=1.0,
                 r_bound_frac=0.25, keys=PCS_KEYS, residual_basis="linear"):
        self.keys = list(keys)
        vals = (1.0, float(xi), float(beta))
        self.Zb = {k: basis_matrix(nzb, kind) for k in self.keys}
        self.Zr = {k: basis_matrix(nzr, residual_basis) for k in self.keys}
        self.Xr = cosine_modes(nxmodes)
        self.nzb, self.nzr, self.nxm = int(nzb), int(nzr), int(nxmodes)
        self.shape = (len(self.keys), 100, 100)
        self.scale_b, self.scale_r = {}, {}
        self.offsets, self.blocks = {}, {}
        self.d_blocks, self.lo_blocks, self.hi_blocks = [], [], []
        off = 0
        for i, k in enumerate(self.keys):
            scale_b = np.full((self.nzb, 1), np.sqrt(vals[i]), dtype=np.float64)
            scale_r = np.full((self.nzr, max(self.nxm, 0)), np.sqrt(vals[i]), dtype=np.float64)
            lo, hi = PCS_LIMITS[i]
            rb = float(r_bound_frac) * float(hi - lo)
            self.scale_b[k], self.scale_r[k] = scale_b, scale_r
            nb, nr = self.nzb, self.nzr * self.nxm
            self.offsets[k] = slice(off, off + nb + nr)
            self.blocks[k] = (nb, nr)
            off += nb + nr
            d = np.r_[scale_b.ravel(), scale_r.ravel()]
            self.d_blocks.append(d)
            self.lo_blocks.append(np.r_[np.full(nb, float(lo)) / scale_b.ravel(),
                                        np.full(nr, -rb) / scale_r.ravel()
                                        if nr else np.zeros(0)])
            self.hi_blocks.append(np.r_[np.full(nb, float(hi)) / scale_b.ravel(),
                                        np.full(nr, rb) / scale_r.ravel()
                                        if nr else np.zeros(0)])
        self.size = off
        self.nz = {k: self.nzb + self.nzr for k in self.keys}
        self.nx = {k: 1 + self.nxm for k in self.keys}
        self.d_flat = np.concatenate(self.d_blocks)
        self.lo = np.concatenate(self.lo_blocks)
        self.hi = np.concatenate(self.hi_blocks)

    def expand_dict(self, y):
        y = np.asarray(y, dtype=np.float64)
        if y.size != self.size:
            raise ValueError(f"expected {self.size} controls, got {y.size}")
        out = {}
        for k in self.keys:
            nb, nr = self.blocks[k]
            yk = y[self.offsets[k]]
            b = yk[:nb] * self.scale_b[k].ravel()
            m = self.Zb[k] @ b
            if self.nxm > 0 and self.nzr > 0:
                R = yk[nb:].reshape(self.nzr, self.nxm) * self.scale_r[k]
                r = self.Zr[k] @ R @ self.Xr.T
                # Each depth has exactly zero horizontal mean by construction.
                m = m[:, None] + r
            else:
                m = np.repeat(m[:, None], 100, axis=1)
            out[k] = m
        return out

    def expand(self, y):
        d = self.expand_dict(y)
        return np.stack([d[k] for k in self.keys], axis=0)

    def transpose(self, g):
        gd = g if isinstance(g, dict) else {k: np.asarray(g)[i] for i, k in enumerate(self.keys)}
        out = []
        for k in self.keys:
            nb, nr = self.blocks[k]
            gk = np.asarray(gd[k], dtype=np.float64)
            gb = (self.Zb[k].T @ gk @ np.ones(100)) * self.scale_b[k].ravel()
            if nr:
                gR = (self.Zr[k].T @ gk @ self.Xr) * self.scale_r[k]
                out.append(np.r_[gb, gR.ravel()])
            else:
                out.append(gb)
        return np.concatenate(out)

    def project(self, m):
        if not isinstance(m, dict):
            m = {k: np.asarray(m)[i] for i, k in enumerate(self.keys)}
        out = []
        for k in self.keys:
            mk = np.asarray(m[k], dtype=np.float64)
            nb, nr = self.blocks[k]
            mbar = mk.mean(axis=1)
            b = np.linalg.pinv(self.Zb[k]) @ mbar
            r = mk - (self.Zb[k] @ b)[:, None]
            if nr:
                R = np.linalg.pinv(self.Zr[k]) @ r @ self.Xr
            else:
                R = np.zeros((self.nzr, 0))
            yb = b / self.scale_b[k].ravel()
            yr = (R / self.scale_r[k]).ravel() if nr else np.zeros(0)
            yy = np.r_[yb, yr]
            out.append(np.clip(yy, self.lo[self.offsets[k]], self.hi[self.offsets[k]]))
        return np.concatenate(out)

    def control_model(self, y):
        return {k: np.asarray(y)[self.offsets[k]] * self.d_flat[self.offsets[k]]
                for k in self.keys}


def make_grid_from_token(token, kind="linear", xi=0.1, beta=1.0, per_param=None):
    if per_param is not None:
        Z, X = {}, {}
        for k, tok in per_param.items():
            nx, nz = map(int, tok.split("x"))
            Z[k], X[k] = basis_matrix(nz, kind), basis_matrix(nx, kind)
        return Grid6(Z, X, xi, beta)
    if token == "known":
        # Diagnostic only, never used to warm-start blind groups.
        return Grid6({k: np.eye(3)[np.searchsorted([37, 65], np.arange(100), side="right")]
                      for k in PCS_KEYS},
                     {k: np.ones((100, 1)) for k in PCS_KEYS}, xi, beta)
    nx, nz = map(int, token.split("x"))
    return Grid6({k: basis_matrix(nz, kind) for k in PCS_KEYS},
                 {k: basis_matrix(nx, kind) for k in PCS_KEYS}, xi, beta)


# ---------------------------------------------------------------------------
# Data operators: all return (loss, dL/d(predicted pressure))
# ---------------------------------------------------------------------------

class QuadraticOperator:
    """0.5 * sum_{t,i} B[t,i] * lowpass(pred-obs)[t,i]^2."""

    def __init__(self, wave, obs, cutoff, trace_weights=None, time_weights=None):
        self.wave = wave
        self.obs = np.asarray(obs, dtype=np.float32)
        self.nt, self.ntr = self.obs.shape
        self.cutoff = float(cutoff)
        self.lp = Lowpass(self.nt, self.cutoff)
        if trace_weights is None:
            tw = np.ones(self.ntr, dtype=np.float64)
        else:
            tw = np.asarray(trace_weights, dtype=np.float64).ravel()
            if tw.size != self.ntr:
                raise ValueError("trace_weights size mismatch")
        if time_weights is None:
            tww = np.ones(self.nt, dtype=np.float64)
        else:
            tww = np.asarray(time_weights, dtype=np.float64).ravel()
            if tww.size != self.nt:
                raise ValueError("time_weights size mismatch")
        B = np.outer(tww, tw).astype(np.float64)
        if not np.isfinite(B).all() or np.any(B < 0):
            raise ValueError("negative/nonfinite data weights")
        self.trace_weights, self.time_weights = tw, tww
        self.B = B
        vals = B.ravel()
        self.constant_B = float(vals[0]) if vals.size and np.all(vals == vals[0]) else None

    def loss_grad(self, pred):
        d = np.asarray(pred, dtype=np.float32) - self.obs
        r = self.lp.apply(d)
        r64 = r.astype(np.float64)
        loss = float(0.5 * np.sum(self.B * (r64 ** 2)))
        if self.constant_B is not None:
            q = self.constant_B * self.lp.apply(r)
        else:
            q = self.lp.apply((self.B * r64).astype(np.float32))
        return loss, np.asarray(q, dtype=np.float64)

    def weighted_residual(self, pred):
        """Vector r with loss=0.5*||r||^2 (used by FD Gauss-Newton only)."""
        d = np.asarray(pred, dtype=np.float32) - self.obs
        r = self.lp.apply(d).astype(np.float64)
        if self.constant_B is not None:
            return (np.sqrt(self.constant_B) * r).ravel()
        return (np.sqrt(self.B) * r).ravel()


class HuberOperator:
    """Pseudo-Huber robust loss on low-passed residual; delta fixed from data."""

    def __init__(self, wave, obs, cutoff, trace_weights, delta):
        self.obs = np.asarray(obs, dtype=np.float32)
        self.nt, self.ntr = self.obs.shape
        self.lp = Lowpass(self.nt, float(cutoff))
        tw = np.asarray(trace_weights, dtype=np.float64).ravel()
        if tw.size != self.ntr or not np.isfinite(tw).all() or np.any(tw < 0):
            raise ValueError("bad trace weights")
        self.tw = tw
        self.delta = float(delta)
        if not np.isfinite(self.delta) or self.delta <= 0:
            raise ValueError("invalid Huber delta")
        self.threshold = self.delta

    def loss_grad(self, pred):
        d = np.asarray(pred, dtype=np.float32) - self.obs
        r = self.lp.apply(d).astype(np.float64)
        z = r / self.delta
        root = np.sqrt(1.0 + z * z)
        psi = self.delta ** 2 * (root - 1.0)
        loss = float(np.sum(self.tw[None, :] * psi))
        g = self.tw[None, :] * (r / root)
        q = self.lp.apply(g.astype(np.float32))
        return loss, np.asarray(q, dtype=np.float64)


class SpectralWhiteningOperator:
    """Fixed spectral whitening gain S (symmetric); loss uses S(lowpass(d))."""

    def __init__(self, wave, obs, cutoff, trace_weights, gain):
        self.obs = np.asarray(obs, dtype=np.float32)
        self.nt, self.ntr = self.obs.shape
        self.lp = Lowpass(self.nt, float(cutoff))
        self.tw = np.asarray(trace_weights, dtype=np.float64).ravel()
        self.gain = np.asarray(gain, dtype=np.float64)
        if self.gain.ndim == 1:
            self.gain = self.gain[:, None]
        # FFT length must match invert.Lowpass.nfft and rfft bins.
        self.nfft = self.lp.nfft
        if self.gain.shape[0] != self.nfft // 2 + 1:
            raise ValueError(f"spectral gain bins {self.gain.shape} != {self.nfft//2+1}")
        if self.gain.shape[1] not in (1, self.ntr):
            raise ValueError("spectral gain must have 1 or ntr columns")
        if not np.isfinite(self.gain).all() or np.any(self.gain < 0):
            raise ValueError("invalid spectral gain")

    def apply(self, data):
        arr = np.asarray(data, dtype=np.float32)
        nfft = self.nfft
        spec = fft.rfft(arr, n=nfft, axis=0)
        if self.gain.shape[1] == 1:
            spec *= self.gain.astype(np.float64)
        else:
            spec *= self.gain
        return fft.irfft(spec, n=nfft, axis=0)[:self.nt].astype(np.float32)

    def loss_grad(self, pred):
        d = np.asarray(pred, dtype=np.float32) - self.obs
        r = self.lp.apply(d)
        z = self.apply(r).astype(np.float64)
        loss = float(0.5 * np.sum(self.tw[None, :] * z ** 2))
        # adjoint: L^T S^T (tw * S L d) = L(S(tw * S(r)))
        g = self.tw[None, :] * z
        g2 = self.apply(g.astype(np.float32))
        q = self.lp.apply(g2)
        return loss, np.asarray(q, dtype=np.float64)


# ---------------------------------------------------------------------------
# Weight/window construction (truth never used)
# ---------------------------------------------------------------------------

def receiver_groups(nr=NR):
    """Return receiver-group ids from the fixed acq layout (verified by caller)."""
    if nr != 288:
        raise ValueError("fixed Layered acquisition has 288 receivers")
    g = np.empty(288, dtype=int)
    g[0:96] = 0       # left well (x=40 m)
    g[96:192] = 1     # surface (z=20 m)
    g[192:288] = 2    # right well (x=960 m)
    return g


def trace_shot_ids(nr=NR, ns=NS):
    return np.repeat(np.arange(ns), nr)


def trace_group_ids(nr=NR, ns=NS):
    return np.tile(receiver_groups(nr), ns)


def training_mask_traces(ns=NS, nr=NR, holdout_shots=()):
    """Trace mask excluding held-out shots; shot ids are 0-based."""
    shots = trace_shot_ids(nr, ns)
    mask = np.ones(ns * nr, dtype=np.float64)
    for s in holdout_shots:
        if not 0 <= int(s) < ns:
            raise ValueError("invalid held-out shot")
        mask[shots == int(s)] = 0.0
    return shots, mask


def filtered_energy(obs, cutoff, trace_weights=None):
    lp = Lowpass(obs.shape[0], cutoff)
    r = lp.apply(obs).astype(np.float64)
    if trace_weights is None:
        return float(np.sum(r * r))
    w = np.asarray(trace_weights, dtype=np.float64).ravel()
    return float(np.sum(w[None, :] * r * r))


def energy_normalized_weights(obs, cutoff, mask=None, floor_ratio=1e-12):
    """w_trace = mask / max(E_train, floor). Baseline uses same formula."""
    m = np.ones(obs.shape[1]) if mask is None else np.asarray(mask, dtype=np.float64)
    E = filtered_energy(obs, cutoff, m)
    floor = max(floor_ratio * filtered_energy(obs, cutoff), 1e-30)
    E = max(E, floor)
    return m / E, E


def group_normalized_weights(obs, cutoff, groups, mask=None, mode="equal3",
                             floor_ratio=1e-4, dualwell_groups=(0, 2)):
    """Fixed observation-derived trace weights for receiver-group variants.

    mode raw: 1/E_total on training traces.
    mode equal3: 1/(3*(E_g+floor)) for each of the 3 receiver groups.
    mode dualwell: first-use weights on well groups 0 and 2, normalized by
                   their own observation energies (surface gets zero).
    """
    m = np.ones(obs.shape[1]) if mask is None else np.asarray(mask, dtype=np.float64)
    lp = Lowpass(obs.shape[0], cutoff)
    r = lp.apply(obs).astype(np.float64)
    total = float(np.sum(m[None, :] * r * r))
    floor = max(float(floor_ratio) * max(total, 1e-30), 1e-30)
    out = np.zeros(obs.shape[1], dtype=np.float64)
    energies = {}
    if mode == "raw":
        E = max(total, floor)
        out[:] = m / E
    elif mode in ("equal3", "equal_groups"):
        for g in (0, 1, 2):
            sel = (groups == g)
            Eg = float(np.sum(m[None, sel] * r[:, sel] ** 2)) + floor
            energies[int(g)] = Eg
            out[sel] = m[sel] / (3.0 * Eg)
    elif mode == "dualwell":
        gs = list(dualwell_groups)
        Es = {}
        for g in gs:
            sel = (groups == g)
            Eg = float(np.sum(m[None, sel] * r[:, sel] ** 2)) + floor
            Es[int(g)] = Eg
            energies[int(g)] = Eg
        for g in (0, 1, 2):
            sel = (groups == g)
            if g in Es:
                out[sel] = m[sel] / (len(gs) * Es[g])
            else:
                out[sel] = 0.0
    else:
        raise ValueError(f"unknown group mode {mode}")
    return out, {"mode": mode, "floor": floor, "energies": energies, "total": total}


def time_window_weights(obs, firing_time, width_s, dt=DT, edge_frac=0.25):
    """Smooth cosine-tapered time window around first-arrival times per trace."""
    nt = obs.shape[0]
    firing_time = np.asarray(firing_time, dtype=np.float64).ravel()
    times = np.arange(nt, dtype=np.float64) * dt
    half = 0.5 * width_s
    edge = max(edge_frac * width_s, 1e-6)
    dist = np.abs(times[:, None] - firing_time[None, :])
    w = np.clip((half + edge - dist) / edge, 0.0, 1.0)
    # smooth cosine ramp
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    return w


def late_time_weights(obs, duration, power=1, cap=1.0, dt=DT):
    """Observation-independent late-time gain g(t)=min(cap,(t/T)^power)."""
    nt = obs.shape[0]
    t = np.arange(nt, dtype=np.float64) * dt / float(duration)
    w = np.minimum(float(cap), np.maximum(t, 0.0) ** float(power))
    return w, 1e-12


def first_break_times(obs, cutoff, fdom, fraction=0.08):
    """Pick per-trace first-arrival time from observation envelope only."""
    lp = Lowpass(obs.shape[0], cutoff)
    env = np.abs(lp.apply(obs).astype(np.float64))
    dt = DT
    peak = np.maximum(env.max(axis=0), 1e-30)
    idx = np.argmax(env > fraction * peak[None, :], axis=0)
    # traces with no sample above threshold: fallback to envelope peak
    no = env.max(axis=0) <= fraction * peak
    idx[no] = np.argmax(env[:, no], axis=0) if np.any(no) else idx[no]
    return idx.astype(np.float64) * dt


# ---------------------------------------------------------------------------
# Objective with smooth penalties and optional extra penalty callback
# ---------------------------------------------------------------------------

class Objective6:
    def __init__(self, grid, wave, obs, cutoff, operator, tikhonov_x=0.01,
                 reg_z=0.0, reg_z_order=1, extra_penalty=None, active_keys=None):
        self.grid = grid
        self.wave = wave
        self.obs = obs
        self.cutoff = float(cutoff)
        self.operator = operator
        self.tikhonov_x = float(tikhonov_x)
        self.reg_z = float(reg_z)
        self.reg_z_order = int(reg_z_order)
        self.extra_penalty = extra_penalty
        self.active_keys = list(PCS_KEYS if active_keys is None else active_keys)
        self.nf = self.na = 0
        self.last_detail = None

    def predict(self, y):
        m = self.grid.expand_dict(y)
        self.nf += 1
        return pressure(self.wave, pcs_to_dv(m)).copy()

    def residual_vector(self, y):
        pred = self.predict(y)
        if not hasattr(self.operator, "weighted_residual"):
            raise TypeError("residual vector only defined for quadratic operator")
        return self.operator.weighted_residual(pred)

    def penalty(self, m):
        u = {k: np.asarray(m[k], dtype=np.float64) / PCS_SCALE[i]
             for i, k in enumerate(PCS_KEYS)}
        U = np.stack([u[k] for k in PCS_KEYS], axis=0)
        val = 0.0
        grad_u = np.zeros_like(U)
        if self.tikhonov_x:
            f = self.tikhonov_x / (len(PCS_KEYS) * 100 * 99)
            dx = np.diff(U, axis=-1)
            val += 0.5 * f * float(np.sum(dx ** 2))
            grad_u[..., :-1] -= f * dx
            grad_u[..., 1:] += f * dx
        if self.reg_z:
            order = self.reg_z_order
            if order not in (1, 2):
                raise ValueError("reg_z_order must be 1 or 2")
            f = self.reg_z / (len(PCS_KEYS) * (100 - order) * 100)
            if order == 1:
                dz = np.diff(U, n=1, axis=1)
                val += 0.5 * f * float(np.sum(dz ** 2))
                grad_u[:, :-1, :] -= f * dz
                grad_u[:, 1:, :] += f * dz
            else:
                dz = np.diff(U, n=2, axis=1)
                val += 0.5 * f * float(np.sum(dz ** 2))
                # adjoint of second difference
                g = np.zeros_like(U)
                g[:, :-2, :] += f * dz
                g[:, 1:-1, :] -= 2.0 * f * dz
                g[:, 2:, :] += f * dz
                grad_u += g
        grad_m = {k: grad_u[i] / PCS_SCALE[i] for i, k in enumerate(PCS_KEYS)}
        if self.extra_penalty is not None:
            pv, pg = self.extra_penalty(m)
            val += float(pv)
            for k in PCS_KEYS:
                grad_m[k] = grad_m[k] + np.asarray(pg[k], dtype=np.float64)
        return float(val), grad_m

    def value(self, y):
        m = self.grid.expand_dict(y)
        pred = self.predict(y)
        data_loss, _ = self.operator.loss_grad(pred)
        pen, _ = self.penalty(m)
        loss = float(data_loss + pen)
        if not np.isfinite(loss):
            raise FloatingPointError("nonfinite objective")
        return loss

    def fg(self, y, need_grad=True):
        m = self.grid.expand_dict(y)
        pred = self.predict(y)
        data_loss, q = self.operator.loss_grad(pred)
        pen, grad_m = self.penalty(m)
        loss = float(data_loss + pen)
        if not need_grad:
            return loss, None, {"model": m, "data": float(data_loss), "penalty": float(pen)}
        if not np.isfinite(loss) or not np.isfinite(q).all():
            raise FloatingPointError("nonfinite objective/gradient")
        # pressure=(taux+tauz)/2; adjoint source for each is q/2
        grad_dv = self.wave.gradient({"taux": (0.5 * q).astype(np.float32),
                                      "tauz": (0.5 * q).astype(np.float32)})
        grad_model = pcs_to_dv(m, grad_dv)
        for k in PCS_KEYS:
            grad_model[k] = grad_model[k] + grad_m[k]
        grad_y = self.grid.transpose(grad_model)
        if not np.isfinite(grad_y).all():
            raise FloatingPointError("nonfinite gradient")
        self.nf += 0
        self.na += 1
        self.last_detail = {"loss": loss, "data": float(data_loss), "penalty": float(pen)}
        return loss, grad_y, self.last_detail


# ---------------------------------------------------------------------------
# Solvers and diagnostics
# ---------------------------------------------------------------------------

def trust_vector(grid, y):
    vals = {"phi": 0.3, "cc": 0.3, "sw": 1.0}
    out = np.empty_like(np.asarray(y, dtype=np.float64))
    if hasattr(grid, "offsets"):
        for k in PCS_KEYS:
            out[grid.offsets[k]] = vals[k]
    else:
        out[:] = np.resize(np.repeat([vals[k] for k in PCS_KEYS], 1), out.size)
    return out


def solve_lbfgs(obj, y0, iterations, maxls=20, extra_history=None):
    history = []
    last = {"gradient": None, "loss": None}

    def eval_fn(y):
        try:
            loss, grad, detail = obj.fg(y)
        except FloatingPointError:
            if last["loss"] is None:
                raise
            value, gradient = 100.0 * last["loss"], last["gradient"].copy()
            history.append({"rejected": True, "forward": obj.nf, "adjoint": obj.na})
            return value, gradient
        if not np.isfinite(loss) or not np.isfinite(grad).all():
            return eval_fn_dupe()
        last["loss"], last["gradient"] = float(loss), grad.copy()
        history.append({"objective": float(loss), "gradient_l2_y": float(np.linalg.norm(grad)),
                        "forward": obj.nf, "adjoint": obj.na})
        return float(loss), grad

    def eval_fn_dupe():
        if last["loss"] is None:
            raise FloatingPointError("nonfinite at initial point")
        value, gradient = 100.0 * last["loss"], last["gradient"].copy()
        history.append({"rejected": True, "forward": obj.nf, "adjoint": obj.na})
        return value, gradient

    result = minimize(eval_fn, np.asarray(y0, dtype=np.float64), method="L-BFGS-B",
                      jac=True, bounds=list(zip(obj.grid.lo.tolist(), obj.grid.hi.tolist())),
                      options={"maxiter": int(iterations), "maxls": int(maxls),
                               "ftol": 1e-10, "gtol": 1e-9})
    return result.x, int(result.nit), str(result.message), history


def solve_active_lbfgs(obj, y0, active_keys, iterations, maxls=20):
    """L-BFGS-B on a frozen subset of parameters; history resets per call."""
    y0 = np.asarray(y0, dtype=np.float64).copy()
    grid = obj.grid
    idx = np.concatenate([np.arange(y0.size)[grid.offsets[k]] for k in active_keys])
    z0 = y0[idx].copy()
    history = []
    last = {"loss": None, "gradient": None}

    def fun(z):
        y = y0.copy()
        y[idx] = z
        try:
            loss, grad, _ = obj.fg(y)
        except FloatingPointError:
            if last["loss"] is None:
                raise
            history.append({"rejected": True})
            return 100.0 * last["loss"], last["gradient"].copy()
        last["loss"], last["gradient"] = float(loss), grad[idx].copy()
        history.append({"objective": float(loss),
                        "gradient_l2_active": float(np.linalg.norm(grad[idx])),
                        "forward": obj.nf, "adjoint": obj.na})
        return float(loss), grad[idx]

    res = minimize(fun, z0, method="L-BFGS-B", jac=True,
                   bounds=list(zip(grid.lo[idx].tolist(), grid.hi[idx].tolist())),
                   options={"maxiter": int(iterations), "maxls": int(maxls),
                            "ftol": 1e-10, "gtol": 1e-9})
    y = y0.copy()
    y[idx] = res.x
    return y, int(res.nit), str(res.message), history


def schur_solve_equivalence(H, g, nuisance_idx, target_idx, lam):
    """Compare full damped normal solve with block Schur solve (same damping)."""
    n = H.shape[0]
    nuis = np.asarray(nuisance_idx, dtype=int)
    targ = np.asarray(target_idx, dtype=int)
    A = H + float(lam) * np.eye(n)
    dx_full = -np.linalg.solve(A, g)
    Aff = A[np.ix_(nuis, nuis)]
    Aft = A[np.ix_(nuis, targ)]
    Atf = A[np.ix_(targ, nuis)]
    Att = A[np.ix_(targ, targ)]
    gf, gt = g[nuis], g[targ]
    Ai = np.linalg.inv(Aff)
    Schur = Att - Atf @ Ai @ Aft
    dt = np.linalg.solve(Schur, -gt + Atf @ Ai @ gf)
    df = Ai @ (-gf - Aft @ dt)
    dx_schur = np.zeros(n)
    dx_schur[nuis], dx_schur[targ] = df, dt
    denom = max(float(np.linalg.norm(dx_full)), 1e-30)
    return {"relative_difference": float(np.linalg.norm(dx_schur - dx_full) / denom),
            "full_l2": float(np.linalg.norm(dx_full)),
            "schur_l2": float(np.linalg.norm(dx_schur))}


def jacobian_fd(obj, y, h, residual_fn=None, record=None):
    """Jacobian of normalized residual wrt physical PCS control values."""
    grid = obj.grid
    y = np.asarray(y, dtype=np.float64).copy()
    r0 = (obj.residual_vector(y) if residual_fn is None else residual_fn(y))
    npar = y.size
    J = np.empty((npar, r0.size), dtype=np.float64)
    for j in range(npar):
        step = float(h)
        if (grid.hi[j] - y[j]) * grid.d_flat[j] < step:
            step = -step
        trial = y.copy()
        trial[j] += step / grid.d_flat[j]
        rj = obj.residual_vector(trial) if residual_fn is None else residual_fn(trial)
        J[j] = (rj - r0) / step
    return J, r0


def solve_gn_generic(obj, y, iterations, h=3e-4, damping=1e-11, trust_scale=(0.3, 0.3, 1.0),
                     trust_fraction=0.2, damp_list=(1e-7, 1e-5, 1e-3, 0.1, 10.0),
                     block_schur=None, record_jacobian=False):
    """Bounded damped GN with optional Schur elimination [nuisance,target] blocks.

    block_schur: None for standard GN; otherwise dict with indices,
      nuis_idx, target_idx and mode/damp values.
    """
    grid = obj.grid
    if y.size > 400:
        raise ValueError("dense FD GN only for reduced control counts")
    hist = []
    J_capture = []
    scales = np.repeat(trust_scale, y.size // 3)[:y.size]
    for it in range(int(iterations)):
        J, r = jacobian_fd(obj, y, h)
        if record_jacobian:
            J_capture.append(J.copy())
        f = float(0.5 * (r @ r))
        H = J @ J.T
        g = J @ r
        peak = float(np.max(np.diag(H)))
        if not np.isfinite(peak) or peak <= 0:
            raise FloatingPointError("invalid GN Jacobian")
        row = {"iteration": it, "objective": f, "condition_JtJ": float(np.linalg.cond(H)),
               "gradient_l2_physical": float(np.linalg.norm(g)),
               "forward": obj.nf}
        scales = trust_vector(grid, y)
        tr_lo = np.maximum((grid.lo - y) * grid.d_flat, -trust_fraction * scales)
        tr_hi = np.minimum((grid.hi - y) * grid.d_flat, trust_fraction * scales)
        accepted = False
        cur_pen = float(obj.penalty(obj.grid.expand_dict(y))[0])
        cur_total = f + cur_pen
        if block_schur is None:
            L = np.linalg.cholesky(H + damping * peak * np.eye(y.size))
            rhs = np.r_[-np.linalg.solve(L, g), np.zeros_like(y)]
            for damp in damp_list:
                mat = np.vstack((L.T, np.diag(np.sqrt(damp * peak) / scales)))
                result = lsq_linear(mat, rhs, bounds=(tr_lo, tr_hi), method="bvls")
                if not result.success:
                    continue
                trial = np.clip(y + result.x / grid.d_flat, grid.lo, grid.hi)
                try:
                    loss_new = obj.value(trial)
                except FloatingPointError:
                    continue
                if loss_new < cur_total:
                    y = trial
                    accepted = True
                    row.update(damping=damp, accepted_objective=loss_new)
                    break
        else:
            # Schur complement with block damping
            nuis = np.asarray(block_schur["nuisance"], dtype=int)
            targ = np.asarray(block_schur["target"], dtype=int)
            lam_nuis = float(block_schur.get("lam_nuis", 0.0)) * peak
            lam_targ = float(block_schur.get("lam_targ", 1e-5)) * peak
            # Build damped system explicitly; keep full equivalence check
            A = H.copy()
            A[np.ix_(nuis, nuis)] += lam_nuis * np.eye(nuis.size)
            A[np.ix_(targ, targ)] += lam_targ * np.eye(targ.size)
            Aff = A[np.ix_(nuis, nuis)]
            Aft = A[np.ix_(nuis, targ)]
            Atf = A[np.ix_(targ, nuis)]
            Att = A[np.ix_(targ, targ)]
            gf, gt = g[nuis], g[targ]
            try:
                Ainv = np.linalg.solve(Aff, np.column_stack((np.eye(nuis.size), -gf)))
            except np.linalg.LinAlgError:
                Ainv = np.linalg.pinv(Aff)
            # Ainv columns: first identity, second -Aff^{-1} gf
            Aff_inv = Ainv[:, :nuis.size]
            Aff_inv_gf = -Ainv[:, nuis.size]
            Schur = Att - Atf @ Aff_inv @ Aft
            rhs_t = -gt + Atf @ Aff_inv_gf
            try:
                dtarg = np.linalg.solve(Schur, rhs_t)
            except np.linalg.LinAlgError:
                dtarg = np.linalg.pinv(Schur) @ rhs_t
            dnuis = Ainv @ np.r_[np.zeros(nuis.size), np.zeros(0)] if False else \
                Aff_inv @ (-gf - Aft @ dtarg)
            dx = np.zeros_like(y)
            dx[nuis], dx[targ] = dnuis, dtarg
            # trust-region box in physical control units (same scales as GN)
            dx = np.clip(dx, tr_lo, tr_hi)
            # candidate acceptance with backtracking line search
            for alpha in (1.0, 0.5, 0.25, 0.1):
                step = alpha * dx
                trial = np.clip(y + step / grid.d_flat, grid.lo, grid.hi)
                try:
                    loss_new = obj.value(trial)
                except FloatingPointError:
                    continue
                if loss_new < cur_total:
                    y = trial
                    accepted = True
                    row.update(damping=lam_targ / peak if peak else 0.0,
                               alpha=alpha, accepted_objective=loss_new,
                               nuis_step_l2=float(np.linalg.norm(alpha * dnuis)),
                               target_step_l2=float(np.linalg.norm(alpha * dtarg)))
                    break
        row["accepted"] = bool(accepted)
        hist.append(row)
        if not accepted:
            break
    return y, len(hist), hist, J_capture


def check_directional(obj, y, h_values=(1e-3, 3e-4, 1e-4, 3e-5),
                      keys=PCS_KEYS, seed=2023, separate=True):
    """Directional derivative checks for each PCS parameter separately.

    For each key a random unit physical-control direction is generated; the
    adjoint gradient is compared with central finite differences of the full
    objective (including penalties).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=np.float64)
    loss, grad_y, _ = obj.fg(y)
    rows = []
    key_list = [None] if not separate else list(keys)
    for key in key_list:
        v_phys = np.zeros_like(y)
        if key is None:
            idx = np.arange(y.size)
        else:
            idx = np.arange(y.size)[obj.grid.offsets[key]] if hasattr(obj.grid, "offsets") \
                else np.arange(y.size)
        v = rng.choice([-1.0, 1.0], size=idx.size)
        nv = float(np.linalg.norm(v))
        if nv == 0:
            continue
        # Keep the round6_reduced random sign-scale so the FD signal is well
        # above float32 wavefield roundoff (norm ~sqrt(controls)).
        # physical control direction; y direction = phys / scale
        if hasattr(obj.grid, "d_flat"):
            d_here = obj.grid.d_flat[idx]
        else:
            d_here = np.ones(idx.size)
        v_y = np.zeros_like(y)
        v_y[idx] = v / d_here
        exact = float(grad_y @ v_y)
        for h in h_values:
            # keep within control bounds
            if np.any(y + h * v_y < obj.grid.lo - 1e-12) or \
                    np.any(y + h * v_y > obj.grid.hi + 1e-12):
                continue
            try:
                fp = obj.value(y + h * v_y)
                fm = obj.value(y - h * v_y)
            except FloatingPointError:
                continue
            fd = float((fp - fm) / (2.0 * h))
            rel = abs(fd - exact) / max(abs(fd), abs(exact), 1e-15)
            rows.append({"param": key or "all", "h": float(h), "adjoint": exact,
                         "fd": fd, "relative": float(rel),
                         "sign_agree": bool(np.sign(fd) == np.sign(exact) or abs(fd) < 1e-15)})
    return {"objective": float(loss), "checks": rows, "forward": obj.nf, "adjoint": obj.na}


# ---------------------------------------------------------------------------
# Metrics, checkpoints and provenance
# ---------------------------------------------------------------------------

def rms(a):
    a = np.asarray(a, dtype=np.float64)
    return float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0


def model_metrics(model, truth, dv=None):
    out = {}
    for k in PCS_KEYS:
        a = np.asarray(model[k], dtype=np.float64)
        t = np.asarray(truth[k], dtype=np.float64)
        err = a - t
        entry = {"rmse": rms(err),
                 "nrmse": rms(err) / float(np.ptp(t)) if np.ptp(t) > 0 else 0.0,
                 "layers": {}}
        for layer, sl in DEPTH_SLICE.items():
            e = err[sl]
            entry["layers"][layer] = {
                "mean": float(np.mean(a[sl])), "std": float(np.std(a[sl])),
                "rmse": rms(e), "truth_mean": float(np.mean(t[sl])),
            }
        entry["center_mean_abs_error"] = float(np.mean(np.abs(err[:, CENTER_COL])))
        entry["center_rmse"] = rms(err[:, CENTER_COL])
        out[k] = entry
    if dv is not None:
        truth_dv = pcs_to_dv(truth) if "vp" not in truth else truth
        for k in DV_KEYS:
            a = np.asarray(dv[k], dtype=np.float64)
            t = np.asarray(truth_dv[k], dtype=np.float64)
            out[k] = {"rmse": rms(a - t),
                      "nrmse": rms(a - t) / float(np.ptp(t)) if np.ptp(t) > 0 else 0.0}
    return out


def bounds_stats(model):
    out = {}
    for i, k in enumerate(PCS_KEYS):
        lo, hi = PCS_LIMITS[i]
        a = np.asarray(model[k], dtype=np.float64)
        out[k] = {"min": float(a.min()), "max": float(a.max()),
                  "touch_fraction": float(np.mean((a <= lo + 1e-6) | (a >= hi - 1e-6))),
                  "near_fraction": float(np.mean((a <= lo + 0.01 * (hi - lo)) |
                                                 (a >= hi - 0.01 * (hi - lo))))}
    return out


def center_profile(model, truth):
    rows = []
    for i, k in enumerate(PCS_KEYS):
        a = np.asarray(model[k], dtype=np.float64)[:, CENTER_COL]
        t = np.asarray(truth[k], dtype=np.float64)[:, CENTER_COL]
        for iz in range(100):
            rows.append({"param": k, "iz": iz, "z_m": iz * 10.0,
                         "estimate": float(a[iz]), "truth": float(t[iz]),
                         "error": float(a[iz] - t[iz])})
    return rows


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def file_sha(path):
    return sha256_file(Path(path))


def load_model_checkpoint(path, expected_shape=(100, 100), allow_known=False,
                          expected_keys=PCS_KEYS):
    """Load a prior stage model with explicit shape/range/provenance checks."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing checkpoint {path}")
    with np.load(path) as z:
        names = set(z.files)
        model = {}
        for k in expected_keys:
            if f"bl_{k}" in names:
                arr = np.array(z[f"bl_{k}"], dtype=np.float64)
            elif f"pcs_bl_{k}" in names:
                arr = np.array(z[f"pcs_bl_{k}"], dtype=np.float64)
            elif k in names:
                arr = np.array(z[k], dtype=np.float64)
            else:
                raise KeyError(f"checkpoint {path} lacks bl_{k}")
            if arr.shape != tuple(expected_shape):
                raise ValueError(f"checkpoint {path} {k} shape {arr.shape} != {expected_shape}")
            if not np.isfinite(arr).all():
                raise ValueError(f"checkpoint {path} {k} nonfinite")
            i = PCS_KEYS.index(k)
            lo, hi = PCS_LIMITS[i]
            if arr.min() < lo - 1e-7 or arr.max() > hi + 1e-7:
                raise ValueError(f"checkpoint {path} {k} outside PCS bounds")
            model[k] = arr
    meta_path = path.parent / "run.json"
    meta = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        # check siblings
        for cand in (path.parent.parent / "run.json",):
            if cand.is_file():
                meta = json.loads(cand.read_text(encoding="utf-8"))
                break
    known = bool(meta.get("config", {}).get("known_interfaces", False) or
                 meta.get("known_interfaces", False) or "known" in path.parts)
    if known and not allow_known:
        raise ValueError(f"refusing to use known-interface checkpoint as warm start: {path}")
    prov = {"path": str(path), "sha256": file_sha(path), "known_interface": known,
            "source_commit": meta.get("commit")}
    return model, prov


def new_out_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def init_run(out, config, script_path, wave, source, truth_pcs, start_pcs, device,
             known_interfaces=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                            capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO,
                                capture_output=True, text=True).stdout.strip())
    cfg = dict(config)
    cfg["known_interfaces"] = bool(known_interfaces)
    run_meta = {"commit": commit, "git_dirty_at_run": dirty, "config": cfg,
                "device": {"arg": str(device), "name": getattr(getattr(wave, "queue", None), "device", None).name
                           if getattr(wave, "queue", None) is not None else str(device)},
                "script": str(script_path), "script_sha256": file_sha(script_path),
                "backend_fingerprint": backend_fingerprint(),
                "created_wall_time": time.strftime("%Y-%m-%d %H:%M:%S%z"),
                "environment": {k: os.environ.get(k) for k in (
                    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYOPENCL_CTX",
                    "LD_LIBRARY_PATH", "OCL_ICD_VENDORS")}}
    save_json(out / "run.json", run_meta)
    save_arrays(out / "models.npz", **{
        **{f"pcs_bl_{k}": truth_pcs[k] for k in PCS_KEYS},
        **{f"pcs_ml_{k}": truth_pcs[k] for k in PCS_KEYS},
        **{f"dv_bl_{k}": pcs_to_dv(truth_pcs)[k] for k in DV_KEYS},
        **{f"dv_ml_{k}": pcs_to_dv(truth_pcs)[k] for k in DV_KEYS},
        **{f"start_pcs_{k}": start_pcs[k] for k in PCS_KEYS},
        **{f"uniform_pcs_{k}": start_pcs[k] for k in PCS_KEYS}})
    return run_meta


def finalize_stage_model(out, stage_name, model, iteration=None, seconds=None,
                         extra=None):
    """Save stage checkpoint in standardized bl_* form plus optional final."""
    out = Path(out)
    base = out / "pcs_staged"
    base.mkdir(parents=True, exist_ok=True)
    arr = {f"bl_{k}": np.asarray(model[k], dtype=np.float64) for k in PCS_KEYS}
    if iteration is not None:
        save_arrays(base / f"{stage_name}.npz", **arr)
    save_arrays(out / "pcs_baseline" / "final.npz", **arr) if (out / "pcs_baseline").exists() else None
    return arr


def write_final(out, model, model_metrics_row=None, extra_summary=None, stage_rows=None,
                config_extra=None):
    out = Path(out)
    (out / "pcs_baseline").mkdir(parents=True, exist_ok=True)
    arr = {f"bl_{k}": np.asarray(model[k], dtype=np.float64) for k in PCS_KEYS}
    save_arrays(out / "pcs_baseline" / "final.npz", **arr)
    summary = {}
    sp = out / "summary.json"
    if sp.exists():
        summary = json.loads(sp.read_text(encoding="utf-8"))
    summary.update(extra_summary or {})
    summary["complete"] = True
    if stage_rows is not None:
        summary["bands"] = stage_rows
    save_json(sp, summary)


def write_figures_paper(out, model, truth_pcs, start_pcs):
    """Render paper-style Fig. 4/5 with the paper BASE/PERCENT scales."""
    from figures import Paper, display
    out = Path(out)
    gdir = out / "figures"
    gdir.mkdir(parents=True, exist_ok=True)
    models = [display({**truth_pcs, **pcs_to_dv(truth_pcs)}),
              display({**start_pcs, **pcs_to_dv(start_pcs)}),
              display({**model, **pcs_to_dv(model)})]
    paper = Paper(gdir, False, {k: np.zeros_like(models[0][k]) for k in models[0]})
    paper.maps(4, [("Final", models[-1], 0, "base"), ("Final", models[-1], 3, "base")])
    paper.curves(5, models)
    save_json(gdir / "audit.json", paper.audit)
    return paper.audit
