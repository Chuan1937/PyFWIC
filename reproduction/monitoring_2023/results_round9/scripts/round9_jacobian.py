#!/usr/bin/env python3
"""Round 9 P0-B physical PCS Jacobian diagnostics on the 1x10 grid.

For requested checkpoint states (M0, d1+20/60/100), computes physical-control
Jacobians with central/one-sided finite differences at three physical step
sizes, caches raw difference gathers, and reuses the same cached gathers to
apply raw, compensated, global-normalised and receiver-group-normalised data
weightings offline.

Outputs per state:
  * singular spectra of J and column-normalised J
  * column norms, block correlations/subspace angles
  * conditional Sw identifiability H_eff = Gbb - Gba (Gaa+lambda I)^-1 Gab
    via SVD solve (fixed phi/C vs allowing phi/C compensation)
  * local impulse and adjacent +/- resolution norms (fixed vs compensated)
  * two weakest singular directions, nonlinear +/- forward tests, validation
    raw misfit changes and noise-equivalent ranges
  * random Jv/JTv adjoint checks

Truth is never used in filter choice, weighting, singular vectors or update.
Truth is only used for synthetic observations and optional post-hoc reporting.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import fft

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import DT, PCS_KEYS, PCS_LIMITS, PCS_SCALE, save_arrays  # noqa: E402
from invert import pressure  # noqa: E402
from round5_common import build_wave  # noqa: E402
from round6_core import make_grid_from_token, trace_group_ids  # noqa: E402
from round7_common import (C_MAIN, get_observations7, save_csv, save_json,  # noqa: E402
                           truth_models)
from round9_core import Pipeline, build_gain, default_nfft  # noqa: E402
from round9_metrics import load_model_npz  # noqa: E402

NR = 288
NS = 7


def pcs_from_grid(grid, y):
    return grid.expand_dict(np.asarray(y, dtype=np.float64))


def pred_from_model(wave, model):
    from round5_pcs_chain import pcs_to_dv_coeff
    return pressure(wave, pcs_to_dv_coeff(model, C_MAIN)).copy()


def compute_jacobian_raw(wave, grid, y, h_list):
    """Cache raw pressure derivative gathers for each physical control/h.

    Returns dict h -> (J_raw float32 [npar,nt,ntr], row info list).
    Controls are c_k = y_k * scale_k; physical bound is PCS_LIMITS[k].
    Central difference when both sides are inside bounds, else one-sided.
    """
    npar = y.size
    nt = int(wave.nt_ext)
    ntr = int(wave.ns * wave.nr) if hasattr(wave, "ns") else int(NS * NR)
    model0 = pcs_from_grid(grid, y)
    pred0 = pred_from_model(wave, model0)
    shape = pred0.shape
    row_info = []
    offsets = grid.offsets
    # precompute c physical values for bound check
    c0 = y * grid.d_flat
    lo = grid.lo * grid.d_flat
    hi = grid.hi * grid.d_flat
    for p in range(npar):
        k = next((kk for kk in PCS_KEYS if offsets[kk].start <= p < offsets[kk].stop), None)
        row_info.append({"param": k, "index_in_block": int(p - offsets[k].start),
                         "control_value_c": float(c0[p]),
                         "lower_c": float(lo[p]), "upper_c": float(hi[p])})
    out = {}
    for h in h_list:
        h = float(h)
        J = np.empty((npar,) + shape, dtype=np.float32)
        finite_diff_side = []
        for p in range(npar):
            scale_p = float(grid.d_flat[p])
            can_plus = (c0[p] + h) <= (hi[p] + 1e-12)
            can_minus = (c0[p] - h) >= (lo[p] - 1e-12)
            if can_plus and can_minus:
                yp = y.copy(); yp[p] += h / scale_p
                ym = y.copy(); ym[p] -= h / scale_p
                pp = pred_from_model(wave, pcs_from_grid(grid, yp))
                pm = pred_from_model(wave, pcs_from_grid(grid, ym))
                J[p] = ((pp.astype(np.float64) - pm.astype(np.float64)) / (2.0 * h)).astype(np.float32)
                side = "central"
            elif can_plus:
                yp = y.copy(); yp[p] += h / scale_p
                pp = pred_from_model(wave, pcs_from_grid(grid, yp))
                J[p] = ((pp.astype(np.float64) - pred0.astype(np.float64)) / h).astype(np.float32)
                side = "forward_one_sided"
            elif can_minus:
                ym = y.copy(); ym[p] -= h / scale_p
                pm = pred_from_model(wave, pcs_from_grid(grid, ym))
                J[p] = ((pred0.astype(np.float64) - pm.astype(np.float64)) / h).astype(np.float32)
                side = "backward_one_sided"
            else:
                raise RuntimeError(f"step h={h} too large near both bounds at control {p}")
            finite_diff_side.append(side)
        out[h] = {"J": J, "sides": finite_diff_side}
    return out, model0, pred0, row_info


def apply_pipeline_to_J(pipeline, J):
    npar, nt, ntr = J.shape
    out = np.empty_like(J)
    for p in range(npar):
        out[p] = pipeline.forward(J[p])
    return out


def gram_from_J(J, chunk=4096):
    """Exact float64 parameter Gram H = J_flat @ J_flat.T without huge copies."""
    npar = J.shape[0]
    X = J.reshape(npar, -1)
    H = np.zeros((npar, npar), dtype=np.float64)
    for i in range(0, X.shape[1], chunk):
        A = X[:, i:i + chunk].astype(np.float64)
        H += A @ A.T
    return 0.5 * (H + H.T)


def svd_from_gram(H):
    ev, U = np.linalg.eigh(H)
    ev = np.clip(ev, 0.0, None)
    idx = np.argsort(ev)[::-1]
    ev = ev[idx]
    U = U[:, idx]
    sv = np.sqrt(ev)
    return sv, U, ev


def subspace_angles_from_grams(H, idxA, idxB):
    Gaa = H[np.ix_(idxA, idxA)]
    Gbb = H[np.ix_(idxB, idxB)]
    Gab = H[np.ix_(idxA, idxB)]
    ea, Ua = np.linalg.eigh(Gaa)
    eb, Ub = np.linalg.eigh(Gbb)
    ta = max(float(ea.max()), 1e-300)
    tb = max(float(eb.max()), 1e-300)
    ka = ea > 1e-12 * ta
    kb = eb > 1e-12 * tb
    Wa = Ua[:, ka] / np.sqrt(ea[ka])[None, :]
    Wb = Ub[:, kb] / np.sqrt(eb[kb])[None, :]
    M = Wa.T @ Gab @ Wb
    cosines = np.clip(np.linalg.svd(M, compute_uv=False), 0.0, 1.0)
    angles = np.degrees(np.arccos(cosines))
    if angles.size == 0:
        return {"principal_angles_deg": [], "min_deg": None, "max_deg": None}
    return {"principal_angles_deg": [float(x) for x in angles],
            "min_deg": float(np.min(angles)), "max_deg": float(np.max(angles)),
            "median_deg": float(np.median(angles))}


def block_cosine_summary(H):
    d = np.sqrt(np.clip(np.diag(H), 0.0, None))
    inv = np.where(d > 1e-300, 1.0 / d, 0.0)
    C = H * np.outer(inv, inv)
    idx = {}
    off = 0
    for k in PCS_KEYS:
        n = 10
        idx[k] = np.arange(off, off + n)
        off += n
    out = {}
    for a, b in (("phi", "cc"), ("phi", "sw"), ("cc", "sw")):
        blk = np.abs(C[np.ix_(idx[a], idx[b])])
        out[f"{a}_{b}"] = {
            "max_abs_cos": float(blk.max()),
            "median_abs_cos": float(np.median(blk)),
            "subspace_angles_deg": subspace_angles_from_grams(H, idx[a], idx[b]),
        }
    return out, C


def schur_heff_from_gram(H, lam_rel, idxA, idxB):
    """Conditional Sw Gram after eliminating phi/C using SVD solve."""
    Gaa = H[np.ix_(idxA, idxA)]
    Gab = H[np.ix_(idxA, idxB)]
    Gbb = H[np.ix_(idxB, idxB)]
    scale = max(float(np.trace(Gaa) / max(len(idxA), 1)),
                float(np.max(np.diag(Gaa))), 1e-300)
    lam = float(lam_rel) * scale
    # SVD-based solve of (Gaa + lambda I) X = Gab, no explicit inverse.
    ev, V = np.linalg.eigh(Gaa)
    ev = np.clip(ev, 0.0, None)
    Gt = V.T @ Gab
    if lam > 0:
        inv_ev = 1.0 / (ev + lam)
    else:
        tol = max(float(ev.max()) * 1e-12, 1e-300)
        inv_ev = np.where(ev > tol, 1.0 / np.maximum(ev, 1e-300), 0.0)
    X = V @ (inv_ev[:, None] * Gt)
    Heff = Gbb - Gab.T @ X
    Heff = 0.5 * (Heff + Heff.T)
    ev_h, U_h = np.linalg.eigh(Heff)
    idx = np.argsort(ev_h)[::-1]
    ev_h = ev_h[idx]
    U_h = U_h[:, idx]
    sv_h = np.sqrt(np.clip(ev_h, 0.0, None))
    smax = max(float(sv_h[0]) if sv_h.size else 0.0, 1e-300)
    rank = {str(t): int(np.sum(sv_h > t * smax)) for t in (1e-1, 1e-2, 1e-3, 1e-4)}
    cond = float(sv_h[0] / sv_h[-1]) if sv_h.size and sv_h[-1] > 1e-30 else None
    return {
        "lambda_relative_trace_scale": float(lam_rel),
        "lambda_absolute": float(lam),
        "trace_scale": float(scale),
        "eigenvalues": [float(x) for x in ev_h],
        "singular_values": [float(x) for x in sv_h],
        "min_eigenvalue_raw": float(np.min(ev_h)) if ev_h.size else None,
        "negative_eigenvalue_count": int(np.sum(ev_h < -1e-12 * max(abs(float(ev_h[0])), 1e-300))),
        "rank_relative_thresholds": rank,
        "condition_number_singular": cond,
        "weakest_directions_sw": U_h[:, -min(3, U_h.shape[1]):].T.tolist(),
    }


def resolution_tests(H, idxA, idxB, lam_rel=1e-6):
    """Impulse and adjacent +/- resolution norms fixed vs compensated."""
    Gbb = H[np.ix_(idxB, idxB)]
    Gaa = H[np.ix_(idxA, idxA)]
    Gab = H[np.ix_(idxA, idxB)]
    scale = max(float(np.trace(Gaa) / max(len(idxA), 1)),
                float(np.max(np.diag(Gaa))), 1e-300)
    lam = float(lam_rel) * scale
    ev, V = np.linalg.eigh(Gaa)
    ev = np.clip(ev, 0.0, None)
    Gt = V.T @ Gab
    X = V @ ((1.0 / (ev + lam))[:, None] * Gt)
    Heff = Gbb - Gab.T @ X
    Heff = 0.5 * (Heff + Heff.T)
    n = Gbb.shape[0]
    rows = []
    for j in range(n):
        e = np.zeros(n); e[j] = 1.0
        f = float(e @ Gbb @ e)
        c = float(e @ Heff @ e)
        rows.append({"type": "impulse", "index": int(j), "delta_sw_controls": [1.0 if i == j else 0.0 for i in range(n)],
                     "fixed_data_norm_sq_per_unit": f,
                     "compensated_data_norm_sq_per_unit": max(c, 0.0),
                     "ratio_comp_over_fixed": (c / f if f > 1e-300 else None)})
    for j in range(n - 1):
        e = np.zeros(n); e[j] = 1.0; e[j + 1] = -1.0
        f = float(e @ Gbb @ e)
        c = float(e @ Heff @ e)
        rows.append({"type": "adjacent_plus_minus", "index": int(j),
                     "delta_sw_controls": [1.0 if i == j else (-1.0 if i == j + 1 else 0.0) for i in range(n)],
                     "fixed_data_norm_sq_per_unit": f,
                     "compensated_data_norm_sq_per_unit": max(c, 0.0),
                     "ratio_comp_over_fixed": (c / f if f > 1e-300 else None)})
    return rows, Heff


def random_jtv_check(wave, grid, y, J_raw, seed=4411):
    """Independent random Jv (combined forward FD) and JTv (adjoint) check."""
    rng = np.random.default_rng(seed)
    npar = y.size
    v = rng.standard_normal(npar)
    v = v / max(np.linalg.norm(v), 1e-300)
    h = 1e-4
    # keep direction within bounds by shrinking if needed
    c0 = y * grid.d_flat; lo = grid.lo * grid.d_flat; hi = grid.hi * grid.d_flat
    max_scale = np.inf
    for p in range(npar):
        if abs(v[p]) <= 1e-15:
            continue
        if v[p] > 0:
            max_scale = min(max_scale, (hi[p] - c0[p]) / (abs(v[p]) * h))
        else:
            max_scale = min(max_scale, (c0[p] - lo[p]) / (abs(v[p]) * h))
    if max_scale < 1.0:
        v = v * 0.8 * max_scale
    dy = v / grid.d_flat
    pp = pred_from_model(wave, pcs_from_grid(grid, y + h * dy)).astype(np.float64)
    pm = pred_from_model(wave, pcs_from_grid(grid, y - h * dy)).astype(np.float64)
    fd_dir = (pp - pm) / (2.0 * h)
    lin_dir = np.tensordot(v, J_raw.astype(np.float64), axes=(0, 0))
    rel_jv = float(np.linalg.norm(fd_dir - lin_dir) / max(np.linalg.norm(lin_dir), 1e-300))
    # JTv adjoint: objective <pressure, w> gradient wrt physical controls
    w = rng.standard_normal(lin_dir.shape).astype(np.float32)
    from round5_pcs_chain import pcs_to_dv_coeff
    model = pcs_from_grid(grid, y)
    q_dv = wave.gradient({"taux": np.asarray(w, dtype=np.float32),
                          "tauz": np.asarray(w, dtype=np.float32)})
    grad_model = pcs_to_dv_coeff(model, C_MAIN, gradient=q_dv)
    grad_y = grid.transpose({k: np.asarray(grad_model[k], dtype=np.float64)
                             for k in PCS_KEYS})
    # grad_y = scale * grad_c
    grad_c = grad_y / grid.d_flat
    # J^T w = sum_p v? actually check <v, J^T w> = <J v, w>
    lhs = float(np.dot(v, grad_c))
    jv_w = float(np.dot(lin_dir.ravel().astype(np.float64), w.ravel().astype(np.float64)))
    # For derivative wrt c: adjoint of pressure wrt dv: pressure=(taux+tauz)/2,
    # wave.gradient takes adjoint source for each component; if objective=<p,w>,
    # dL/dp=w so adjoint source should be 0.5*w for each component, not w.
    # recompute correctly with 0.5*w
    q_dv2 = wave.gradient({"taux": (0.5 * w).astype(np.float32),
                           "tauz": (0.5 * w).astype(np.float32)})
    grad_model2 = pcs_to_dv_coeff(model, C_MAIN, gradient=q_dv2)
    grad_y2 = grid.transpose({k: np.asarray(grad_model2[k], dtype=np.float64)
                              for k in PCS_KEYS})
    grad_c2 = grad_y2 / grid.d_flat
    rhs = float(np.dot(v, grad_c2))
    return {
        "seed": int(seed), "h_combined": float(h),
        "Jv_combined_forward_rel_error": rel_jv,
        "JTv_dot_adjoint_wrong_factor1": lhs,
        "JTv_dot_adjoint_correct_half": rhs,
        "Jv_dot_w": jv_w,
        "JTv_relative_error_correct_half": float(abs(lhs * 0.5 - jv_w) / max(abs(jv_w), 1e-300)),
        "note": "wave.gradient takes half-pressure adjoint source; correct check uses 0.5*w",
    }


def summarize_state(label, model, grid, wave, source, obs, h_list, base_dir,
                    obs_mask=None, holdout_shots=(1, 5), save_raw=True):
    t0 = perf_counter()
    truth, _, m0 = truth_models()
    y = grid.project(model)
    model_proj = grid.expand_dict(y)
    proj_err = {k: float(np.sqrt(np.mean((model_proj[k] - model[k]) ** 2)))
                for k in PCS_KEYS}
    Js, model0, pred0, row_info = compute_jacobian_raw(wave, grid, y, h_list)
    state_dir = Path(base_dir) / label
    state_dir.mkdir(parents=True, exist_ok=True)
    h_central = min(h_list, key=lambda h: abs(float(h) - 3e-4))
    # step-size convergence (raw Frobenius & relative column norms)
    step_compare = []
    for h in h_list:
        J = Js[float(h)]["J"]
        norm = float(np.linalg.norm(J.reshape(J.shape[0], -1).astype(np.float64)))
        step_compare.append({"h": float(h), "raw_frobenius": norm,
                             "one_sided_count": int(sum(1 for s in Js[float(h)]["sides"]
                                                        if s != "central"))})
    for h in h_list:
        if abs(float(h) - h_central) < 1e-15:
            continue
        A = Js[float(h)]["J"].reshape(Js[float(h)]["J"].shape[0], -1).astype(np.float64)
        B = Js[h_central]["J"].reshape(Js[h_central]["J"].shape[0], -1).astype(np.float64)
        rel_f = float(np.linalg.norm(A - B) / max(np.linalg.norm(B), 1e-300))
        # relative column diff
        ca = np.linalg.norm(A, axis=1); cb = np.linalg.norm(B, axis=1)
        rel_c = float(np.max(np.abs(ca - cb) / np.maximum(cb, 1e-300)))
        step_compare[[float(x["h"]) for x in step_compare].index(float(h))].update({
            "relative_frobenius_to_central": rel_f,
            "max_relative_column_norm_to_central": rel_c})
    for h in h_list:
        if save_raw:
            np.save(state_dir / f"Jraw_h{h:g}.npy", Js[float(h)]["J"])
    # random Jv/JTv on central raw J
    jtv_check = random_jtv_check(wave, grid, y, Js[h_central]["J"])
    J_central = Js[h_central]["J"]
    nt, ntr = J_central.shape[1], J_central.shape[2]
    shot_ids = np.repeat(np.arange(NS), NR)
    if obs_mask is None:
        obs_mask = np.ones(ntr, dtype=np.float64)
    nfft = default_nfft(nt)
    # filter configurations to apply offline to cached raw gathers
    g10, m10 = build_gain(source, nfft, 10.0, "deconv", 0.01, 0.01, 100.0, 2.0, 2.0)
    g20, m20 = build_gain(source, nfft, 20.0, "deconv", 0.01, 0.01, 100.0, 2.0, 2.0)
    grow10, mraw10 = build_gain(source, nfft, 10.0, "raw", 0.01, 0.01, 100.0, 2.0, 2.0)
    grow20, mraw20 = build_gain(source, nfft, 20.0, "raw", 0.01, 0.01, 100.0, 2.0, 2.0)
    grow55, mraw55 = build_gain(source, nfft, 55.0, "raw", 0.01, 0.01, 100.0, 2.0, 2.0)
    filter_defs = [
        ("raw_c10_global", 10.0, grow10, mraw10, "global"),
        ("raw_c20_global", 20.0, grow20, mraw20, "global"),
        ("raw_c55_global", 55.0, grow55, mraw55, "global"),
        ("comp_deconv_c10_global", 10.0, g10, m10, "global"),
        ("comp_deconv_c20_global", 20.0, g20, m20, "global"),
        ("comp_deconv_c10_equal3", 10.0, g10, m10, "equal3"),
        ("comp_deconv_c10_surface_wells", 10.0, g10, m10, "surface_wells"),
    ]
    groups = trace_group_ids(NR, NS)
    filter_results = {}
    saved_vectors = {}
    Jfilt_cache = {}
    for name, cutoff, gain, gmeta, norm_mode in filter_defs:
        pipe = Pipeline(nt, cutoff, gain, variant=gmeta["variant"],
                        taper_frac=0.0, demean=False, nfft=nfft)
        # normalization weights from filtered observations, same on all traces
        z_obs = pipe.forward(obs).astype(np.float64)
        E_total = float(np.sum(z_obs * z_obs))
        floor = 1e-4 * max(E_total, 1e-30)
        if norm_mode == "global":
            tw = np.ones(ntr, dtype=np.float64) / max(E_total, 1e-30)
        elif norm_mode == "equal3":
            tw = np.zeros(ntr, dtype=np.float64)
            Egs = {}
            for g in (0, 1, 2):
                sel = groups == g
                Eg = float(np.sum(z_obs[:, sel] ** 2)) + floor
                Egs[g] = Eg
                tw[sel] = 1.0 / (3.0 * Eg)
        elif norm_mode == "surface_wells":
            tw = np.zeros(ntr, dtype=np.float64)
            Egs = {}
            for gname, sel in (("surface", groups == 1), ("wells", groups != 1)):
                Eg = float(np.sum(z_obs[:, sel] ** 2)) + floor
                Egs[gname] = Eg
                tw[sel] = 1.0 / (2.0 * Eg)
        else:
            raise ValueError(norm_mode)
        sw_trace = np.sqrt(tw).astype(np.float32)
        Jf = apply_pipeline_to_J(pipe, J_central)
        # weight traces in residual vector space
        Jf *= sw_trace[None, None, :]
        H = gram_from_J(Jf)
        sv, U, ev = svd_from_gram(H)
        col_norms = np.sqrt(np.clip(np.diag(H), 0.0, None))
        inv_cn = np.where(col_norms > 1e-300, 1.0 / col_norms, 0.0)
        Hn = H * np.outer(inv_cn, inv_cn)
        svn, Un, evn = svd_from_gram(Hn)
        idx = {}
        off = 0
        for k in PCS_KEYS:
            n = grid.nz[k] * grid.nx[k]
            idx[k] = np.arange(off, off + n)
            off += n
        idxA = np.concatenate([idx["phi"], idx["cc"]])
        idxB = idx["sw"]
        block_cos, C = block_cosine_summary(H)
        block_cos_n, Cn = block_cosine_summary(Hn)
        heff = {}
        for lr in (0.0, 1e-6, 1e-4, 1e-2):
            heff[f"global_lam{lr:g}"] = schur_heff_from_gram(H, lr, idxA, idxB)
            heff[f"columnnorm_lam{lr:g}"] = schur_heff_from_gram(Hn, lr, idxA, idxB)
        # fixed phi/C Sw gram (Gbb) for comparison
        Gbb_global = H[np.ix_(idxB, idxB)]
        Gbb_norm = Hn[np.ix_(idxB, idxB)]
        sv_fixed_global = np.sqrt(np.clip(np.linalg.eigvalsh(Gbb_global)[::-1], 0, None))
        sv_fixed_norm = np.sqrt(np.clip(np.linalg.eigvalsh(Gbb_norm)[::-1], 0, None))
        res_rows, Heff_lr = resolution_tests(H, idxA, idxB, lam_rel=1e-6)
        res_global_comp_rows = res_rows
        # weak directions from global and column-normalized spectra
        weak_vectors = []
        for tag, sv_here, U_here, idx_source in (
                ("global", sv, U, None), ("column_normalized", svn, Un, None)):
            for k in range(max(1, len(sv_here) - 3), len(sv_here)):
                uvec = U_here[:, k].copy()
                if tag == "column_normalized":
                    # convert normalized-row-space direction to physical control delta
                    u_phys = uvec * inv_cn
                    u_phys = u_phys / max(np.linalg.norm(u_phys), 1e-300)
                else:
                    u_phys = uvec
                weak_vectors.append({
                    "spectrum": tag, "singular_index_from_smallest": int(len(sv_here) - 1 - k),
                    "singular_value": float(sv_here[k]),
                    "direction_physical": [float(x) for x in u_phys],
                    "block_l2_norm": {kk: float(np.linalg.norm(u_phys[idx[kk]]))
                                      for kk in PCS_KEYS},
                })
        saved_vectors[f"{name}_U_global"] = U
        saved_vectors[f"{name}_sv_global"] = sv
        saved_vectors[f"{name}_U_columnnorm"] = Un
        saved_vectors[f"{name}_sv_columnnorm"] = svn
        if name == "comp_deconv_c10_global":
            Jfilt_cache["comp_c10"] = Jf
            Jfilt_cache["comp_c10_pipe"] = pipe
            Jfilt_cache["comp_c10_obs"] = obs
        filter_results[name] = {
            "cutoff_Hz": cutoff, "variant": gmeta["variant"],
            "normalization": norm_mode, "gain_meta": gmeta,
            "trace_weight_sum": float(tw.sum()), "E_total": E_total,
            "frobenius_norm": float(np.linalg.norm(Jf.reshape(Jf.shape[0], -1).astype(np.float64))),
            "singular_values_global": [float(x) for x in sv],
            "singular_values_column_normalized": [float(x) for x in svn],
            "condition_number_global": float(sv[0] / sv[-1]) if sv[-1] > 1e-30 else None,
            "condition_number_column_normalized": float(svn[0] / svn[-1]) if svn[-1] > 1e-30 else None,
            "column_norm_global": {kk: {"min": float(col_norms[idx[kk]].min()),
                                        "median": float(np.median(col_norms[idx[kk]])),
                                        "max": float(col_norms[idx[kk]].max())}
                                   for kk in PCS_KEYS},
            "block_correlations_global": block_cos,
            "block_correlations_column_normalized": block_cos_n,
            "fixed_sw_gram_singular_values_global": [float(x) for x in sv_fixed_global],
            "fixed_sw_gram_singular_values_column_normalized": [float(x) for x in sv_fixed_norm],
            "conditional_sw_Heff": heff,
            "resolution_impulse_and_adjacent_tests": res_rows,
            "weakest_vectors": weak_vectors,
        }
        np.save(state_dir / f"{name}_H.npy", H)
        np.save(state_dir / f"{name}_Hnorm.npy", Hn)
        del Jf
    # nonlinear tests along the two weakest global directions of comp_c10
    Jf = Jfilt_cache["comp_c10"]
    pipe = Jfilt_cache["comp_c10_pipe"]
    wvecs = filter_results["comp_deconv_c10_global"]["weakest_vectors"]
    weak_global = [w for w in wvecs if w["spectrum"] == "global"][:2]
    c0 = y * grid.d_flat; lo = grid.lo * grid.d_flat; hi = grid.hi * grid.d_flat
    val_mask = np.isin(shot_ids, list(holdout_shots))
    obs_val_energy = float(np.sum(obs[:, val_mask].astype(np.float64) ** 2))
    nonlinear = []
    for wi, wv in enumerate(weak_global):
        u = np.asarray(wv["direction_physical"], dtype=np.float64)
        # maximum safe positive/negative alpha around c0 in both directions
        alpha_max = np.inf
        for p in range(y.size):
            if abs(u[p]) < 1e-12:
                continue
            alpha_max = min(alpha_max, (hi[p] - c0[p]) / abs(u[p]),
                            (c0[p] - lo[p]) / abs(u[p]))
        alpha = min(0.05, 0.4 * max(alpha_max, 0.0))
        if alpha <= 1e-6:
            nonlinear.append({"direction": wi, "error": "no safe perturbation within bounds"})
            continue
        dc = alpha * u
        dy = dc / grid.d_flat
        m_p = pcs_from_grid(grid, y + dy); m_m = pcs_from_grid(grid, y - dy)
        p_p = pred_from_model(wave, m_p).astype(np.float64)
        p_m = pred_from_model(wave, m_m).astype(np.float64)
        p0 = pred_from_model(wave, model0).astype(np.float64)
        lin_raw = np.tensordot(dc, J_central.astype(np.float64), axes=(0, 0))
        rel_p = float(np.linalg.norm((p_p - p0) - lin_raw) / max(np.linalg.norm(lin_raw), 1e-300))
        rel_m = float(np.linalg.norm((p_m - p0) + lin_raw) / max(np.linalg.norm(lin_raw), 1e-300))
        raw_diff_plus = p_p - p0
        raw_diff_minus = p_m - p0
        val_energy_plus = float(np.sum(raw_diff_plus[:, val_mask] ** 2))
        val_energy_minus = float(np.sum(raw_diff_minus[:, val_mask] ** 2))
        # filtered linear response and nonlinear response on validation traces
        lin_filt = np.tensordot(dc, Jf.astype(np.float64), axes=(0, 0))
        # raw J val linear energy per alpha^2
        Jraw_val = J_central[:, :, val_mask].astype(np.float64)
        # compute ||sum_i dc_i Jraw_val_i||^2 via u^T Jval Jval^T u but dc already scaled
        resp_val = np.tensordot(dc, Jraw_val, axes=(0, 0))
        lin_val_energy = float(np.sum(resp_val ** 2))
        norm_lin = float(0.5 * lin_val_energy / max(obs_val_energy, 1e-30))
        norm_plus = float(0.5 * val_energy_plus / max(obs_val_energy, 1e-30))
        norm_minus = float(0.5 * val_energy_minus / max(obs_val_energy, 1e-30))
        # noise equivalent alpha thresholds using linear raw val energy scaling
        # norm = 0.5 * alpha^2 * (lin_val_energy/alpha^2)/Eobs
        q_unit = lin_val_energy / max(alpha * alpha, 1e-30) / max(obs_val_energy, 1e-30)
        alpha_30dB = float(np.sqrt(1e-3 / max(q_unit, 1e-300))) if q_unit > 0 else None
        alpha_20dB = float(np.sqrt(1e-2 / max(q_unit, 1e-300))) if q_unit > 0 else None
        # layer changes of model perturbation (posthoc display only)
        layer_delta = {}
        for kk in PCS_KEYS:
            dm = m_p[kk] - m0[kk]  # wrong base? compute delta field relative to current model
            dm = m_p[kk] - model0[kk]
            layer_delta[kk] = {
                "top_mean": float(np.mean(dm[:37])),
                "middle_mean": float(np.mean(dm[37:65])),
                "deep_mean": float(np.mean(dm[65:])),
            }
        nonlinear.append({
            "direction_index": wi, "singular_value": wv["singular_value"],
            "alpha": float(alpha), "alpha_max_safe": float(alpha_max),
            "delta_control_norm": float(np.linalg.norm(dc)),
            "raw_nonlinear_relative_error_plus": rel_p,
            "raw_nonlinear_relative_error_minus": rel_m,
            "linear_val_raw_norm_l2": norm_lin,
            "nonlinear_val_raw_norm_l2_plus": norm_plus,
            "nonlinear_val_raw_norm_l2_minus": norm_minus,
            "linear_val_raw_energy": lin_val_energy,
            "val_obs_energy": obs_val_energy,
            "equivalent_alpha_at_30dB_noise_raw_norm": alpha_30dB,
            "equivalent_alpha_at_20dB_noise_raw_norm": alpha_20dB,
            "linear_vs_nonlinear_filtered_relative": float(
                np.linalg.norm(p_p - p0 - lin_raw) /
                max(np.linalg.norm(lin_raw), 1e-300)),
            "layer_mean_field_delta_from_current_model": layer_delta,
            "u_control": [float(x) for x in u],
        })
    np.savez_compressed(state_dir / "singular_vectors.npz", **saved_vectors)
    out = {
        "label": label, "projection_rmse_to_1x10": proj_err,
        "central_h": float(h_central), "row_info": row_info,
        "step_size_convergence": step_compare,
        "random_Jv_JTv_check": jtv_check,
        "filters": filter_results,
        "nonlinear_weak_direction_tests": nonlinear,
        "seconds": float(perf_counter() - t0),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="0:1")
    ap.add_argument("--grid", default="1x10")
    ap.add_argument("--h-steps", default="1e-4,3e-4,1e-3")
    ap.add_argument("--state", action="append", default=[],
                    help="label=model_npz or label=M0")
    ap.add_argument("--holdout-shots", default="1,5")
    ap.add_argument("--no-save-raw", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs/round7/cache")
    args = ap.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    h_list = [float(x) for x in args.h_steps.split(",") if x.strip()]
    hold = [int(x) for x in args.holdout_shots.split(",") if x.strip()]
    truth, _, m0 = truth_models()
    states = args.state if args.state else [
        "M0=M0",
        "d1_020=runs/round9/d1_traj/stage_01/iter_020_model.npz",
        "d1_060=runs/round9/d1_traj/stage_01/iter_060_model.npz",
        "d1_100=runs/round9/d1_traj/stage_01/iter_100_model.npz",
    ]
    wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
        build_wave(args.device, fdom=30.0, duration=0.8)
    source.Ricker(30.0)
    obs, obs_meta = get_observations7(wave, source, truth, 30.0, 0.8, C_MAIN,
                                      args.cache_dir, verify=False)
    grid = make_grid_from_token(args.grid, "linear", 0.1, 1.0)
    all_summary = {"grid": args.grid, "h_steps": h_list,
                   "holdout_shots_for_validation_test": hold,
                   "raw_difference_gathers_saved": not args.no_save_raw,
                   "states": {}}
    for tok in states:
        if "=" not in tok:
            raise ValueError(f"state token must label=path/M0: {tok}")
        label, src = tok.split("=", 1)
        if src == "M0":
            model = m0
        else:
            model = load_model_npz(Path(src))
        print(f"jacobian state {label} from {src}", flush=True)
        res = summarize_state(label, model, grid, wave, source, obs, h_list, out,
                              holdout_shots=hold, save_raw=not args.no_save_raw)
        all_summary["states"][label] = res
        save_json(out / "jacobian_summary.json", all_summary)
        print(f"jacobian state {label} done {res['seconds']:.1f}s", flush=True)
    # summary csv for quick reading
    rows = []
    for label, st in all_summary["states"].items():
        for fname, fr in st["filters"].items():
            he = fr["conditional_sw_Heff"]["global_lam1e-06"]
            hf = fr["fixed_sw_gram_singular_values_global"]
            cond_fixed = (hf[0] / max(hf[-1], 1e-30)) if hf else None
            row = {
                "state": label, "filter": fname,
                "cutoff_Hz": fr["cutoff_Hz"], "normalization": fr["normalization"],
                "condition_number_global": fr["condition_number_global"],
                "condition_number_column_normalized": fr["condition_number_column_normalized"],
                "sw_fixed_cond_global": cond_fixed,
                "sw_Heff_min_singular": he["singular_values"][-1],
                "sw_Heff_max_singular": he["singular_values"][0],
                "sw_Heff_cond": he["condition_number_singular"],
                "block_cos_phi_sw_max": fr["block_correlations_global"]["phi_sw"]["max_abs_cos"],
                "block_cos_cc_sw_max": fr["block_correlations_global"]["cc_sw"]["max_abs_cos"],
                "block_cos_phi_cc_max": fr["block_correlations_global"]["phi_cc"]["max_abs_cos"],
            }
            rows.append(row)
    save_csv(out / "jacobian_filter_summary.csv", rows)
    print("jacobian all done", flush=True)


if __name__ == "__main__":
    main()
