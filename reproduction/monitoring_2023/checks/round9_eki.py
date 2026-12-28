#!/usr/bin/env python3
"""Round 9 P1-3 data-driven ensemble subspace (ETKF) test on 1x10 controls.

Builds 16-32 smooth correlated perturbations around a uniform-M0 derived
background with equal-spaced linear B-spline vertical controls and several
correlation lengths.  Compares pure random smooth perturbations against
perturbations projected onto the leading observable directions of the training
shot Jacobian.  The ensemble Kalman/ETKF update is performed in a compressed
training-data PCA subspace (N x N ensemble space, no full data covariance),
followed by deterministic waveform L-BFGS refinement.  Truth is used only for
synthesizing observations and post-hoc metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import DT, PCS_KEYS, PCS_LIMITS, save_arrays  # noqa: E402
from invert import pressure  # noqa: E402
from round5_common import build_wave  # noqa: E402
from round5_pcs_chain import pcs_to_dv_coeff  # noqa: E402
from round6_core import make_grid_from_token  # noqa: E402
from round7_common import (C_MAIN, get_observations7, save_csv, save_json,  # noqa: E402
                           truth_models)
from round9_core import (Round9Objective, build_gain, default_nfft,  # noqa: E402
                         make_trace_mask, raw_validation_error, solve_lbfgs_traj)
from round9_metrics import full_metrics, load_model_npz  # noqa: E402

NR = 288
NS = 7


def filtered_residual_vector(pred, pipe, obs, train_cols, E_train):
    diff = (np.asarray(pred, dtype=np.float32) -
            np.asarray(obs, dtype=np.float32)).astype(np.float32)
    z = pipe.forward(diff).astype(np.float64)
    z = z[:, train_cols].ravel() / np.sqrt(max(E_train, 1e-30))
    return z.astype(np.float32)


def filtered_obs_vector(pipe, obs, train_cols, E_train=None):
    z = pipe.forward(obs).astype(np.float64)
    ztr = z[:, train_cols].ravel()
    if E_train is None:
        E_train = float(np.sum(ztr * ztr))
    return (ztr / np.sqrt(max(E_train, 1e-30))).astype(np.float32), float(E_train), z


def controls_to_model(grid, c):
    y = np.asarray(c, dtype=np.float64) / grid.d_flat
    return grid.expand_dict(y), y


def model_to_controls(grid, model):
    y = grid.project(model)
    return np.asarray(y * grid.d_flat, dtype=np.float64)


def make_smooth_prior(grid, c0, n_members, seed, corr_lengths=(2.0, 5.0, 10.0),
                      amp_fraction=0.04):
    rng = np.random.default_rng(int(seed))
    npar = c0.size
    C = np.zeros((npar, n_members), dtype=np.float64)
    lengths = np.zeros(n_members, dtype=np.float64)
    for i in range(n_members):
        ell = float(corr_lengths[i % len(corr_lengths)])
        lengths[i] = ell
        for k in PCS_KEYS:
            sl = grid.offsets[k]
            n = sl.stop - sl.start
            # controls are nx x nz flattened? Grid6 y shape (nz,nx); c layout same
            nz = grid.nz[k]; nx = grid.nx[k]
            if nx != 1:
                raise ValueError("EKI script supports 1xN vertical grids only")
            centers = (np.arange(nz, dtype=np.float64) + 0.5) / max(nz, 1)
            Cov = np.exp(-0.5 * ((centers[:, None] - centers[None, :]) / max(ell / max(nz, 1), 1e-6)) ** 2)
            L = np.linalg.cholesky(Cov + 1e-10 * np.eye(nz))
            z = L @ rng.standard_normal(nz)
            i_k = PCS_KEYS.index(k)
            lo, hi = PCS_LIMITS[i_k]
            amp = float(amp_fraction) * float(hi - lo)
            C[sl, i] = amp * z
    # center perturbations across ensemble, add background, clip
    C = C - C.mean(axis=1, keepdims=True)
    c = c0[:, None] + C
    # clip
    lo = np.empty(npar); hi = np.empty(npar)
    for k in PCS_KEYS:
        sl = grid.offsets[k]; i_k = PCS_KEYS.index(k)
        lo[sl] = PCS_LIMITS[i_k][0]; hi[sl] = PCS_LIMITS[i_k][1]
    c = np.clip(c, lo[:, None], hi[:, None])
    return c, lengths


def spread_stats(grid, c):
    out = {}
    for k in PCS_KEYS:
        sl = grid.offsets[k]; i_k = PCS_KEYS.index(k)
        lo, hi = PCS_LIMITS[i_k]
        vals = c[sl, :]
        out[k] = {
            "std_mean": float(np.mean(np.std(vals, axis=1))),
            "std_max": float(np.max(np.std(vals, axis=1))),
            "relative_range_mean": float(np.mean(np.std(vals, axis=1)) / max(hi - lo, 1e-30)),
            "ensemble_mean": float(np.mean(vals)),
            "ensemble_range": float(np.max(vals) - np.min(vals)),
        }
    return out


def build_residual_vector_function(grid, wave, obs, pipe, train_cols, E_train):
    z_obs = pipe.forward(obs).astype(np.float64)[:, train_cols].ravel() / np.sqrt(max(E_train, 1e-30))

    def rvec(c):
        model, _ = controls_to_model(grid, c)
        pred = pressure(wave, pcs_to_dv_coeff(model, C_MAIN)).copy()
        return filtered_residual_vector(pred, pipe, obs, train_cols, E_train), model
    return rvec, z_obs.astype(np.float32)


def compute_param_jacobian_grid(rvec, grid, c0, h=3e-4):
    npar = c0.size
    r0, _ = rvec(c0)
    J = np.empty((npar, r0.size), dtype=np.float32)
    lo, hi = np.empty(npar), np.empty(npar)
    for k in PCS_KEYS:
        sl = grid.offsets[k]; ik = PCS_KEYS.index(k)
        lo[sl] = PCS_LIMITS[ik][0]; hi[sl] = PCS_LIMITS[ik][1]
    sides = []
    for p in range(npar):
        step = float(h)
        if c0[p] + step > hi[p] + 1e-12:
            step = -float(h)
        cp = c0.copy(); cp[p] += step
        rp, _ = rvec(cp)
        J[p] = ((rp.astype(np.float64) - r0.astype(np.float64)) / step).astype(np.float32)
        sides.append("fwd" if step > 0 else "bwd")
    H = np.zeros((npar, npar), dtype=np.float64)
    for i in range(0, J.shape[1], 4096):
        A = J[:, i:i + 4096].astype(np.float64)
        H += A @ A.T
    H = 0.5 * (H + H.T)
    ev, U = np.linalg.eigh(H)
    idx = np.argsort(ev)[::-1]
    ev = np.clip(ev[idx], 0.0, None)
    U = U[:, idx]
    sv = np.sqrt(ev)
    return J, sv, U, sides


def run_eki_case(grid, wave, obs, pipe, train_cols, E_train, z_obs_vec, c0,
                 seed, mode, n_members, n_iter, reg_alpha, pca_max_modes,
                 prior_lengths, P_obs=None, obs_noise_rel=0.0):
    t0 = perf_counter()
    c, lengths = make_smooth_prior(grid, c0, n_members, seed, prior_lengths)
    if mode == "observable":
        if P_obs is None:
            raise ValueError("observable mode needs P_obs")
        C = c - c0[:, None]
        C = P_obs @ C
        npar0 = c0.size
        lo0 = np.empty(npar0); hi0 = np.empty(npar0)
        for k in PCS_KEYS:
            sl = grid.offsets[k]; ik = PCS_KEYS.index(k)
            lo0[sl] = PCS_LIMITS[ik][0]; hi0[sl] = PCS_LIMITS[ik][1]
        c = np.clip(c0[:, None] + C, lo0[:, None], hi0[:, None])
    z_obs_full = pipe.forward(obs).astype(np.float32)
    obs_vec = z_obs_vec.astype(np.float64)
    spread_initial = spread_stats(grid, c)
    rows = []
    total_forward = 0
    for it in range(1, int(n_iter) + 1):
        ti = perf_counter()
        npar = c0.size
        Z = np.empty((obs_vec.size, n_members), dtype=np.float32)
        losses = []
        for i in range(n_members):
            model, _ = controls_to_model(grid, c[:, i])
            pred = pressure(wave, pcs_to_dv_coeff(model, C_MAIN)).copy()
            total_forward += 1
            Z[:, i] = filtered_residual_vector(pred, pipe, obs, train_cols, E_train)
            # objective-like training loss
            losses.append(float(0.5 * np.sum(Z[:, i].astype(np.float64) ** 2)))
        meanZ = Z.mean(axis=1)
        BtB = np.zeros((n_members, n_members), dtype=np.float64)
        Bt_rbar = np.zeros(n_members, dtype=np.float64)
        rbar = meanZ.astype(np.float64) - obs_vec
        for i0 in range(0, Z.shape[0], 8192):
            Zc = Z[i0:i0 + 8192, :].astype(np.float64)
            Bc = Zc - meanZ[i0:i0 + 8192].astype(np.float64)[:, None]
            BtB += Bc.T @ Bc
            Bt_rbar += Bc.T @ rbar[i0:i0 + 8192]
        BtB = 0.5 * (BtB + BtB.T)
        ev, V = np.linalg.eigh(BtB)
        idx = np.argsort(ev)[::-1]
        ev = np.clip(ev[idx], 0.0, None)
        V = V[:, idx]
        s = np.sqrt(ev)
        # retain modes by energy 99% capped
        tot_ev = max(float(ev.sum()), 1e-300)
        cum = np.cumsum(ev) / tot_ev
        r_energy = int(np.searchsorted(cum, 0.99) + 1)
        r_e = min(int(pca_max_modes), n_members - 1, max(1, r_energy))
        keep = np.arange(r_e)
        sk = s[keep]; evk = ev[keep]; Vk = V[:, keep]
        # regularized observation variance scalar in ensemble space
        r_reg = float(reg_alpha) * max(float(np.mean(evk)) / max(n_members - 1, 1), 1e-30)
        denom = evk + (n_members - 1) * r_reg
        # U^T rbar = diag(1/s) V^T Bt_rbar
        Utrbar = np.where(sk > 1e-30, (Vk.T @ Bt_rbar) / np.maximum(sk, 1e-30), 0.0)
        innovation_red = -Utrbar
        A = c - c.mean(axis=1, keepdims=True)
        factor_mean = np.where(evk > 1e-30, sk / np.maximum(denom, 1e-30), 0.0)
        dxbar = A @ Vk @ (factor_mean * innovation_red)
        factor_t = np.sqrt(np.maximum((n_members - 1) * r_reg, 0.0) /
                           np.maximum(denom, 1e-30))
        # transform retained anomalies: A_new = A [I - Vk(I - T)Vk^T]
        A_new = A - A @ Vk @ ((1.0 - factor_t)[:, None] * (Vk.T))
        c_new = c.mean(axis=1, keepdims=True) + dxbar[:, None] + A_new
        # Clip controls to bounds
        lo = np.empty(npar); hi = np.empty(npar)
        for k in PCS_KEYS:
            sl = grid.offsets[k]; ik = PCS_KEYS.index(k)
            lo[sl] = PCS_LIMITS[ik][0]; hi[sl] = PCS_LIMITS[ik][1]
        before_clip = c_new.copy()
        c_new = np.clip(c_new, lo[:, None], hi[:, None])
        clipped_frac = float(np.mean(c_new != before_clip))
        c = c_new
        sp = spread_stats(grid, c)
        rows.append({
            "iteration": it, "ensemble_size": int(n_members),
            "retained_modes": int(r_e), "modes_for_99pct_energy": int(r_energy),
            "retained_energy_fraction": float(evk.sum() / tot_ev),
            "singular_values": [float(x) for x in sk],
            "regularization_r_reg": float(r_reg),
            "reg_alpha": float(reg_alpha),
            "mean_training_loss_before": float(np.mean(losses)),
            "mean_control_displacement_from_prior": float(
                np.linalg.norm(c.mean(axis=1) - c0)),
            "spread": sp, "clipped_fraction": clipped_frac,
            "seconds_iteration": float(perf_counter() - ti),
            "forward_iteration": int(n_members),
        })
    # select deterministic start: ensemble mean
    c_mean = c.mean(axis=1)
    model_mean, y_mean = controls_to_model(grid, c_mean)
    spread_final = spread_stats(grid, c)
    return {
        "mode": mode, "seed": int(seed), "n_members": int(n_members),
        "iterations": int(n_iter), "reg_alpha": float(reg_alpha),
        "prior_corr_lengths": list(prior_lengths),
        "initial_spread": spread_initial, "final_spread": spread_final,
        "collapse_ratio_relative_range": {
            k: (spread_final[k]["relative_range_mean"] /
                max(spread_initial[k]["relative_range_mean"], 1e-30))
            for k in PCS_KEYS},
        "iterations_log": rows, "ensemble_controls_final": c.tolist(),
        "mean_controls": c_mean.tolist(),
        "ensemble_forward": int(total_forward),
        "seconds": float(perf_counter() - t0),
        "model_mean": model_mean,
        "y_mean": y_mean,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="0:1")
    ap.add_argument("--background-model", type=Path,
                    default=REPO / "runs/round9/d1_traj/stage_01/iter_100_model.npz")
    ap.add_argument("--grid", default="1x10")
    ap.add_argument("--variant", default="deconv")
    ap.add_argument("--eps", type=float, default=0.01)
    ap.add_argument("--floor", type=float, default=0.01)
    ap.add_argument("--cutoff", type=float, default=10.0)
    ap.add_argument("--holdout-shots", default="")
    ap.add_argument("--ensemble-size", type=int, default=16)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--seeds", default="101,202")
    ap.add_argument("--modes", default="pure,observable")
    ap.add_argument("--corr-lengths", default="2,5,10")
    ap.add_argument("--amp-fraction", type=float, default=0.04)
    ap.add_argument("--pca-max-modes", type=int, default=12)
    ap.add_argument("--reg-alpha", type=float, default=0.05)
    ap.add_argument("--obs-r-dirs", type=int, default=10)
    ap.add_argument("--refine-iters", type=int, default=20)
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs/round7/cache")
    args = ap.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    truth, _, m0 = truth_models()
    held = [int(x) for x in str(args.holdout_shots).split(",") if x.strip()]
    wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
        build_wave(args.device, fdom=30.0, duration=0.8)
    source.Ricker(30.0)
    obs, obs_meta = get_observations7(wave, source, truth, 30.0, 0.8, C_MAIN,
                                      args.cache_dir, verify=False)
    grid = make_grid_from_token(args.grid, "linear", 0.1, 1.0)
    base_model = load_model_npz(args.background_model)
    c0 = model_to_controls(grid, base_model)
    mask, shot_ids = make_trace_mask(held)
    train_cols = np.where(mask > 0)[0]
    nfft = default_nfft(obs.shape[0])
    gain, gm = build_gain(source, nfft, args.cutoff, args.variant, args.eps,
                          args.floor, 100.0, 2.0, 2.0)
    from round9_core import Pipeline
    pipe = Pipeline(obs.shape[0], args.cutoff, gain, variant=args.variant,
                    eps=args.eps, floor=args.floor, nfft=nfft)
    z_obs_vec, E_train, z_obs_full = filtered_obs_vector(pipe, obs, train_cols)
    rvec, _ = build_residual_vector_function(grid, wave, obs, pipe, train_cols, E_train)
    t0 = perf_counter()
    print(f"EKI computing 1x10 training-shot Jacobian at background ...", flush=True)
    J, sv, U, sides = compute_param_jacobian_grid(rvec, grid, c0, h=3e-4)
    r_obs = int(min(args.obs_r_dirs, U.shape[1]))
    P_obs = U[:, :r_obs] @ U[:, :r_obs].T
    sv_energy = float(np.sum(sv[:r_obs] ** 2) / max(np.sum(sv ** 2), 1e-300))
    save_arrays(out / "observable_directions.npz", U=U, sv=sv, P_obs=P_obs)
    print(f"EKI Jacobian done sec={perf_counter()-t0:.1f}s r_obs={r_obs} "
          f"sv_energy={sv_energy:.3f}", flush=True)
    summary = {
        "round": 9, "method": "compressed_ETKF_ensemble_subspace",
        "background_model": str(args.background_model),
        "grid": args.grid, "holdout_shots": held,
        "truth_used_for": "synthetic observations and post-hoc metrics only",
        "ensemble_size": args.ensemble_size, "eki_iterations": args.iterations,
        "seeds": [int(x) for x in args.seeds.split(",") if x.strip()],
        "modes": [x.strip() for x in args.modes.split(",") if x.strip()],
        "corr_lengths_controls": [float(x) for x in args.corr_lengths.split(",")],
        "amp_fraction": args.amp_fraction,
        "regularization_alpha": args.reg_alpha,
        "pca_max_modes": args.pca_max_modes,
        "compressed_data_space": "training-shot weighted filtered residual projected "
                                 "to ensemble anomaly PCA subspace (<= pca_max_modes); "
                                 "N x N ensemble solve, no full data covariance",
        "jacobian_observable_directions": {
            "r_obs": r_obs, "singular_values": [float(x) for x in sv],
            "energy_fraction_top_r": sv_energy,
            "definition": "left singular vectors of physical-control Jacobian of "
                          "training filtered residual; observable mode projects prior "
                          "perturbations onto top r_obs directions",
            "fd_side_one_sided_count": int(sum(1 for x in sides if x != "fwd")),
        },
        "background_metrics": full_metrics(base_model, truth)["summary"],
        "cases": {}, "complete": False,
    }
    save_json(out / "eki_summary.json", summary)
    obs_for_obj = obs
    gain_obj, gm_obj = build_gain(source, nfft, args.cutoff, args.variant, args.eps,
                                  args.floor, 100.0, 2.0, 2.0)
    for mode in summary["modes"]:
        for seed in summary["seeds"]:
            key = f"{mode}_seed{seed}"
            print(f"EKI case {key} start", flush=True)
            res = run_eki_case(
                grid, wave, obs, pipe, train_cols, E_train, z_obs_vec, c0, seed, mode,
                args.ensemble_size, args.iterations, args.reg_alpha,
                args.pca_max_modes, summary["corr_lengths_controls"],
                P_obs=P_obs)
            model_mean = res.pop("model_mean")
            y_mean = res.pop("y_mean")
            save_arrays(out / f"{key}_ensemble_mean_model.npz",
                        **{f"bl_{k}": model_mean[k] for k in PCS_KEYS})
            # deterministic refinement from ensemble mean on same training objective
            obj = Round9Objective(grid, wave, obs_for_obj, [args.cutoff], mask=mask,
                                  tikhonov_x=0.01, heldout_shots=held)
            obj.set_linear([args.cutoff], [1.0], [gain_obj], [args.variant], [gm_obj],
                           nfft=nfft)
            y0 = grid.project(model_mean)
            f0 = float(obj.value(y0))
            y_ref, h = solve_lbfgs_traj(obj, y0, args.refine_iters, log=False)
            model_ref = grid.expand_dict(y_ref)
            val = raw_validation_error(wave, model_ref, obs, held, shot_ids) if held \
                else {"available": False}
            res.update({
                "ensemble_mean_metrics": full_metrics(model_mean, truth)["summary"],
                "ensemble_mean_value": f0,
                "refinement_objective_initial": f0,
                "refinement_objective_final": h["objective_final"],
                "refinement_nit": h["nit"], "refinement_forward": h["forward"],
                "refinement_adjoint": h["adjoint"],
                "refinement_seconds": h["seconds"],
                "final_metrics": full_metrics(model_ref, truth)["summary"],
                "final_validation_raw": val,
                "total_forward": int(res["ensemble_forward"] + h["forward"] +
                                     (1 if held else 0)),
                "total_adjoint": int(h["adjoint"]),
            })
            save_arrays(out / f"{key}_final_model.npz",
                        **{f"bl_{k}": model_ref[k] for k in PCS_KEYS})
            summary["cases"][key] = res
            save_json(out / "eki_summary.json", summary)
            fm = res["final_metrics"]
            print(f"EKI {key}: spread_ratio="
                  f"{np.mean(list(res['collapse_ratio_relative_range'].values())):.3f} "
                  f"sw_mid={fm['sw_middle_mean']:.4f} sw_deep={fm['sw_deep_mean']:.4f} "
                  f"contrast={fm['sw_signed_contrast_recovery']:.3f} "
                  f"sw_nrmse={fm['sw_nrmse_global']:.4f} "
                  f"total_fwd={res['total_forward']} sec={res['seconds']:.1f}",
                  flush=True)
    summary["complete"] = True
    summary["seconds_total"] = float(perf_counter() - t0)
    save_json(out / "eki_summary.json", summary)
    # CSV
    rows = []
    for key, res in summary["cases"].items():
        fm = res["final_metrics"]
        rows.append({
            "case": key, "mode": res["mode"], "seed": res["seed"],
            "n_members": res["n_members"], "eki_iterations": res["iterations"],
            "mean_spread_ratio": float(np.mean(list(res["collapse_ratio_relative_range"].values()))),
            "sw_mid": fm["sw_middle_mean"], "sw_deep": fm["sw_deep_mean"],
            "sw_contrast_recovery": fm["sw_signed_contrast_recovery"],
            "sw_rmse_global": fm["sw_rmse_global"], "sw_nrmse": fm["sw_nrmse_global"],
            "six_nrmse": fm["mean_six_nrmse_global"],
            "cc_nrmse": fm["cc_nrmse_global"],
            "total_forward": res["total_forward"], "total_adjoint": res["total_adjoint"],
            "seconds": res["seconds"] + res["refinement_seconds"],
            "val_raw_mean_shot": (float(np.mean([x["raw_norm_l2"] for x in
                                                 res["final_validation_raw"]["per_shot"]]))
                                  if res["final_validation_raw"].get("available") else None),
        })
    save_csv(out / "eki_summary.csv", rows)
    print("EKI done", flush=True)


if __name__ == "__main__":
    main()
