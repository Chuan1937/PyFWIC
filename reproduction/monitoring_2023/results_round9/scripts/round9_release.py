#!/usr/bin/env python3
"""Round 9 P1 adaptive model-space release experiments.

Runs sequences of reduced-grid spectral-weighted stages followed by the same
raw full-2D multi-band release as Round-8 R2, for comparison at matched
observations and pipeline.  Starting checkpoint is an explicitly traced
uniform-M0 derived 1x10 weighted inversion (d1).
Grid tokens:
  standard      : 1x20, 1x40, 3x20, 9x40, 100x100 (nx x nz)
  background+res: bg<nzb>_r<nzr>_x<nmodes> (AdditiveGrid6)
  per-parameter : per_<phi_z>,<cc_z>,<sw_z>
  adaptive      : adaptive<n> builds vertical knots from the full-grid
                  weighted gradient variation of the current model (no truth)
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

from case import PCS_KEYS, PCS_LIMITS, save_arrays  # noqa: E402
from round5_common import build_wave  # noqa: E402
from round6_core import Grid6, make_grid_from_token  # noqa: E402
from round7_common import (C_MAIN, get_observations7, save_csv, save_json,  # noqa: E402
                           truth_models)
from round9_core import (Round9Objective, build_gain, default_nfft,  # noqa: E402
                         make_grid_any, make_trace_mask, solve_lbfgs_traj)
from round9_metrics import full_metrics, load_model_npz  # noqa: E402


def make_adaptive_basis(weights, n_controls):
    """Linear hat basis on weighted-quantile knot positions over rows 0..99."""
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    # small uniform floor so extreme low-gradient regions are not starved
    floor = 0.1 * float(np.mean(w)) if np.mean(w) > 0 else 1.0
    w = w + floor
    cdf = np.cumsum(w)
    cdf = cdf / max(cdf[-1], 1e-30)
    qs = np.linspace(0.0, 1.0, int(n_controls))
    # map quantiles to row positions, ensure endpoints 0 and 99, unique sorted
    pos = np.interp(qs, cdf, np.arange(100, dtype=np.float64))
    pos[0] = 0.0; pos[-1] = 99.0
    # merge near duplicates
    knots = []
    for p in pos:
        if not knots or p - knots[-1] > 0.5:
            knots.append(float(p))
    while len(knots) < n_controls:
        # insert largest gap midpoint
        gaps = np.diff(knots)
        i = int(np.argmax(gaps))
        knots.insert(i + 1, 0.5 * (knots[i] + knots[i + 1]))
    knots = np.asarray(sorted(knots)[:int(n_controls)], dtype=np.float64)
    Z = np.zeros((100, len(knots)), dtype=np.float64)
    for z in range(100):
        if z <= knots[0]:
            Z[z, 0] = 1.0
        elif z >= knots[-1]:
            Z[z, -1] = 1.0
        else:
            i = int(np.searchsorted(knots, z, side="right") - 1)
            i = min(max(i, 0), len(knots) - 2)
            t = (z - knots[i]) / max(knots[i + 1] - knots[i], 1e-30)
            Z[z, i] = 1.0 - t
            Z[z, i + 1] = t
    return Z, knots


def gradient_variation_weights(wave, obs, model, source, variant="deconv", eps=0.01,
                               floor=0.01, cutoff=10.0, nfft=None):
    """Data-derived row score from full 100x100 weighted-objective gradient."""
    full0 = make_grid_from_token("100x100", "linear", 0.1, 1.0)
    y = full0.project(model)
    gain, gm = build_gain(source, int(nfft or default_nfft(obs.shape[0])), cutoff,
                          variant, eps, floor, 100.0, 2.0, 2.0)
    mask, _ = make_trace_mask(())
    obj = Round9Objective(full0, wave, obs, [cutoff], mask=mask, tikhonov_x=0.01)
    obj.set_linear([cutoff], [1.0], [gain], [variant], [gm],
                   nfft=int(nfft or default_nfft(obs.shape[0])))
    loss, gy, det = obj.fg(y)
    scale = full0.d_flat
    # grad wrt physical controls c = grad_y / scale (scale = sqrt(d))
    gc = {k: (gy[full0.offsets[k]] / scale[full0.offsets[k]]).reshape(100, 100)
          for k in PCS_KEYS}
    # row score = integrated squared vertical gradient + lateral variation of gradient
    score = np.zeros(100, dtype=np.float64)
    for k in PCS_KEYS:
        g = gc[k]
        ddz = np.diff(g, axis=0, prepend=g[:1])
        ddx = np.diff(g, axis=1, prepend=g[:, :1])
        score += np.mean(g * g, axis=1) + np.mean(ddz * ddz, axis=1) + np.mean(ddx * ddx, axis=1)
    return score, {"full2d_gradient_loss": float(loss), "gradient_l2": float(np.linalg.norm(gy))}


def grid_for_stage(token, current_model, wave, obs, source, args, workdir):
    meta = {"token": token}
    if token.startswith("adaptive"):
        n = int(token[len("adaptive"):])
        score, gm = gradient_variation_weights(
            wave, obs, current_model, source, variant=args.variant, eps=args.eps,
            floor=args.floor, cutoff=args.stage_cutoff, nfft=args.nfft or None)
        Z, knots = make_adaptive_basis(score, n)
        grid = Grid6({k: Z for k in PCS_KEYS},
                     {k: np.ones((100, 1)) for k in PCS_KEYS}, args.xi, args.beta)
        meta.update({"adaptive_n": n, "knots": knots.tolist(),
                     "row_score": score.tolist(), "gradient_diag": gm,
                     "score_definition": "row mean of (g^2 + (dg/dz)^2 + (dg/dx)^2) "
                                         "over full-grid weighted gradient, 10% uniform floor"})
    else:
        grid = make_grid_any(token, "linear", args.xi, args.beta)
    return grid, meta


def run_stage_objective(grid, model, wave, obs, source, args, variant="deconv",
                        cutoff=10.0, iters=30, tag="", variant_override=None):
    nfft = int(args.nfft) if args.nfft > 0 else default_nfft(obs.shape[0])
    v = variant_override or variant
    gain, gm = build_gain(source, nfft, cutoff, v, args.eps, args.floor,
                          args.cap, args.fmin, args.fmax_extra)
    mask, _ = make_trace_mask(())
    obj = Round9Objective(grid, wave, obs, [cutoff], mask=mask, tikhonov_x=args.reg)
    obj.set_linear([cutoff], [1.0], [gain], [v], [gm], nfft=nfft)
    y0 = grid.project(model)
    proj_model = grid.expand_dict(y0)
    proj_err = {k: float(np.sqrt(np.mean((proj_model[k] - model[k]) ** 2)))
                for k in PCS_KEYS}
    f0 = float(obj.value(y0))
    nf0, na0 = obj.nf, obj.na
    y, h = solve_lbfgs_traj(obj, y0, iters, log=False)
    new_model = grid.expand_dict(y)
    return new_model, y, {
        "tag": tag, "grid_token": getattr(args, "_grid_token", ""),
        "cutoff_Hz": float(cutoff), "variant": v,
        "iterations_requested": int(iters), "nit": h["nit"],
        "objective_initial": f0, "objective_final": h["objective_final"],
        "forward": int(obj.nf - nf0), "adjoint": int(obj.na - na0),
        "seconds": h["seconds"], "projection_rmse_physical": proj_err,
        "gain_max": gm["gain_max"],
    }


def run_sequence(name, stages_spec, base_model, wave, obs, source, truth, args, out):
    ts = perf_counter()
    seq_dir = out / name
    seq_dir.mkdir(parents=True, exist_ok=True)
    model = {k: base_model[k].copy() for k in PCS_KEYS}
    summary = {"sequence": name, "base_checkpoint": str(args.init_model), "stages": [],
               "final_release": None}
    save_arrays(seq_dir / "initial_model.npz",
                **{f"bl_{k}": model[k] for k in PCS_KEYS})
    for si, (token, iters) in enumerate(stages_spec, 1):
        t0 = perf_counter()
        args._grid_token = token
        grid, gmeta = grid_for_stage(token, model, wave, obs, source, args, seq_dir)
        new_model, y, row = run_stage_objective(
            grid, model, wave, obs, source, args, variant=args.variant,
            cutoff=args.stage_cutoff, iters=iters, tag=f"{name}/stage{si}")
        row["stage"] = si; row["grid_meta"] = gmeta
        row["metrics_r9"] = full_metrics(new_model, truth)["summary"]
        row["seconds_total"] = float(perf_counter() - t0)
        summary["stages"].append(row)
        model = new_model
        save_arrays(seq_dir / f"stage_{si:02d}_model.npz",
                    **{f"bl_{k}": model[k] for k in PCS_KEYS})
        save_arrays(seq_dir / f"stage_{si:02d}_controls.npz",
                    y=np.asarray(y, dtype=np.float64))
        print(f"release {name} stage {si} {token} proj="
              f"{max(row['projection_rmse_physical'].values()):.2e} "
              f"sw_mid={row['metrics_r9']['sw_middle_mean']:.4f} "
              f"sw_deep={row['metrics_r9']['sw_deep_mean']:.4f} "
              f"contrast={row['metrics_r9']['sw_signed_contrast_recovery']:.3f} "
              f"sec={row['seconds_total']:.1f}", flush=True)
    # final raw 6-band 100x100 release
    rel = args.final_release
    if rel:
        full_grid = make_grid_from_token("100x100", "linear", args.xi, args.beta)
        rel_rows = []
        band_metrics = []
        for bi, (cutoff, nit) in enumerate(rel, 1):
            new_model, y, row = run_stage_objective(
                full_grid, model, wave, obs, source, args, variant="raw",
                cutoff=cutoff, iters=nit, tag=f"{name}/release{bi}",
                variant_override="raw")
            row["band"] = bi
            row["metrics_r9"] = full_metrics(new_model, truth)["summary"]
            rel_rows.append(row)
            band_metrics.append({"band": bi, "cutoff_Hz": cutoff,
                                 "metrics_r9": row["metrics_r9"],
                                 "objective_final": row["objective_final"]})
            model = new_model
            print(f"release {name} raw band {bi} {cutoff:g}Hz "
                  f"sw_mid={row['metrics_r9']['sw_middle_mean']:.4f} "
                  f"sw_deep={row['metrics_r9']['sw_deep_mean']:.4f} "
                  f"contrast={row['metrics_r9']['sw_signed_contrast_recovery']:.3f} "
                  f"sec={row['seconds']:.1f}", flush=True)
        save_arrays(seq_dir / "full2d_gate_model.npz",
                    **{f"bl_{k}": model[k] for k in PCS_KEYS})
        summary["final_release"] = rel_rows
        summary["final_release_metrics"] = band_metrics
    fm = full_metrics(model, truth)
    summary["final_metrics_r9"] = fm["summary"]
    summary["final_metrics_detail"] = fm["layers"]
    summary["seconds"] = float(perf_counter() - ts)
    summary["forward_total"] = int(sum([r["forward"] for r in summary["stages"]] +
                                       [r["forward"] for r in summary["final_release"] or []]))
    summary["adjoint_total"] = int(sum([r["adjoint"] for r in summary["stages"]] +
                                       [r["adjoint"] for r in summary["final_release"] or []]))
    summary["complete"] = True
    save_arrays(seq_dir / "final_model.npz",
                **{f"bl_{k}": model[k] for k in PCS_KEYS})
    save_json(seq_dir / "release_summary.json", summary)
    print(f"release {name} done sw_mid={summary['final_metrics_r9']['sw_middle_mean']:.4f} "
          f"sw_deep={summary['final_metrics_r9']['sw_deep_mean']:.4f} "
          f"contrast={summary['final_metrics_r9']['sw_signed_contrast_recovery']:.3f} "
          f"sec={summary['seconds']:.1f}", flush=True)
    return summary, model


def parse_sequences(text):
    seqs = []
    for part in str(text).split(";"):
        part = part.strip()
        if not part:
            continue
        name, rest = part.split("=", 1)
        stages = []
        for tok in rest.split(","):
            tok = tok.strip()
            if not tok:
                continue
            gridtok, iters = tok.split(":")
            stages.append((gridtok, int(iters)))
        seqs.append((name.strip(), stages))
    return seqs


def parse_release(text):
    if not text or str(text).strip().lower() == "none":
        return []
    out = []
    for tok in str(text).split(","):
        tok = tok.strip()
        if not tok:
            continue
        c, n = tok.split(":")
        out.append((float(c), int(n)))
    return out


def parse_state_token(text):
    if "=" in text:
        a, b = text.split("=", 1)
        return a.strip(), Path(b.strip())
    return Path(text).stem, Path(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="0:1")
    ap.add_argument("--init-model", type=Path,
                    default=REPO / "runs/round9/d1_traj/stage_01/iter_100_model.npz")
    ap.add_argument("--sequences", default=(
        "seq_uniform=1x20:30,1x40:30;"
        "seq_lateral=3x20:30,9x40:30;"
        "bg_res=bg10_r10_x3:30;"
        "perparam=per_10,20,40:30;"
        "adaptive40=adaptive40:30"))
    ap.add_argument("--final-release", default="10:10,20:10,25:10,35:10,40:10,55:10")
    ap.add_argument("--variant", default="deconv")
    ap.add_argument("--eps", type=float, default=0.01)
    ap.add_argument("--floor", type=float, default=0.01)
    ap.add_argument("--cap", type=float, default=100.0)
    ap.add_argument("--fmin", type=float, default=2.0)
    ap.add_argument("--fmax-extra", type=float, default=2.0)
    ap.add_argument("--stage-cutoff", type=float, default=10.0)
    ap.add_argument("--nfft", type=int, default=0)
    ap.add_argument("--xi", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--reg", type=float, default=0.01)
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs/round7/cache")
    ap.add_argument("--states", default="", help="optional alternate init state list")
    args = ap.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    rel = parse_release(args.final_release)
    args.final_release = rel
    seqs = parse_sequences(args.sequences)
    truth, _, m0 = truth_models()
    wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
        build_wave(args.device, fdom=30.0, duration=0.8)
    source.Ricker(30.0)
    obs, obs_meta = get_observations7(wave, source, truth, 30.0, 0.8, C_MAIN,
                                      args.cache_dir, verify=False)
    init_states = [parse_state_token(str(args.init_model))]
    if args.states:
        init_states = [parse_state_token(x) for x in args.states.split(";") if x.strip()]
    all_rows = []
    all_summaries = {}
    for slabel, spath in init_states:
        base_model = load_model_npz(spath)
        run_root = out if len(init_states) == 1 else out / slabel
        run_root.mkdir(parents=True, exist_ok=True)
        for name, stages in seqs:
            summ, model = run_sequence(name, stages, base_model, wave, obs, source,
                                       truth, args, run_root)
            summ["init_state_label"] = slabel
            all_summaries[f"{slabel}/{name}"] = summ
            fm = summ["final_metrics_r9"]
            row = {"init_state": slabel, "sequence": name,
                   "stages": ";".join(f"{t}:{n}" for t, n in stages),
                   "final_release": ";".join(f"{c:g}:{n}" for c, n in rel),
                   "sw_middle_mean": fm["sw_middle_mean"],
                   "sw_deep_mean": fm["sw_deep_mean"],
                   "sw_contrast_recovery": fm["sw_signed_contrast_recovery"],
                   "sw_rmse_global": fm["sw_rmse_global"],
                   "sw_nrmse_global": fm["sw_nrmse_global"],
                   "mean_six_nrmse_global": fm["mean_six_nrmse_global"],
                   "phi_nrmse_global": fm["phi_nrmse_global"],
                   "cc_nrmse_global": fm["cc_nrmse_global"],
                   "vp_nrmse_global": fm["vp_nrmse_global"],
                   "vs_nrmse_global": fm["vs_nrmse_global"],
                   "rho_nrmse_global": fm["rho_nrmse_global"],
                   "sw_if1_err_rows": fm["sw_interface1_error_rows"],
                   "sw_if2_err_rows": fm["sw_interface2_error_rows"],
                   "forward_total": summ["forward_total"],
                   "adjoint_total": summ["adjoint_total"],
                   "seconds": summ["seconds"]}
            all_rows.append(row)
            save_json(run_root / "release_summary_all.json", all_summaries)
            save_csv(run_root / "release_summary.csv", all_rows)
            print(f"SEQUENCE {name} FINAL sw_mid={fm['sw_middle_mean']:.4f} "
                  f"sw_deep={fm['sw_deep_mean']:.4f} "
                  f"contrast={fm['sw_signed_contrast_recovery']:.3f} "
                  f"sw_nrmse={fm['sw_nrmse_global']:.4f} "
                  f"sixNRMSE={fm['mean_six_nrmse_global']:.4f}", flush=True)
    save_json(out / "release_summary_all.json", all_summaries)
    save_csv(out / "release_summary.csv", all_rows)
    print("release experiments done", flush=True)


if __name__ == "__main__":
    main()
