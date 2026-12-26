#!/usr/bin/env python3
"""Release a validated reduced-grid checkpoint to the full 2-D Layered grid.

Loads bl_phi/bl_cc/bl_sw with shape/PCS-bound/hash/provenance checks (never a
known-interface checkpoint for an unknown-interface candidate), projects to the
target grid and continues staged waveform L-BFGS-B with full stage logging.
"""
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

from case import PCS_KEYS, PCS_LIMITS, layered_models, pcs_to_dv, save_arrays  # noqa: E402
from round6_core import (Objective6, center_profile, check_directional,  # noqa: E402
                         file_sha, init_run, load_model_checkpoint, make_grid_from_token,
                         model_metrics, save_csv, save_json, solve_lbfgs, write_final,
                         write_figures_paper, bounds_stats)
from round6_methods import build_context, finish, parse_float_list, standard_operator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--device", default="0:0")
    ap.add_argument("--fdom", type=float, default=30.0)
    ap.add_argument("--duration", type=float, default=0.8)
    ap.add_argument("--cutoffs", default="10,20,35,55")
    ap.add_argument("--iterations", type=int, default=6)
    ap.add_argument("--grid", default="100x100")
    ap.add_argument("--basis", choices=["linear", "block", "spline"], default="linear")
    ap.add_argument("--xi", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tikhonov-x", type=float, default=0.01)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--cache-dir", type=Path,
                    default=REPO / "runs" / "round6-main" / "cache")
    args = ap.parse_args()
    t0 = perf_counter()
    ctx = build_context(args, out=args.out)
    ctx["args"] = args
    model, prov = load_model_checkpoint(args.checkpoint, expected_shape=(100, 100),
                                         allow_known=False)
    prov["checkpoint_sha256_rechecked"] = file_sha(args.checkpoint)
    grid = make_grid_from_token(args.grid, args.basis, args.xi, args.beta)
    cutoffs = parse_float_list(args.cutoffs)
    stages = []
    for si, cutoff in enumerate(cutoffs, 1):
        y = grid.project(model)
        transfer = float(np.sqrt(np.mean((grid.expand(y) - np.stack(
            [model[k] for k in PCS_KEYS])) ** 2)))
        op = standard_operator(ctx["wave"], ctx["obs"], cutoff)
        obj = Objective6(grid, ctx["wave"], ctx["obs"], cutoff, op,
                         tikhonov_x=args.tikhonov_x)
        s0 = perf_counter()
        f0 = float(obj.value(y))
        y, nit, msg, hist = solve_lbfgs(obj, y, args.iterations)
        model = grid.expand_dict(y)
        row = {"stage": si, "grid": args.grid, "cutoff_Hz": float(cutoff),
               "transfer_rms": transfer, "iterations": int(nit), "message": msg,
               "objective_initial": f0, "objective_final": float(obj.value(y)),
               "forward": obj.nf, "adjoint": obj.na,
               "seconds": float(perf_counter() - s0),
               "metrics": model_metrics(model, ctx["truth"])}
        stages.append(row)
        save_arrays(ctx["out"] / f"stage_{si:02d}_model.npz",
                    **{f"bl_{k}": model[k] for k in PCS_KEYS})
        save_json(ctx["out"] / f"stage_{si:02d}_history.json", hist)
        print(f"warm_release stage {si} cutoff={cutoff} J={row['objective_final']:.5e} "
              f"sw_mid={row['metrics']['sw']['layers']['middle']['rmse']:.4f} "
              f"sw_deep={row['metrics']['sw']['layers']['deep']['rmse']:.4f} "
              f"sec={row['seconds']:.1f}", flush=True)
    summary = {"method": "warm_release_2d", "checkpoint": str(args.checkpoint),
               "provenance": prov, "grid": args.grid, "cutoffs_Hz": cutoffs,
               "iterations_per_stage": int(args.iterations),
               "stages": stages, "metrics": model_metrics(model, ctx["truth"]),
               "bounds": bounds_stats(model)}
    save_json(ctx["out"] / "warm_release_summary.json", summary)
    finish(ctx, model, extra={"method": "warm_release_2d",
                              "checkpoint": str(args.checkpoint),
                              "checkpoint_sha256": prov.get("sha256"),
                              "provenance": prov},
           plot=args.plot, args=args)
    ctx["elapsed_s"] = float(perf_counter() - t0)
    rp = ctx["out"] / "run.json"
    meta = json.loads(rp.read_text(encoding="utf-8"))
    meta["elapsed_s"] = ctx["elapsed_s"]
    save_json(rp, meta)
    sp = ctx["out"] / "summary.json"
    if sp.exists():
        sm = json.loads(sp.read_text(encoding="utf-8"))
        sm["elapsed_s"] = ctx["elapsed_s"]
        save_json(sp, sm)


if __name__ == "__main__":
    main()
