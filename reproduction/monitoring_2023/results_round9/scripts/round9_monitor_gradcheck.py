#!/usr/bin/env python3
"""Focused block directional-derivative check for the shared-background
double-difference monitor objective with larger FD steps (float32-safe)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
MON = HERE.parent; REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]
from case import PCS_KEYS
from round5_common import build_wave
from round7_common import C_MAIN, get_observations7, save_json, truth_models
from round9_core import make_trace_mask
from round9_metrics import load_model_npz
from round9_monitor import MonitorObjective, check_monitor_directional, make_scenario

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="0:1")
ap.add_argument("--baseline", type=Path, default=REPO / "runs/round8/rel_raw_d1_2d/final_model.npz")
ap.add_argument("--out", type=Path, default=REPO / "runs/round9/monitor_gradcheck.json")
args = ap.parse_args()
base_truth, mon_truth, _, _ = make_scenario("default")
wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
    build_wave(args.device, fdom=30.0, duration=0.8)
source.Ricker(30.0)
obs_b, _ = get_observations7(wave, source, base_truth, 30.0, 0.8, C_MAIN,
                             REPO / "runs/round7/cache", verify=False)
obs_m, _ = get_observations7(wave, source, mon_truth, 30.0, 0.8, C_MAIN,
                             REPO / "runs/round7/cache", verify=False)
baseline = load_model_npz(args.baseline)
obj = MonitorObjective(wave, obs_b, obs_m, 10.0, baseline, fixed_bg=False,
                       dd_weight=0.1, reg_l1=0.001, reg_tv=0.001, tikhonov_x=0.01)
x = np.concatenate([baseline[k].ravel() for k in PCS_KEYS] + [np.zeros(10000)])
res = check_monitor_directional(obj, x, h_values=(1e-2, 3e-3, 1e-3), seed=9911)
res["note"] = ("shared-background raw two-vintage + dd weight 0.1 objective; "
               "blocks phi, cc, sw_baseline, delta; larger steps avoid float32 noise")
save_json(args.out, res)
print(json.dumps({"all_sign_agree": res["all_sign_agree"],
                  "max_relative": res["max_relative"]}, indent=2))
for r in res["checks"]:
    print(r["group"], r["h"], f"adj={r['adjoint']:.4e} fd={r['fd']:.4e} rel={r['relative']:.3f} sign={r['sign_agree']}")
