#!/usr/bin/env python3
"""Evaluate final models under the common paper (4/3) 30 Hz unified objective.

Used for V0/V1/V2 and branch runs, which use original FWI or alternative PCS
coefficients and may not have the Round-5 reference evaluation yet.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(MON))
sys.path.insert(0, str(HERE))

from case import PCS_KEYS, layered_models  # noqa: E402
from round4_common import unified_objective_value  # noqa: E402
from round5_common import build_wave, get_observations  # noqa: E402

CUTOFFS = [10.0, 20.0, 25.0, 35.0, 40.0, 55.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, action="append", required=True)
    ap.add_argument("--device", default="1:0")
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs" / "round5" / "cache")
    ap.add_argument("--tikhonov-x", type=float, default=0.01)
    args = ap.parse_args()
    wave, pcs, elastic, uniform_pcs, params, sources, receivers, nrs, nrw, source = build_wave(
        args.device, fdom=30.0, duration=0.8)
    truth_pcs = {k: np.asarray(pcs[0][k], dtype=np.float64) for k in PCS_KEYS}
    obs, meta = get_observations(wave, source, truth_pcs, 30.0, 0.8,
                                 args.cache_dir, args.device, verify=False)
    for run in args.run:
        run = run.resolve()
        models = np.load(run / "models.npz")
        start = {k: np.asarray(models[f"start_pcs_{k}"], dtype=np.float64) for k in PCS_KEYS}
        if not (run / "pcs_staged/final.npz").exists():
            print("skip", run, "no final")
            continue
        fin = np.load(run / "pcs_staged/final.npz")
        final = {k: np.asarray(fin[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}
        rows = []
        for cutoff in CUTOFFS:
            uf, df, pf = unified_objective_value(wave, obs, final, cutoff,
                                                 tikhonov_x=args.tikhonov_x)
            u0, d0, p0 = unified_objective_value(wave, obs, start, cutoff,
                                                 tikhonov_x=args.tikhonov_x)
            rows.append({
                "cutoff_Hz": float(cutoff),
                "start_unified": float(u0), "start_data": float(d0), "start_penalty": float(p0),
                "final_unified": float(uf), "final_data": float(df), "final_penalty": float(pf),
                "ratio_final_start": float(uf / u0) if u0 else None,
                "relative_reduction": float((u0 - uf) / u0) if u0 else None,
            })
        ev = {"observations": meta, "bands": rows,
              "sum_final_data": float(sum(r["final_data"] for r in rows)),
              "sum_start_data": float(sum(r["start_data"] for r in rows)),
              "evaluation_backend": "current corrected backend, case 4/3 unified objective",
              "tikhonov_x": args.tikhonov_x}
        sp = run / "summary.json"
        summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
        if "reference_30hz" in summary:
            summary["reference_30hz_previous_own_eval"] = summary["reference_30hz"]
        summary["reference_30hz"] = ev
        if "source_audits" in summary and meta not in summary["source_audits"]:
            summary["source_audits"].append(meta)
        sp.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
        print("evaluated", run.name, "final J55", rows[-1]["final_unified"],
              "ratio", rows[-1]["ratio_final_start"], flush=True)


if __name__ == "__main__":
    main()
