#!/usr/bin/env python3
"""Run the bounded Round-5 inversion with a consistent 0.75 or 4/3 PCS chain."""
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

import invert  # noqa: E402
import round4_common  # noqa: E402
import round5_run  # noqa: E402
from round5_pcs_chain import pcs_to_dv_coeff  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--device", default="1:0")
    ap.add_argument("--vp-coeff", type=float, choices=(0.75, 4.0 / 3.0),
                    default=0.75)
    ap.add_argument("--xi", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tikhonov-x", type=float, default=0.01)
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs" / "round5" / "cache")
    ap.add_argument("--no-cache-verify", action="store_true")
    args = ap.parse_args()

    original_invert = invert.pcs_to_dv
    original_r4 = round4_common.pcs_to_dv
    coeff = float(args.vp_coeff)

    def convert(model, gradient=None):
        return pcs_to_dv_coeff(model, coeff, gradient=gradient)

    invert.pcs_to_dv = convert
    round4_common.pcs_to_dv = convert
    argv = [
        "round5_run.py", "--out", str(args.out), "--label", args.label,
        "--device", args.device, "--frequencies", "A", "--fdom", "30",
        "--duration", "0.8", "--iterations", "10",
        "--xi", str(args.xi), "--beta", str(args.beta),
        "--tikhonov-x", str(args.tikhonov_x),
        "--obs-cache-dir", str(args.cache_dir), "--no-ref-eval",
    ]
    if args.no_cache_verify:
        argv.append("--no-cache-verify")
    old_argv = sys.argv
    sys.argv = argv
    try:
        round5_run.main()
    finally:
        sys.argv = old_argv
        invert.pcs_to_dv = original_invert
        round4_common.pcs_to_dv = original_r4

    # annotate run.json / summary with the branch coefficient
    run_json = args.out / "run.json"
    if run_json.exists():
        meta = json.loads(run_json.read_text(encoding="utf-8"))
        meta["config"]["vp_mu_coeff"] = coeff
        meta["config"]["branch"] = "0.75_consistent" if coeff < 1 else "4/3_paper_consistent"
        meta["branch_checks"] = "results_round5/branch_checks.json"
        run_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    sp = args.out / "summary.json"
    if sp.exists():
        summary = json.loads(sp.read_text(encoding="utf-8"))
        summary["vp_mu_coeff"] = coeff
        summary["branch"] = "0.75_consistent" if coeff < 1 else "4/3_paper_consistent"
        sp.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    print("branch run finished", args.label, "coeff", coeff, flush=True)


if __name__ == "__main__":
    main()
