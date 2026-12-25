#!/usr/bin/env python3
"""Run full bounded inversion with a diagnostic gas density (0.30 g/cm3)."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(MON))
sys.path.insert(0, str(HERE))

import invert  # noqa: E402
import round4_common  # noqa: E402
import round5_common  # noqa: E402
import round5_run  # noqa: E402
from round5_pcs_chain import pcs_to_dv_coeff  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--rho-gas", type=float, default=300.0)
    ap.add_argument("--device", default="1:0")
    ap.add_argument("--xi", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tikhonov-x", type=float, default=0.01)
    ap.add_argument("--cache-dir", type=Path,
                    default=REPO / "runs" / "round5" / "cache_rho_gas")
    args = ap.parse_args()
    sims = []
    for mod in (invert, round4_common, round5_common):
        if hasattr(mod, "pcs_to_dv"):
            sims.append((mod, mod.pcs_to_dv))
    rho = float(args.rho_gas)

    def convert(model, gradient=None):
        return pcs_to_dv_coeff(model, 4.0 / 3.0, gradient=gradient, rho_gas=rho)

    # round5_common.pcs_to_dv is called with one positional arg for truth
    def convert_one(model, gradient=None):
        return pcs_to_dv_coeff(model, 4.0 / 3.0, gradient=gradient, rho_gas=rho)

    invert.pcs_to_dv = convert
    round4_common.pcs_to_dv = convert
    round5_common.pcs_to_dv = convert_one
    old_run_convert = getattr(round5_run, "pcs_to_dv", None)
    round5_run.pcs_to_dv = convert_one
    argv = [
        "round5_run.py", "--out", str(args.out), "--label", args.label,
        "--device", args.device, "--frequencies", "A", "--fdom", "30",
        "--duration", "0.8", "--iterations", "10",
        "--xi", str(args.xi), "--beta", str(args.beta),
        "--tikhonov-x", str(args.tikhonov_x),
        "--obs-cache-dir", str(args.cache_dir),
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        round5_run.main()
    finally:
        sys.argv = old_argv
        for mod, fn in sims:
            if mod is round5_common:
                mod.pcs_to_dv = fn
            else:
                mod.pcs_to_dv = fn
        if old_run_convert is not None:
            round5_run.pcs_to_dv = old_run_convert
    run_json = args.out / "run.json"
    if run_json.exists():
        meta = json.loads(run_json.read_text(encoding="utf-8"))
        meta["config"]["rho_gas_kg_m3"] = rho
        meta["config"]["rock_physics_variant"] = "gas density sensitivity (not paper Table 1)"
        meta["config"]["pair_baseline"] = "p5_baseline_A (rho_gas=100 kg/m3, paper Table 1)"
        run_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    sp = args.out / "summary.json"
    if sp.exists():
        summary = json.loads(sp.read_text(encoding="utf-8"))
        summary["rho_gas_kg_m3"] = rho
        sp.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    print("rho-gas run finished", args.label, "rho_gas", rho, flush=True)


if __name__ == "__main__":
    main()
