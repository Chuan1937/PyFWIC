#!/usr/bin/env python3
"""Rank Round 5 calibration grid and select stable top-3 for regularization tests.

Ranking is explicitly composite (not data error only):
  - 45% middle Sw RMSE / initial 0.30
  - 45% deep Sw RMSE / initial 0.60
  - 5% shallow Sw RMSE worsening beyond baseline
  - 5% other-parameter NRMSE worsening beyond baseline
  - boundary touch/near-bound and non-finite rejection penalties.
Stable top-3 prefer 6 finite bands, no abnormal status, no boundary touch and
no logged non-finite objective evaluations.
"""
import argparse
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path,
                    default=MON / "results_round5" / "tables")
    ap.add_argument("--out", type=Path,
                    default=MON / "results_round5")
    args = ap.parse_args()
    rows = list(csv.DictReader((args.tables / "final_overall.csv").open(
        newline="", encoding="utf-8")))
    cal = [r for r in rows if r["section"] == "calibration"]
    base = next((r for r in rows if r["label"] == "p5_baseline_A"), None)
    if not cal or base is None:
        raise SystemExit("calibration rows or baseline missing")
    base_top = fnum(base["sw_top_rmse"])
    keys = ["phi", "cc", "vp", "vs", "rho"]
    base_other = sum(fnum(base[f"nrmse_{k}"]) for k in keys) / len(keys)
    ranked = []
    for r in cal:
        b = json.loads(r["bounds_json"])
        max_touch = max(v["whole_touch"] for v in b.values())
        max_near = max(v["whole_near"] for v in b.values())
        nfin = int(fnum(r.get("n_nonfinite_logged_evals", 0)) or 0)
        n_abn = int(fnum(r.get("n_status_abnormal", 0)) or 0)
        n_max = int(fnum(r.get("n_status_maxiter", 0)) or 0)
        n_conv = int(fnum(r.get("n_status_converged", 0)) or 0)
        other = sum(fnum(r[f"nrmse_{k}"]) for k in keys) / len(keys)
        mid_r = fnum(r["sw_middle_rmse"]) / 0.30
        deep_r = fnum(r["sw_deep_rmse"]) / 0.60
        shallow_pen = 0.05 * max(0.0, fnum(r["sw_top_rmse"]) / max(base_top, 1e-12) - 1.0)
        other_pen = 0.05 * max(0.0, other / max(base_other, 1e-12) - 1.0)
        score = (0.45 * mid_r + 0.45 * deep_r + shallow_pen + other_pen
                 + 0.20 * max_touch + 0.02 * max_near + 0.005 * nfin)
        stable = (n_max + n_conv == 6 and n_abn == 0 and max_touch == 0.0
                  and nfin == 0)
        ranked.append({
            "label": r["label"],
            "xi": fnum(r["xi"]), "beta": fnum(r["beta"]),
            "tikhonov_x": fnum(r["tikhonov_x"]),
            "score": score,
            "stable": bool(stable),
            "sw_top_rmse": fnum(r["sw_top_rmse"]),
            "sw_middle_rmse": fnum(r["sw_middle_rmse"]),
            "sw_deep_rmse": fnum(r["sw_deep_rmse"]),
            "sw_top_mean": fnum(r["sw_top_mean"]),
            "sw_middle_mean": fnum(r["sw_middle_mean"]),
            "sw_deep_mean": fnum(r["sw_deep_mean"]),
            "nrmse_phi": fnum(r["nrmse_phi"]), "nrmse_cc": fnum(r["nrmse_cc"]),
            "nrmse_sw": fnum(r["nrmse_sw"]), "nrmse_vp": fnum(r["nrmse_vp"]),
            "nrmse_vs": fnum(r["nrmse_vs"]), "nrmse_rho": fnum(r["nrmse_rho"]),
            "other_nrmse_mean": other,
            "max_bound_touch": max_touch, "max_near_bound": max_near,
            "n_nonfinite_logged_evals": nfin,
            "n_abnormal_status": n_abn,
            "n_status_maxiter": n_max, "n_status_converged": n_conv,
            "ref30_last_cutoff_unified_final": fnum(
                r.get("ref30_last_cutoff_unified_final", "nan")),
            "elapsed_s": fnum(r.get("elapsed_s", "nan")),
            "total_evaluations_nfev": fnum(r.get("total_evaluations_nfev", "nan")),
        })
    ranked.sort(key=lambda x: (not x["stable"], x["score"]))
    stable = [r for r in ranked if r["stable"]]
    selected = (stable + [r for r in ranked if not r["stable"]])[:3]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if ranked:
        with (out / "tables" / "calibration_ranking.csv").open(
                "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ranked[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(ranked)
    payload = {
        "rule": {
            "score": "0.45*(mid/0.30)+0.45*(deep/0.60)+0.05*max(0,top/base_top-1)+"
                     "0.05*max(0,other_nrmse/base_other-1)+0.20*max_bound_touch+"
                     "0.02*max_near_bound+0.005*n_nonfinite",
            "baseline_top_rmse": base_top,
            "baseline_other_nrmse_mean": base_other,
            "stable": "6 bands finite; no abnormal status; max bound touch=0; no non-finite logged eval",
        },
        "n_calibration_runs": len(ranked),
        "n_stable": len(stable),
        "selected_top3": selected,
        "all_ranking": ranked,
    }
    (out / "top3.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                                   encoding="utf-8")
    print("ranking:")
    for i, r in enumerate(ranked[:10], 1):
        print(f"{i:2d} {r['label']:28s} stable={r['stable']} score={r['score']:.6f} "
              f"mid={r['sw_middle_rmse']:.6f} deep={r['sw_deep_rmse']:.6f} "
              f"top={r['sw_top_rmse']:.6f} touch={r['max_bound_touch']:.4f} "
              f"nfin={r['n_nonfinite_logged_evals']}")
    print("selected top3:", [r["label"] for r in selected])


if __name__ == "__main__":
    main()
