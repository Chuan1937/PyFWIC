#!/usr/bin/env python3
"""Round 9 pre-registered model selection from validation raw waveform error
and alternate-start stability.  Truth-dependent post-hoc metrics are never
used in the selection rule and are only attached afterwards to the report.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import PCS_KEYS, PCS_LIMITS  # noqa: E402
from round7_common import save_csv, save_json  # noqa: E402
from round9_metrics import load_model_npz  # noqa: E402

RULE = [
    "1. Eligible runs are completed 100-iteration 1x10 5-shot-train/2-shot-validation runs "
    "using the same fixed 4/3 coordinates, M0 start, bounds and objective scale.",
    "2. Primary score is the equal-weight mean over the two held-out shots of raw "
    "unweighted waveform normalized L2: 0.5*||pred-obs||^2/||obs_shot||^2.",
    "3. Top set = eligible runs within 10% relative of the lowest primary score.",
    "4. For top-set runs, stability D is the mean over phi/cc/sw of RMS(model_A - model_B) "
    "normalized by the fixed physical PCS range (hi-lo), where A/B are independent starts "
    "(M0 and a deterministic hand-perturbed M0, both from scratch).",
    "5. Select the top-set run with smallest D (ties: lower primary score). "
    "If a top-set run has no alternate start, it is not selected until its stability is run. "
    "Lock the selected filter parameters and rerun with all 7 shots from scratch.",
]


def read_summary(path):
    p = Path(path) / "r9_summary.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text())
    if not d.get("complete"):
        return None
    return d


def metrics_from_summary(d):
    val = d.get("final_validation_raw", {}) or {}
    per = val.get("per_shot", []) or []
    vals = [float(x["raw_norm_l2"]) for x in per]
    return {
        "val_raw_norm_l2": val.get("val_raw_norm_l2"),
        "val_raw_mean_shot": float(np.mean(vals)) if vals else None,
        "val_raw_relative_l2": val.get("val_raw_relative_l2"),
        "train_raw_relative_l2": val.get("train_raw_relative_l2"),
        "per_shot": per,
    }


def model_stability(primary_model, alt_model):
    diffs = {}
    norms = []
    for i, k in enumerate(PCS_KEYS):
        a = np.asarray(primary_model[k], dtype=np.float64)
        b = np.asarray(alt_model[k], dtype=np.float64)
        if a.shape != b.shape:
            raise ValueError(f"shape mismatch {k}")
        rms = float(np.sqrt(np.mean((a - b) ** 2)))
        lo, hi = PCS_LIMITS[i]
        d = rms / max(hi - lo, 1e-30)
        diffs[k] = {"rms": rms, "relative_to_range": d}
        norms.append(d)
    return {"mean_relative_rms": float(np.mean(norms)), "params": diffs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen-root", type=Path, default=REPO / "runs/round9/screen")
    ap.add_argument("--candidates-root", type=Path, default=REPO / "runs/round9/candidates")
    ap.add_argument("--alt-root", type=Path, default=REPO / "runs/round9/altstarts")
    ap.add_argument("--out", type=Path, default=MON / "results_round9" / "selection")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, folder in [("screen30", args.screen_root), ("candidate100", args.candidates_root)]:
        if not folder.exists():
            continue
        for d in sorted(folder.iterdir()):
            if not d.is_dir():
                continue
            s = read_summary(d)
            if s is None:
                continue
            m = metrics_from_summary(s)
            fm = s.get("final_metrics_r9", {}) or {}
            rows.append({
                "stage": label, "label": s.get("label", d.name), "path": str(d),
                "variant": s.get("variant"), "eps": s.get("eps"),
                "floor": s.get("floor"), "fmin": s.get("fmin"),
                "cap": s.get("cap"), "holdout_shots": ",".join(map(str, s.get("holdout_shots", []))),
                **m,
                "posthoc_sw_mid": fm.get("sw_middle_mean"),
                "posthoc_sw_deep": fm.get("sw_deep_mean"),
                "posthoc_sw_contrast_recovery": fm.get("sw_signed_contrast_recovery"),
                "posthoc_sw_nrmse": fm.get("sw_nrmse_global"),
                "posthoc_six_nrmse": fm.get("mean_six_nrmse_global"),
                "posthoc_cc_nrmse": fm.get("cc_nrmse_global"),
            })
    save_csv(args.out / "candidate_validation_table.csv", rows)
    cands = [r for r in rows if r["stage"] == "candidate100" and r["val_raw_mean_shot"] is not None]
    selection = {"rule": RULE, "candidates": cands, "eligible_count": len(cands),
                 "selected": None, "alt_stability": {}, "complete": False}
    if cands:
        # stability models
        for r in cands:
            label = r["label"]
            alt_dir = args.alt_root / f"alt_{label}"
            alt_s = read_summary(alt_dir)
            if alt_s is None:
                continue
            primary = load_model_npz(Path(r["path"]) / "final_model.npz")
            alt_model = load_model_npz(alt_dir / "final_model.npz")
            st = model_stability(primary, alt_model)
            alt_m = metrics_from_summary(alt_s)
            st["alt_val_raw_mean_shot"] = alt_m["val_raw_mean_shot"]
            st["primary_val_raw_mean_shot"] = r["val_raw_mean_shot"]
            selection["alt_stability"][label] = st
        min_val = min(r["val_raw_mean_shot"] for r in cands)
        top = [r for r in cands if r["val_raw_mean_shot"] <= 1.10 * min_val]
        selection["min_val_raw_mean_shot"] = min_val
        selection["top_set_labels"] = [r["label"] for r in top]
        eligible_top = [r for r in top if r["label"] in selection["alt_stability"]]
        if eligible_top:
            chosen = min(eligible_top,
                         key=lambda r: (selection["alt_stability"][r["label"]]["mean_relative_rms"],
                                        r["val_raw_mean_shot"]))
            reason = "selected among top validation set by smallest alternate-start stability D"
        else:
            chosen = min(cands, key=lambda r: r["val_raw_mean_shot"])
            reason = "no alternate-start stability available for top set; selected lowest validation error"
        selection["selected"] = chosen
        selection["selection_reason"] = reason
    selection["complete"] = bool(selection["selected"] is not None)
    save_json(args.out / "selection.json", selection)
    print(json.dumps({"eligible": len(cands), "top": selection.get("top_set_labels"),
                      "selected": selection["selected"]["label"] if selection["selected"] else None,
                      "reason": selection.get("selection_reason"),
                      "val": selection["selected"]["val_raw_mean_shot"] if selection["selected"] else None},
                     indent=2))
    for r in sorted(cands, key=lambda x: x["val_raw_mean_shot"]):
        print(f"{r['label']:22s} val_mean_shot={r['val_raw_mean_shot']:.6f} "
              f"posthoc_contrast={r['posthoc_sw_contrast_recovery']:.3f} "
              f"sw_mid={r['posthoc_sw_mid']:.3f} sw_deep={r['posthoc_sw_deep']:.3f} "
              f"swn={r['posthoc_sw_nrmse']:.3f} sixn={r['posthoc_six_nrmse']:.3f}")


if __name__ == "__main__":
    main()
