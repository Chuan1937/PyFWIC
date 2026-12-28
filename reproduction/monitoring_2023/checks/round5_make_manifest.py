#!/usr/bin/env python3
"""Build Round 5 manifest from completed runs in runs/round5."""
import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]


def describe(label):
    if label == "p5_baseline_A":
        return ("baseline", "A/10 baseline (30 Hz, uniform M0; Round-4 re-verification)", False)
    m = re.fullmatch(r"p5_single_f(\d+)", label)
    if m:
        txt = m.group(1)
        f = float(txt[:-2] + "." + txt[-2:]) if len(txt) >= 3 else float(txt)
        f = {"005": 5.0, "0075": 7.5, "010": 10.0, "015": 15.0,
             "020": 20.0, "030": 30.0}.get(txt, f)
        return ("single_freq", f"single band 10 Hz, 10 L-BFGS-B iters, Ricker fdom={f:g} Hz (t=0.8 s)", False)
    m = re.fullmatch(r"p5_window_t([\d.]+)_f(\d+)", label)
    if m:
        return ("window", f"single band 10 Hz, duration {m.group(1)} s, fdom={m.group(2)} Hz", False)
    seq = {"p5_seq_b": "six_stage_seq",
           "p5_seq_c": "six_stage_seq", "p5_seq_d": "six_stage_seq"}
    if label in seq:
        fdom = {"p5_seq_b": "5,10,15,20,30,30", "p5_seq_c": "5,5,10,15,20,30",
                "p5_seq_d": "10,10,15,20,30,30"}[label]
        return ("six_stage_seq", f"six-stage source fdom sequence {fdom} Hz at cutoffs A", False)
    if label == "p5_V0_archive":
        return ("V0", "archive PyFWI 0.1.9 as-is: original backend+FWI, PCS 0.75 forward / 4-3 gradient", True)
    if label == "p5_V1_original":
        return ("V1", "original archived FWI on corrected backend: failed at band 1 with non-finite objective (unbounded step)", True)
    if label == "p5_V2_current":
        return ("V2", "PR current bounded inverter (same as Round-5 baseline A)", False)
    if label.startswith("p5_branch_"):
        return ("branch", label.replace("p5_branch_", "consistent PCS chain: "), True)
    if label == "p5_gas300_A":
        return ("rock_physics_variant",
                "paired complete inversion with diagnostic rho_gas=0.30 g/cm3 (paper gas=0.10 main)", True)
    m = re.fullmatch(r"p5_cal_xi([\d.p-]+)_beta([\d.p-]+)", label)
    if m:
        return ("calibration", f"calibration xi={m.group(1)} beta={m.group(2)} tikhonov=0.01", False)
    m = re.fullmatch(r"p5_reg_xi([\d.p-]+)_beta([\d.p-]+)_reg([\d.p-]+)", label)
    if m:
        return ("regularization", f"top-3 refined reg={m.group(3)} (xi={m.group(1)}, beta={m.group(2)})", False)
    if label.startswith("p5_cross_"):
        return ("cross_validation", label.replace("p5_cross_", "source cross-validation "), False)
    return ("other", label, False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=REPO / "runs" / "round5")
    ap.add_argument("--out", type=Path,
                    default=MON / "results_round5" / "manifest.json")
    args = ap.parse_args()
    entries = []
    for d in sorted(args.runs_dir.iterdir()):
        if not d.is_dir() or d.name in ("cache", "logs") or d.name.startswith(("archive", "smoke", "hybrid")):
            continue
        if not (d / "summary.json").exists() or not (d / "pcs_staged/final.npz").exists():
            continue
        label = d.name
        section, description, diagnostic = describe(label)
        entries.append({"label": label, "section": section,
                        "display_name": description, "description": description,
                        "diagnostic": diagnostic,
                        "run": str(d.relative_to(REPO))})
    labels = {e["label"] for e in entries}
    if "p5_baseline_A" in labels and "p5_V2_current" not in labels:
        entries.append({
            "label": "p5_V2_current",
            "section": "V2",
            "display_name": "V2: PR current bounded inverter (exact config/result of p5_baseline_A)",
            "description": "Same 30 Hz observation, corrected backend, unified bounded inverter; exact result alias of p5_baseline_A",
            "diagnostic": False,
            "run": "runs/round5/p5_baseline_A",
        })
    entries.sort(key=lambda e: e["label"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print("wrote", args.out, "entries", len(entries))


if __name__ == "__main__":
    main()
