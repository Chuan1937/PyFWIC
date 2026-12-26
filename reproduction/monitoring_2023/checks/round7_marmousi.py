#!/usr/bin/env python3
"""Round 7 CPU audit of Marmousi Fig. 11 style original PCS two-period changes.

Computes 100*|ML-BL|/|BL| for Vp/Vs/rho at vp_mu_coeff in {4/3, 0.75} and
rho_gas in {100, 300} kg/m3, reporting whole-grid and reservoir A1/A2 extrema,
locations, paper fixed colour limits and clipped fractions.  No file or global
default is modified; no gas density is selected as a fitted author parameter.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import CS, DH, DV_KEYS, PCS_KEYS, PCS_LIMITS, load_models  # noqa: E402
from figures import PERCENT, RATIO  # noqa: E402
from round5_pcs_chain import pcs_to_dv_coeff  # noqa: E402
from round7_common import C_LEGACY, C_MAIN, save_csv, save_json  # noqa: E402

PAPER_MARM_PERCENT = {"vp": 6.20, "vs": 2.31, "rho": 4.46}
PAPER_FIG11_LIMITS = {"vp": (0.0, 6.2), "vs": (0.0, 2.31), "rho": (0.0, 4.46)}
ALPHA = {"vp": 0, "vs": 1, "rho": 2}


def region_masks(pcs):
    dsw = np.asarray(pcs[1]["sw"], dtype=np.float64) - np.asarray(pcs[0]["sw"], dtype=np.float64)
    return {
        "whole": np.ones_like(dsw, dtype=bool),
        "A1_decreasing_right": dsw < 0,
        "A2_increasing_left": dsw > 0,
        "outside": dsw == 0,
    }


def region_stats(pct, bl, ml, mask):
    v = np.asarray(pct, dtype=np.float64)[mask]
    if v.size == 0:
        return None
    idx = int(np.argmax(v))
    ys, xs = np.where(mask)
    row, col = int(ys[idx]), int(xs[idx])
    return {
        "n_cells": int(mask.sum()),
        "max_percent": float(v.max()),
        "min_percent": float(v.min()),
        "mean_percent": float(v.mean()),
        "max_row": row, "max_col": col,
        "max_z_m": float(row * DH), "max_x_m": float(col * DH),
        "bl_at_max": float(bl[mask][idx]), "ml_at_max": float(ml[mask][idx]),
        "bl_min": float(bl[mask].min()), "bl_max": float(bl[mask].max()),
        "ml_min": float(ml[mask].min()), "ml_max": float(ml[mask].max()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "runs" / "round7" / "cpu")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    pcs, _, _ = load_models("pcs")
    masks = region_masks(pcs)
    rows = []
    cases = {}
    for rho_gas in (100.0, 300.0):
        for coeff in (C_MAIN, C_LEGACY):
            clabel = "4/3" if abs(coeff - C_MAIN) < 1e-9 else "0.75"
            dv_bl = pcs_to_dv_coeff(pcs[0], coeff, rho_gas=rho_gas)
            dv_ml = pcs_to_dv_coeff(pcs[1], coeff, rho_gas=rho_gas)
            key = f"rho{rho_gas:g}_c{clabel}"
            cases[key] = {"vp_mu_coeff": coeff, "coeff_label": clabel,
                          "rho_gas_kg_m3": rho_gas, "dv_bl": dv_bl, "dv_ml": dv_ml,
                          "regions": {}}
            for dvk in DV_KEYS:
                bl = np.asarray(dv_bl[dvk], dtype=np.float64)
                ml = np.asarray(dv_ml[dvk], dtype=np.float64)
                pct = 100.0 * np.abs(ml - bl) / np.maximum(np.abs(bl), 1e-30)
                lo, hi = PAPER_FIG11_LIMITS[dvk]
                clipped = float(np.mean((pct < lo - 1e-9) | (pct > hi + 1e-9)))
                case_regions = {}
                for rname, mask in masks.items():
                    st = region_stats(pct, bl, ml, mask)
                    if st:
                        case_regions[rname] = st
                        rows.append({
                            "rho_gas_kg_m3": rho_gas, "vp_mu_coeff": coeff,
                            "vp_mu_coeff_label": clabel, "param": dvk,
                            "region": rname,
                            **{k: v for k, v in st.items() if k != "n_cells"},
                            "n_cells": st["n_cells"],
                            "paper_reported_percent": PAPER_MARM_PERCENT[dvk],
                            "paper_fixed_color_limit_lo": lo,
                            "paper_fixed_color_limit_hi": hi,
                            "clipped_fraction_by_paper_scale": clipped,
                        })
                whole = case_regions["whole"]
                case_regions["paper_scale_check"] = {
                    "paper_reported_percent": PAPER_MARM_PERCENT[dvk],
                    "paper_color_limit": [lo, hi],
                    "clipped_fraction": clipped,
                    "actual_max_percent": whole["max_percent"],
                    "actual_max_row": whole["max_row"],
                    "actual_max_col": whole["max_col"],
                }
                cases[key]["regions"][dvk] = case_regions
    # invariance vs rho and coeff
    invariants = {}
    for rho in (100.0, 300.0):
        a = cases[f"rho{rho:g}_c4/3"]["dv_bl"]
        b = cases[f"rho{rho:g}_c0.75"]["dv_bl"]
        for dvk in DV_KEYS:
            invariants[f"rho{rho:g}_{dvk}_max_abs_diff_c43_vs_c075_bl"] = float(
                np.max(np.abs(np.asarray(a[dvk]) - np.asarray(b[dvk]))))
            am = cases[f"rho{rho:g}_c4/3"]["dv_ml"]
            bm = cases[f"rho{rho:g}_c0.75"]["dv_ml"]
            invariants[f"rho{rho:g}_{dvk}_max_abs_diff_c43_vs_c075_ml"] = float(
                np.max(np.abs(np.asarray(am[dvk]) - np.asarray(bm[dvk]))))
    # expected default rho=100 extrema check
    default_check = {}
    for clabel in ("4/3", "0.75"):
        for dvk in DV_KEYS:
            default_check[f"{clabel}_{dvk}_max_pct"] = cases[
                f"rho100_c{clabel}"]["regions"][dvk]["whole"]["max_percent"]
    save_csv(out / "marmousi_fig11_audit.csv", rows)
    save_json(out / "marmousi_fig11_audit.json", {
        "description": "Marmousi original PCS two-period percent change audit (Fig. 11 check)",
        "default_rho_gas_kg_m3": 100.0,
        "paper_fig11_annotations_percent": PAPER_MARM_PERCENT,
        "cases": {k: {kk: vv for kk, vv in v.items() if kk not in ("dv_bl", "dv_ml")}
                  for k, v in cases.items()},
        "invariants": invariants,
        "default_check": default_check,
        "notes": [
            "Percent map is 100*|ML-BL|/|BL| pointwise before any clipping.",
            "Vs and rho are independent of vp_mu_coeff by construction; Vp changes with c.",
            "rho_gas=300 is a sensitivity comparison only and does not replace Table 1 rho_gas=0.10 g/cm3.",
            "Reported actual extrema separately from the paper fixed colorbar limits.",
        ],
    })
    # simple audit figure: c=4/3 and 0.75 at rho=100, percent maps with paper scales
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 5.0), layout="constrained")
    extent = (0, pcs[0]["phi"].shape[1] * DH / 1000.0,
              pcs[0]["phi"].shape[0] * DH / 1000.0, 0)
    for r, clabel in enumerate(("4/3", "0.75")):
        case = cases[f"rho100_c{clabel}"]
        for c, dvk in enumerate(DV_KEYS):
            bl = np.asarray(case["dv_bl"][dvk], dtype=np.float64)
            ml = np.asarray(case["dv_ml"][dvk], dtype=np.float64)
            pct = 100.0 * np.abs(ml - bl) / np.maximum(np.abs(bl), 1e-30)
            lo, hi = PAPER_FIG11_LIMITS[dvk]
            ax = axes[r, c]
            im = ax.imshow(pct, extent=extent, cmap="jet", aspect="auto",
                           vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title(f"c={clabel}, {dvk}: max={pct.max():.2f}% (paper {PAPER_MARM_PERCENT[dvk]}%)")
            ax.set_xlabel("X (km)")
            ax.set_ylabel("Z (km)")
            cb = fig.colorbar(im, ax=ax, shrink=.8)
            cb.set_label("%")
    fig.suptitle("Marmousi Fig. 11 check: 100*|ML-BL|/|BL| (rho_gas=100 kg/m3, paper color scales)")
    fig.savefig(out / "marmousi_fig11_audit.png", dpi=170)
    fig.savefig(out / "marmousi_fig11_audit.pdf")
    plt.close(fig)
    print("default rho=100 extrema:", default_check)
    print("invariants max abs c diff vs/rho:",
          {k: v for k, v in invariants.items() if "vs" in k or "rho_" in k})
    print("wrote", out / "marmousi_fig11_audit.json")


if __name__ == "__main__":
    main()
