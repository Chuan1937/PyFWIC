#!/usr/bin/env python3
"""Round 5 CPU rock-physics audit for Mardan et al. (2023) Figs. 2, 3, 9-11.

Scans gas density (0.10-0.35 g/cm3), the Vp mu coefficient (0.75 vs 4/3) and
cs (15/20/25) while keeping all other Table 1 constants fixed.  For the
Layered and Marmousi BL/ML truth models it records BL/ML ranges, maximum
relative change and the exact grid location.  Also checks the five truth /
change figure datasets against the paper BASE/DELTA/PERCENT scales.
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
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(MON))

from case import (CS, DV_KEYS, G_CLAY, G_QUARTZ, K_CLAY, K_GAS, K_QUARTZ,
                  K_WATER, PCS_KEYS, RHO_CLAY, RHO_GAS, RHO_QUARTZ,
                  RHO_WATER, layered_models, load_models, pcs_to_dv)  # noqa: E402
from figures import BASE, DELTA, PERCENT  # noqa: E402

RHO_GAS_VALUES = (0.10, 0.20, 0.25, 0.28, 0.30, 0.32, 0.35)
VP_MU_COEFFS = (0.75, 4.0 / 3.0)
CS_VALUES = (15.0, 20.0, 25.0)
PAPER_PERCENT = {
    "layered": {"vp": 3.0, "vs": 0.4, "rho": 0.8, "sw": 25.0},
    "marmousi": {"vp": 6.2, "vs": 2.31, "rho": 4.46, "sw": 40.0},
}


def convert(model, rho_gas_kg_m3, vp_mu_coeff, cs, gas_kg=True):
    """Table 1 Eqs. (9)-(15) independently reimplemented with SI units."""
    phi = np.asarray(model["phi"], dtype=np.float64)
    c = np.asarray(model["cc"], dtype=np.float64)
    sw = np.asarray(model["sw"], dtype=np.float64)
    rho_gas = float(rho_gas_kg_m3)
    kf = sw * K_WATER + (1.0 - sw) * K_GAS
    rho_f = sw * RHO_WATER + (1.0 - sw) * rho_gas
    rho_s = c * RHO_CLAY + (1.0 - c) * RHO_QUARTZ
    ks = 0.5 * ((c * K_CLAY + (1.0 - c) * K_QUARTZ)
                + 1.0 / (c / K_CLAY + (1.0 - c) / K_QUARTZ))
    gs = 0.5 * ((c * G_CLAY + (1.0 - c) * G_QUARTZ)
                + 1.0 / (c / G_CLAY + (1.0 - c) / G_QUARTZ))
    kd = ks * (1.0 - phi) / (1.0 + cs * phi)
    gd = gs * (1.0 - phi) / (1.0 + 1.5 * cs * phi)
    delta = ((1.0 - phi) / phi) * (kf / ks) * (1.0 - kd / ((1.0 - phi) * ks))
    k = (phi * kd + (1.0 - (1.0 + phi) * kd / ks) * kf) / (phi * (1.0 + delta))
    rho = (1.0 - phi) * rho_s + phi * rho_f
    vp = np.sqrt((k + vp_mu_coeff * gd) / rho)
    vs = np.sqrt(gd / rho)
    return {"vp": vp, "vs": vs, "rho": rho}


def change_stats(bl, ml, key):
    a = np.asarray(bl[key], dtype=np.float64)
    b = np.asarray(ml[key], dtype=np.float64)
    diff = b - a
    pct = 100.0 * np.abs(diff) / np.maximum(np.abs(a), 1e-30)
    idx = np.unravel_index(int(np.argmax(pct)), pct.shape)
    dz = 10.0 if key in ("vp", "vs", "rho") else 10.0  # grid is 10 m for both cases
    return {
        "bl_min": float(a.min()), "bl_max": float(a.max()),
        "ml_min": float(b.min()), "ml_max": float(b.max()),
        "delta_min": float(diff.min()), "delta_max": float(diff.max()),
        "max_percent": float(pct[idx]),
        "max_grid": [int(idx[0]), int(idx[1])],
        "max_depth_m": float(idx[0] * dz),
        "max_x_m": float(idx[1] * dz),
        "bl_at": float(a[idx]), "ml_at": float(b[idx]),
    }


def to_display_key_default_ranges(bl, ml):
    out = {}
    for key in DV_KEYS:
        a, b = np.asarray(bl[key], float), np.asarray(ml[key], float)
        scale = 1000.0 if key == "rho" else 1000.0
        out[key] = {
            "unit": "g/cm3" if key == "rho" else "km/s",
            "bl_range": [float(a.min() / scale), float(a.max() / scale)],
            "ml_range": [float(b.min() / scale), float(b.max() / scale)],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=MON / "results_round5")
    args = ap.parse_args()
    out = args.out
    tables = out / "tables"
    figs = out / "figures" / "rock_physics"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    layered_pcs, _, _ = layered_models()
    marm_pcs, _, _ = load_models("pcs")
    # load_models('pcs') returns (pcs, converted DV, differences) but with
    # truth='pcs' the second item is converted PCS; use layered_models there.
    models = {
        "layered": {
            "pcs": layered_pcs,
            "grid_shape": [100, 100],
            "grid_dh_m": 10.0,
        },
        "marmousi": {
            "pcs": marm_pcs,
            "grid_shape": list(np.asarray(marm_pcs[0]["phi"]).shape),
            "grid_dh_m": 5.0,
        },
    }

    long_rows = []
    default_rows = []
    ranges_json = {}
    for case_name, info in models.items():
        pcs = info["pcs"]
        info["grid_shape"]
        # scan table
        best = {}
        for rho_gas_g in RHO_GAS_VALUES:
            rho_gas = rho_gas_g * 1000.0
            for coeff in VP_MU_COEFFS:
                for cs in CS_VALUES:
                    dv_bl = convert(pcs[0], rho_gas, coeff, cs)
                    dv_ml = convert(pcs[1], rho_gas, coeff, cs)
                    row = {
                        "case": case_name,
                        "rho_gas_g_cm3": rho_gas_g,
                        "vp_mu_coeff": float(coeff),
                        "vp_mu_coeff_label": "0.75" if coeff < 1 else "4/3",
                        "cs": cs,
                    }
                    for key in ("vp", "vs", "rho"):
                        st = change_stats(dv_bl, dv_ml, key)
                        row[f"{key}_bl_min"] = st["bl_min"]
                        row[f"{key}_bl_max"] = st["bl_max"]
                        row[f"{key}_ml_min"] = st["ml_min"]
                        row[f"{key}_ml_max"] = st["ml_max"]
                        row[f"{key}_delta_min"] = st["delta_min"]
                        row[f"{key}_delta_max"] = st["delta_max"]
                        row[f"{key}_max_pct"] = st["max_percent"]
                        row[f"{key}_max_row"] = st["max_grid"][0]
                        row[f"{key}_max_col"] = st["max_grid"][1]
                        row[f"{key}_max_z_m"] = st["max_grid"][0] * info["grid_dh_m"]
                        row[f"{key}_max_x_m"] = st["max_grid"][1] * info["grid_dh_m"]
                        row[f"{key}_bl_at_max"] = st["bl_at"]
                        row[f"{key}_ml_at_max"] = st["ml_at"]
                    # Sw change percentage (PCS itself, independent of rock physics)
                    sw_bl, sw_ml = pcs[0]["sw"], pcs[1]["sw"]
                    sw_pct = 100.0 * np.abs(sw_ml - sw_bl) / np.maximum(np.abs(sw_bl), 1e-30)
                    row["sw_max_pct"] = float(np.max(sw_pct))
                    long_rows.append(row)
                    key = (rho_gas_g, "0.75" if coeff < 1 else "4/3", cs)
                    best[key] = row

        # default paper Table 1 (0.10, 4/3, 20)
        dv_bl = convert(pcs[0], RHO_GAS, 4.0 / 3.0, CS)
        dv_ml = convert(pcs[1], RHO_GAS, 4.0 / 3.0, CS)
        default = {"case": case_name,
                   "parameterization": "independent CPU Table 1, rho_gas=0.10 g/cm3, 4/3, cs=20",
                   "elastics": to_display_key_default_ranges(dv_bl, dv_ml),
                   "pcs": {key: change_stats(pcs[0], pcs[1], key) for key in PCS_KEYS},
                   "changes": {}}
        for key in ("vp", "vs", "rho"):
            default["changes"][key] = change_stats(dv_bl, dv_ml, key)
        # verify exact agreement with case.pcs_to_dv (except legacy 0.75 path)
        repo_bl, repo_ml = pcs_to_dv(pcs[0]), pcs_to_dv(pcs[1])
        default["max_abs_diff_vs_case_pcs_to_dv"] = {
            key: float(max(np.max(np.abs(np.asarray(dv_bl[key]) - np.asarray(repo_bl[key]))),
                           np.max(np.abs(np.asarray(dv_ml[key]) - np.asarray(repo_ml[key])))))
            for key in DV_KEYS
        }
        default["paper_reported_max_percent"] = PAPER_PERCENT[case_name]
        default_rows.append(default)
        ranges_json[case_name] = default

        # selected variants full grid stats
        for label, gas_g, coeff, cs in (
            ("paper_table1_gas010", 0.10, 4.0 / 3.0, 20.0),
            ("legacy_gas010_coeff075", 0.10, 0.75, 20.0),
            ("diagnostic_gas030_coeff075", 0.30, 0.75, 20.0),
            ("diagnostic_gas030_coeff43", 0.30, 4.0 / 3.0, 20.0),
        ):
            dv_b = convert(pcs[0], gas_g * 1000.0, coeff, cs)
            dv_m = convert(pcs[1], gas_g * 1000.0, coeff, cs)
            ranges_json[case_name][label] = {
                key: change_stats(dv_b, dv_m, key) for key in ("vp", "vs", "rho")
            }

    # CSV long scan
    fields = list(long_rows[0].keys())
    with (tables / "rock_physics_scan.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(long_rows)

    # compact key-variant table
    symm_rows = []
    for row in long_rows:
        if row["cs"] != 20.0:
            continue
        if row["rho_gas_g_cm3"] not in (0.10, 0.20, 0.25, 0.28, 0.30, 0.32, 0.35):
            continue
        symm_rows.append(row)
    with (tables / "rock_physics_scan_cs20.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(symm_rows)

    # figure 2/3/9/10/11 CPU truth audit
    truth_audit = {"figures": {}, "checks": {}}
    for case_name, info in models.items():
        pcs = info["pcs"]
        dv_bl = convert(pcs[0], RHO_GAS, 4.0 / 3.0, CS)
        dv_ml = convert(pcs[1], RHO_GAS, 4.0 / 3.0, CS)
        fig_map = {
            "layered": {"truth_pcs": "Fig02", "truth_elastic": "Fig03", "delta_pcs": "Fig02_delta",
                        "delta_elastic": "Fig03_delta"},
            "marmousi": {"truth_pcs": "Fig09", "truth_elastic": "Fig10",
                         "delta_pcs": "Fig09_delta", "delta_elastic": "Fig10_delta",
                         "percent": "Fig11"},
        }[case_name]
        # each row: field, min, max, limits, clipped fraction for BL/ML/delta/pct
        rec = {}
        for fignum_key, prefix in (("truth_pcs", ""), ("truth_elastic", ""),
                                   ("delta_pcs", "delta"), ("delta_elastic", "delta")):
            panels = []
            keys = PCS_KEYS if "pcs" in fignum_key else DV_KEYS
            offset = 0 if "pcs" in fignum_key else 3
            models_pair = pcs if "pcs" in fignum_key else ([dv_bl, dv_ml])
            table = BASE if "delta" not in fignum_key else DELTA
            mode = 0 if case_name == "layered" else 1
            labels = table[mode].split()[offset:offset + 3]
            for i, (key, label) in enumerate(zip(keys, labels)):
                lo, hi = map(float, label.split(":"))
                if "delta" not in fignum_key:
                    fields_pair = [models_pair[0][key], models_pair[1][key]]
                else:
                    fields_pair = [models_pair[1][key] - models_pair[0][key]]
                for j, arr in enumerate(fields_pair):
                    arr = np.asarray(arr, float)
                    if key in DV_KEYS:
                        arr = arr / 1000.0
                    panels.append({
                        "panel": f"({chr(97 + offset + i)}{j if len(fields_pair) > 1 else ''})",
                        "param": key,
                        "which": ("BL", "ML")[j] if len(fields_pair) > 1 else "delta",
                        "min": float(arr.min()), "max": float(arr.max()),
                        "limits": [lo, hi],
                        "clipped_fraction": float(np.mean((arr < lo - 1e-7) | (arr > hi + 1e-7))),
                    })
            rec[fignum_key] = panels
        if case_name == "marmousi":
            panels = []
            labels = PERCENT[1].split()
            for i, key in enumerate(DV_KEYS):
                lo, hi = map(float, labels[3 + i].split(":"))
                a = dv_bl[key]
                b = dv_ml[key]
                pct = 100.0 * np.abs(b - a) / np.maximum(np.abs(a), 1e-30)
                panels.append({"panel": f"({chr(97 + 3 + i)})", "param": key,
                               "which": "percent",
                               "min": float(pct.min()), "max": float(pct.max()),
                               "limits": [lo, hi],
                               "clipped_fraction": float(np.mean((pct < lo - 1e-7) | (pct > hi + 1e-7)))})
            rec["percent"] = panels
        truth_audit["figures"][case_name] = rec

    # simple CPU check figure: max percent vs gas density for both coeffs,
    # plus selected cs values (layered and marmousi panels).
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), layout="constrained")
    for r, case_name in enumerate(("layered", "marmousi")):
        for c, key in enumerate(("vp", "vs", "rho")):
            ax = axes[r, c]
            for coeff, ls in ((0.75, "--"), (4.0 / 3.0, "-")):
                for cs, marker in ((15, "o"), (20, "s"), (25, "^")):
                    pts = [row for row in long_rows if row["case"] == case_name
                           and row["vp_mu_coeff"] == coeff and row["cs"] == cs]
                    pts.sort(key=lambda x: x["rho_gas_g_cm3"])
                    ax.plot([p["rho_gas_g_cm3"] for p in pts],
                            [p[f"{key}_max_pct"] for p in pts],
                            marker=marker, ms=3, ls=ls, lw=1,
                            alpha=.8,
                            label=f"{'0.75' if coeff < 1 else '4/3'} cs={cs}")
            ref = PAPER_PERCENT[case_name][key]
            ax.axhline(ref, color="k", ls=":", lw=1.2, label=f"paper {ref}%")
            ax.set_xlabel("rho_gas (g/cm3)")
            ax.set_ylabel(f"max relative {key} change (%)")
            ax.set_title(f"{case_name}: {key}")
            ax.grid(alpha=.25)
            if r == 0 and c == 0:
                ax.legend(fontsize=5.5, ncol=2)
    fig.savefig(figs / "gas_density_coeff_cs_scan.png", dpi=170)
    fig.savefig(figs / "gas_density_coeff_cs_scan.pdf")
    plt.close(fig)

    audit = {
        "constants_SI": {
            "K_quartz": K_QUARTZ, "G_quartz": G_QUARTZ, "rho_quartz": RHO_QUARTZ,
            "K_clay": K_CLAY, "G_clay": G_CLAY, "rho_clay": RHO_CLAY,
            "K_water": K_WATER, "rho_water": RHO_WATER, "K_gas": K_GAS,
            "rho_gas_default": RHO_GAS, "cs_default": CS,
        },
        "scan": {
            "rho_gas_g_cm3": list(RHO_GAS_VALUES),
            "vp_mu_coeffs": [0.75, "4/3"],
            "cs": list(CS_VALUES),
            "n_rows": len(long_rows),
        },
        "default_paper_table1": default_rows,
        "selected_variants": ranges_json,
        "figure_truth_audit": truth_audit,
        "notes": [
            "0.30 g/cm3 is a sensitivity assumption only and does not replace paper Table 1 rho_gas=0.10 g/cm3.",
            "legacy pcs2dv_gassmann uses 0.75 instead of equation (15) 4/3; selected variants quantify that difference.",
            "sw change is independent of rho_gas/coeff/cs because it acts through PCS values directly.",
        ],
    }
    (out / "rock_physics_cpu_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    print("wrote", out / "rock_physics_cpu_audit.json")
    for row in default_rows:
        ch = row["changes"]
        print(row["case"], "default max pct:",
              {k: round(ch[k]["max_percent"], 6) for k in ("vp", "vs", "rho")},
              "paper", row["paper_reported_max_percent"])
        print("  ranges:", row["elastics"])
    # print key diagnostic gas300 rows
    for case_name in ("layered", "marmousi"):
        for label in ("diagnostic_gas030_coeff075", "diagnostic_gas030_coeff43"):
            v = ranges_json[case_name][label]
            print(case_name, label,
                  {k: round(v[k]["max_percent"], 4) for k in ("vp", "vs", "rho")})


if __name__ == "__main__":
    main()
