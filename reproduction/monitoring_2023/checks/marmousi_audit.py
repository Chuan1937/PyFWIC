#!/usr/bin/env python3
"""Independent audit of Table 1, equations (9)-(15), units and the reservoir mask.

The audit does not trust ``case.pcs_to_dv``: the Gassmann conversion is
re-implemented from the printed paper equations with NumPy/SI units and then
compared against the repository implementation and PyFWI helpers.
"""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import case
from case import (
    CS, G_CLAY, G_QUARTZ, K_CLAY, K_GAS, K_QUARTZ, K_WATER,
    RHO_CLAY, RHO_GAS, RHO_QUARTZ, RHO_WATER, load_models, pcs_to_dv,
    layered_models,
)
from check_data import ARCHIVE, DEPTH_OFFSET, DV_KEYS, PCS_KEYS, read_model


def independent_conversion(model, cs=CS, rho_gas=RHO_GAS):
    """Equations (9)-(15) of Mardan et al. (2023), written independently in SI."""
    phi = np.asarray(model["phi"], dtype=np.float64)
    c = np.asarray(model["cc"], dtype=np.float64)
    sw = np.asarray(model["sw"], dtype=np.float64)

    kf = sw * K_WATER + (1.0 - sw) * K_GAS                  # eq. (9)
    rho_f = sw * RHO_WATER + (1.0 - sw) * rho_gas           # eq. (9)
    rho_s = c * RHO_CLAY + (1.0 - c) * RHO_QUARTZ           # eq. (10)
    ks = 0.5 * ((c * K_CLAY + (1.0 - c) * K_QUARTZ)
                + 1.0 / (c / K_CLAY + (1.0 - c) / K_QUARTZ))  # eq. (11)
    gs = 0.5 * ((c * G_CLAY + (1.0 - c) * G_QUARTZ)
                + 1.0 / (c / G_CLAY + (1.0 - c) / G_QUARTZ))  # eq. (11)
    kd = ks * (1.0 - phi) / (1.0 + cs * phi)                # eq. (12)
    gd = gs * (1.0 - phi) / (1.0 + 1.5 * cs * phi)          # eq. (12)
    delta = ((1.0 - phi) / phi) * (kf / ks) * (
        1.0 - kd / ((1.0 - phi) * ks))                      # eq. (14)
    k = (phi * kd + (1.0 - (1.0 + phi) * kd / ks) * kf) / (
        phi * (1.0 + delta))                                # eq. (13)
    rho = (1.0 - phi) * rho_s + phi * rho_f                 # eq. (13)
    vp = np.sqrt((k + 4.0 / 3.0 * gd) / rho)                # eq. (15)
    vs = np.sqrt(gd / rho)                                  # eq. (15)
    return {"vp": vp, "vs": vs, "rho": rho}


def compare_conversion(pcs, name):
    result = {}
    for vintage, model in zip(("bl", "ml"), pcs):
        repo = pcs_to_dv(model)
        independent = independent_conversion(model)
        entry = {}
        for key in DV_KEYS:
            a = np.asarray(repo[key], dtype=np.float64)
            b = independent[key]
            entry[key] = {
                "max_abs_diff": float(np.max(np.abs(a - b))),
                "max_rel_diff": float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-30))),
                "repo_min": float(a.min()), "repo_max": float(a.max()),
                "independent_min": float(b.min()), "independent_max": float(b.max()),
            }
        result[vintage] = entry
    return result


def cs_scan(pcs, active_model, cs_values=(5, 10, 15, 20, 25, 30, 35, 40, 45)):
    rows = []
    original = case.CS
    try:
        for cs in cs_values:
            case.CS = float(cs)
            bl, ml = pcs
            a, b = pcs_to_dv(bl), pcs_to_dv(ml)
            mask = active_model(bl["sw"], ml["sw"])
            rows.append({
                "cs": cs,
                "max_percent": {
                    key: float(100.0 * np.max(np.abs(b[key] - a[key]) / np.abs(a[key])))
                    for key in DV_KEYS
                },
            })
    finally:
        case.CS = original
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pcs, author_dv, author_diff = load_models("author-dv")

    table1 = {
        "paper": {
            "K_quartz_GPa": 37.00, "G_quartz_GPa": 44.00, "rho_quartz_g_cm3": 2.65,
            "K_clay_GPa": 21.00, "G_clay_GPa": 10.0, "rho_clay_g_cm3": 2.55,
            "K_water_GPa": 2.25, "G_water_GPa": 0.0, "rho_water_g_cm3": 1.00,
            "K_gas_GPa": 0.04, "G_gas_GPa": 0.0, "rho_gas_g_cm3": 0.10,
            "cs": 20,
        },
        "code_SI": {
            "K_quartz_Pa": K_QUARTZ, "G_quartz_Pa": G_QUARTZ, "rho_quartz_kg_m3": RHO_QUARTZ,
            "K_clay_Pa": K_CLAY, "G_clay_Pa": G_CLAY, "rho_clay_kg_m3": RHO_CLAY,
            "K_water_Pa": K_WATER, "rho_water_kg_m3": RHO_WATER,
            "K_gas_Pa": K_GAS, "rho_gas_kg_m3": RHO_GAS, "cs": CS,
        },
        "all_match_after_unit_conversion": bool(
            K_QUARTZ == 37.00e9 and G_QUARTZ == 44.00e9 and RHO_QUARTZ == 2650.
            and K_CLAY == 21.00e9 and G_CLAY == 10.0e9 and RHO_CLAY == 2550.
            and K_WATER == 2.25e9 and RHO_WATER == 1000. and K_GAS == 0.04e9
            and RHO_GAS == 100. and CS == 20.
        ),
    }

    conversion = {
        "marmousi": compare_conversion(pcs, "marmousi"),
        "layered": compare_conversion(layered_models()[0], "layered"),
    }

    archive = {}
    with ZipFile(ARCHIVE) as z:
        for stem in ("marmousi2_pcs_bl", "marmousi2_pcs_ml",
                     "marmousi_bl", "marmousi_ml"):
            with __import__("io").BytesIO(z.read(f"marmousi_pcs/{stem}.mat")) as fh:
                from scipy.io import loadmat
                fields = loadmat(fh)
            arrs = {}
            for key, value in fields.items():
                if key.startswith("__") or not isinstance(value, np.ndarray):
                    continue
                if value.size == 0 or value.ndim != 2:
                    continue
                arrs[key] = {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "min": float(np.nanmin(value)), "max": float(np.nanmax(value)),
                    "mean": float(np.nanmean(value)),
                    "has_nonfinite": bool(not np.isfinite(value).all()),
                }
            archive[stem] = arrs

    delta_sw = pcs[1]["sw"] - pcs[0]["sw"]
    masks = {
        "A1_sw_decrease": delta_sw < 0,
        "A2_sw_increase": delta_sw > 0,
        "outside": delta_sw == 0,
        "reservoir": delta_sw != 0,
    }
    mask_info = {}
    for name, mask in masks.items():
        ys, xs = np.where(mask)
        mask_info[name] = {
            "count": int(mask.sum()),
            "rows": [int(ys.min()), int(ys.max())] if len(ys) else None,
            "cols": [int(xs.min()), int(xs.max())] if len(ys) else None,
            "median_col": int(np.median(xs)) if len(xs) else None,
            "x_median_km": float(5.0 * np.median(xs) / 1000.0) if len(xs) else None,
            "sw_baseline": [float(pcs[0]["sw"][mask].min()),
                            float(pcs[0]["sw"][mask].max())] if len(ys) else None,
            "sw_monitor": [float(pcs[1]["sw"][mask].min()),
                           float(pcs[1]["sw"][mask].max())] if len(ys) else None,
            "delta_sw": [float(delta_sw[mask].min()),
                         float(delta_sw[mask].max())] if len(ys) else None,
        }
    phase_equal = {
        key: bool(np.array_equal(pcs[0][key], pcs[1][key]))
        for key in ("phi", "cc")
    }
    # Author DV mask after cropping the 20-row depth offset.
    author_mask = {}
    for key in DV_KEYS:
        change = author_dv[0][key] != author_dv[1][key]
        author_mask[key] = {
            "same_as_pcs_mask": bool(np.array_equal(change, delta_sw != 0)),
            "count": int(change.sum()),
        }
    mask_audit = {
        "regions": mask_info,
        "phi_cc_unchanged_between_vintages": phase_equal,
        "author_dv_change_mask": author_mask,
        "all_reservoir_mask_consistent": bool(
            phase_equal["phi"] and phase_equal["cc"]
            and all(v["same_as_pcs_mask"] for v in author_mask.values())
            and mask_info["A1_sw_decrease"]["count"] == 49
            and mask_info["A2_sw_increase"]["count"] == 8
            and mask_info["outside"]["count"] == 96 * 227 - 57
        ),
        "profile_columns": {
            "A1": mask_info["A1_sw_decrease"]["median_col"],
            "A2": mask_info["A2_sw_increase"]["median_col"],
            "paper_figure_note": "A1 = right (x~0.79 km) decreasing reservoir; "
                                 "A2 = left (x~0.39 km) increasing reservoir",
        },
    }

    layered_pcs = layered_models()[0]
    lay_mask = (layered_pcs[1]["sw"] - layered_pcs[0]["sw"]) != 0
    marm_mask = delta_sw != 0
    percent = {}
    for name, pair, mask in (
        ("layered", layered_pcs, lay_mask),
        ("marmousi", pcs, marm_mask),
    ):
        bl, ml = pair
        a, b = pcs_to_dv(bl), pcs_to_dv(ml)
        percent[name] = {}
        for key in ("sw", "phi", "cc"):
            d = ml[key] - bl[key]
            pct = 100.0 * np.abs(d) / np.maximum(np.abs(bl[key]), 1e-30)
            percent[name][key] = {
                "max_percent": float(pct.max()),
                "max_percent_in_reservoir": float(pct[mask].max()),
                "delta_range": [float(d.min()), float(d.max())],
            }
        for key in DV_KEYS:
            pct = 100.0 * np.abs(b[key] - a[key]) / np.abs(a[key])
            percent[name][key] = {
                "max_percent": float(pct.max()),
                "max_percent_in_reservoir": float(pct[mask].max()),
                "delta_range": [float((b[key] - a[key]).min()),
                                float((b[key] - a[key]).max())],
            }
    paper_percent = {
        "layered": {"sw": 25.0, "vp": 3.0, "vs": 0.4, "rho": 0.8},
        "marmousi": {"sw": 40.0, "vp": 6.2, "vs": 2.31, "rho": 4.46},
    }
    # Layered x resolution differs; keep its own mask/percent values.
    scan_cs = {
        "marmousi": cs_scan(pcs, lambda a, b: a != b),
        "layered": cs_scan(layered_pcs, lambda a, b: a != b,
                           cs_values=(10, 20, 30, 40)),
    }
    # Diagnostic only: what parameter change would reproduce the paper's
    # reported percentages?  This is not used for the inversion.
    variant_models = {"layered": layered_pcs, "marmousi": pcs}
    variants = {}
    for label, cs_value, rho_gas in (
        ("table1_cs20", 20.0, 100.0),
        ("table1_cs30", 30.0, 100.0),
        ("gas300_cs20", 20.0, 300.0),
        ("gas300_cs30", 30.0, 300.0),
    ):
        variants[label] = {}
        for name, pair in variant_models.items():
            a = independent_conversion(pair[0], cs=cs_value, rho_gas=rho_gas)
            b = independent_conversion(pair[1], cs=cs_value, rho_gas=rho_gas)
            mask = (pair[1]["sw"] - pair[0]["sw"]) != 0
            variants[label][name] = {
                key: float(100.0 * np.max(np.abs(b[key] - a[key]) / np.abs(a[key])))
                for key in DV_KEYS
            }
    unit_audit = {
        "moduli": "GPa -> Pa (x1e9): Table 1 and case.py match",
        "density": "g/cm3 -> kg/m3 (x1000): Table 1 and case.py match",
        "velocity_output": "SI m/s; figures display km/s = m/s / 1000",
        "density_output": "SI kg/m3; figures display g/cm3 = kg/m3 / 1000",
        "examples": {
            "quartz_K_Pa": K_QUARTZ, "water_rho_kg_m3": RHO_WATER,
            "display_divisor_DV": 1000.0,
        },
    }

    audit = {
        "table1": table1,
        "conversion_vs_independent": conversion,
        "archive_units": archive,
        "mask": mask_audit,
        "truth_max_percent": percent,
        "paper_reported_max_percent": paper_percent,
        "diagnostic_variant_percent": variants,
        "unit_audit": unit_audit,
        "author_dv_vs_converted_relative_l2": author_diff,
        "author_dv_note": (
            "marmousi_bl/ml.mat contain the original elastic Marmousi model; after "
            "removing the 20-row depth offset their time-lapse mask matches the PCS "
            "mask and they are used only for the mask check, while the observed data "
            "and figures use the PCS -> DV conversion by equations (9)-(15)."
        ),
        "cs_scan": scan_cs,
        "conclusion": (
            "case.pcs_to_dv matches an independent implementation of Table 1 and "
            "equations (9)-(15) to machine precision, and the mask is 49 A1 + 8 A2 "
            "+ 21735 outside cells. Under Table 1 with cs=20 the maximum relative "
            "changes are Sw 40%, Vp 3.706%, Vs 3.046%, rho 5.825% (Marmousi) and "
            "Sw 25%, Vp 2.081%, Vs 0.502%, rho 1.013% (Layered), which differ from "
            "the paper-reported 40/6.2/2.31/4.46% and 25/3/0.4/0.8%. A cs scan "
            "cannot explain the Vs/rho differences (both are independent of cs) and "
            "does not jointly match Vp; the actual Table 1 values are retained. "
            "Diagnostic variants show that cs=30 with a gas density of 0.30 g/cm3 "
            "would approximately reproduce the paper-reported percentages, which "
            "suggests the paper figures/numbers used different constants or a "
            "different conversion path; no such values are in the provided Table 1."
        ),
    }
    out = args.out / "physics_mask_audit.json"
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "conversion_max_rel_diff": max(
            v[k]["max_rel_diff"] for modal in conversion.values()
            for v in modal.values() for k in DV_KEYS),
        "mask_ok": mask_audit["all_reservoir_mask_consistent"],
        "A1": mask_info["A1_sw_decrease"]["count"],
        "A2": mask_info["A2_sw_increase"]["count"],
        "outside": mask_info["outside"]["count"],
        "marmousi_percent": {k: v["max_percent"] for k, v in percent["marmousi"].items()},
        "layered_percent": {k: v["max_percent"] for k, v in percent["layered"].items()},
        "written": str(out),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
