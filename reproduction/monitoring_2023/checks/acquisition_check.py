#!/usr/bin/env python3
"""P0-2: Layered acquisition audit (round 2).

Checks
  A. geometry, kernel macro constants, receiver collisions
  B. trace -> receiver mapping validated against first-arrival times
  C. 7-shot vs per-shot consistency.  Both paths independently save BL / ML
     gathers, use the same fixed adjoint source, and explicitly forward with
     the same gradient-computation model before every `gradient()` call.
     Reported for acq_type=2 (two wells + surface) and acq_type=1 (surface),
     for both gradient models BL and ML, plus a single-shot-residual control.
"""
import argparse
import csv
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(MON))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from PyFWI import acquisition  # noqa: E402
from PyFWI.wave_propagation import WavePropagator  # noqa: E402

from case import DT, layered_models, pcs_to_dv  # noqa: E402

DH = 10.0
T_REC = 0.8
FDOM = 30.0
CONTROL_SHOT = 3
CONTROL_STRIDE = 3
CONTROL_OFFSET = 3


def geometry(ns, acq_type, shape, dh=DH):
    parameters = {"dh": dh, "dt": DT, "t": T_REC, "fdom": FDOM, "sdo": 4, "npml": 20,
                  "pmlR": 1e-5, "pml_dir": 2, "rec_dis": dh, "acq_type": acq_type,
                  "seimogram_shape": "2d", "energy_balancing": False}
    sources, receivers, nr_surface, nr_well = acquisition.acq_parameters(
        ns, dh, dh * shape[1], dh * shape[0], dh, parameters["sdo"], acq_type=acq_type)
    sources[:, 0] = np.rint(sources[:, 0] / dh) * dh
    receivers[nr_well:nr_well + nr_surface, 1] -= 2 * dh
    return parameters, sources, receivers, nr_surface, nr_well


def make_wave(parameters, sources, receivers, shape, nr_well):
    chpr = int(os.environ.get("MONITOR_CHPR", "100"))
    source = acquisition.Source(np.asarray(sources, dtype=np.float32), parameters["dh"], DT)
    source.Ricker(parameters["fdom"])
    return WavePropagator(parameters, source, receivers, shape, components=0,
                          chpr=chpr, n_well_rec=nr_well)


def lowpass(data, cutoff):
    from scipy import fft
    from scipy.signal import butter, sosfreqz
    nt = data.shape[0]
    nfft = fft.next_fast_len(nt + 512)
    sos = butter(3, cutoff, fs=1 / DT, output="sos")
    angular = 2 * np.pi * fft.rfftfreq(nfft)
    _, response = sosfreqz(sos, worN=angular)
    gain = (abs(response) ** 2).astype(np.float32)[:, None]
    spec = fft.rfft(np.asarray(data, np.float32), n=nfft, axis=0)
    return fft.irfft(spec * gain, n=nfft, axis=0)[:nt]


def rel_l2(a, b):
    return float(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64)) /
                 max(np.linalg.norm(np.asarray(a, np.float64)), 1e-30))


def geometry_report(ns, acq_type, shape):
    params, sources, receivers, nr_s, nr_w = geometry(ns, acq_type, shape)
    wave = make_wave(params, sources, receivers, shape, nr_w)
    nr = wave.nr
    blocks = {"left_well": slice(0, nr_w),
              "surface": slice(nr_w, nr_w + nr_s),
              "right_well": slice(nr_w + nr_s, nr)}
    report = {
        "acq_type": acq_type, "tnz": int(wave.tnz), "tnx": int(wave.tnx), "nr": int(nr),
        "nr_surface": int(nr_s), "nr_well_each": int(nr_w), "dxr": int(wave.dxr),
        "sources_xz_m": sources.tolist(),
        "kernel_macros": {
            "n_main_rec": int(wave.n_surface_rec), "n_extera_rec": int(wave.n_well_rec),
            "rec_top_left_const": int(wave.rec_top_left_const),
            "rec_top_left_var": int(wave.rec_top_left_var),
            "rec_surface_const": int(wave.rec_surface_const),
            "rec_surface_var": int(wave.rec_surface_var),
            "rec_top_right_const": int(wave.rec_top_right_const),
            "rec_top_right_var": int(wave.rec_top_right_var)},
        "receiver_blocks": {k: {"rows": [int(v.start), int(v.stop) - 1],
                                "x_m": [float(receivers[v, 0].min()), float(receivers[v, 0].max())],
                                "z_m": [float(receivers[v, 1].min()), float(receivers[v, 1].max())]}
                            for k, v in blocks.items() if v.stop > v.start},
    }
    # coincident receiver positions (the adjoint injection must accumulate them serially)
    cells = {}
    for v in range(nr):
        key = (int(round(receivers[v, 0] / DH)), int(round(receivers[v, 1] / DH)))
        cells.setdefault(key, []).append(v)
    dups = [{"cell_xz_dh": list(k), "traces": v} for k, v in cells.items() if len(v) > 1]
    report["receiver_collisions"] = dups

    # trace ordering regression against first-arrival times in a homogeneous model
    hom = {k: np.full(shape, v, np.float32)
           for k, v in dict(vp=2500.0, vs=1200.0, rho=2000.0).items()}
    mid = 3
    src1 = sources[mid:mid + 1]
    wave1 = make_wave(params, src1, receivers, shape, nr_w)
    data_h = wave1.forward_modeling(hom)["taux"]
    trace_peak = np.argmax(np.abs(data_h), axis=0) * DT
    dist = np.hypot(receivers[:, 0] - float(src1[0, 0]),
                    receivers[:, 1] - float(src1[0, 1]))
    mapping = {}
    for name, sl in blocks.items():
        if sl.stop <= sl.start:
            continue
        d, t = dist[sl], trace_peak[sl]
        a = np.polyfit(d, t, 1)
        pred = np.polyval(a, d)
        r2 = 1 - np.sum((t - pred) ** 2) / max(np.sum((t - t.mean()) ** 2), 1e-30)
        mapping[name] = {"slope_s_per_m": float(a[0]), "velocity_m_per_s": float(1 / a[0]),
                         "intercept_s": float(a[1]), "r2": float(r2)}
    # alternative: left well block reversed
    if nr_w > 0:
        sl = blocks["left_well"]
        d, t = dist[sl], trace_peak[sl][::-1]
        a = np.polyfit(d, t, 1)
        pred = np.polyval(a, d)
        r2flip = 1 - np.sum((t - pred) ** 2) / max(np.sum((t - t.mean()) ** 2), 1e-30)
        mapping["left_well_if_reversed"] = {"r2": float(r2flip),
                                            "velocity_m_per_s": float(1 / a[0])}
    report["trace_mapping"] = mapping
    del wave1, wave, sources, receivers
    gc.collect()
    return report


def run_system(acq_type, models, shape, table_rows):
    params, sources, receivers, nr_s, nr_w = geometry(7, acq_type, shape)
    ns = 7
    wave7 = make_wave(params, sources, receivers, shape, nr_w)
    nr = wave7.nr
    waves1 = [make_wave(params, sources[s:s + 1], receivers, shape, nr_w) for s in range(ns)]

    result = {"acq_type": acq_type, "nr": int(nr), "nr_surface": int(nr_s),
              "nr_well_each": int(nr_w), "models": {}, "comparisons": []}
    gathers = {}
    for mname, model in models.items():
        typed = {k: np.ascontiguousarray(v, np.float32) for k, v in model.items()}
        d7 = wave7.forward_modeling(typed)["taux"].copy()
        d1 = {s: waves1[s].forward_modeling(typed)["taux"].copy() for s in range(ns)}
        gathers[mname] = {"seven": d7, "single": d1}
        stacked = np.concatenate([d1[s] for s in range(ns)], axis=1)
        frel = rel_l2(d7, stacked)
        result["models"][mname] = {"forward_7_vs_1_relative_l2": frel,
                                   "gather_shape": list(d7.shape)}
        table_rows.append([f"acq{acq_type}", f"forward 7-shot vs per-shot [{mname}]",
                           f"rel L2={frel:.3e}"])

    # fixed adjoint source from independent BL and ML gathers
    resid7 = lowpass(gathers["ml"]["seven"] - gathers["bl"]["seven"], 10.0)
    adj7 = np.ascontiguousarray(0.5 * resid7, np.float32)

    grads = {}
    for gm in ("bl", "ml"):
        model = models[gm]
        # --- seven-shot path: explicit forward with the gradient model right before gradient()
        wave7.forward_modeling({k: np.ascontiguousarray(v, np.float32) for k, v in model.items()})
        g7 = wave7.gradient({"taux": adj7, "tauz": adj7})
        # --- per-shot path: split the SAME adjoint source directly, no re-normalization
        gsum = {k: np.zeros(shape, np.float64) for k in g7}
        for s in range(ns):
            adj_s = np.ascontiguousarray(adj7[:, s * nr:(s + 1) * nr], np.float32)
            waves1[s].forward_modeling(
                {k: np.ascontiguousarray(v, np.float32) for k, v in model.items()})
            gs = waves1[s].gradient({"taux": adj_s, "tauz": adj_s})
            for k in gsum:
                gsum[k] += gs[k]
        rels = {k: rel_l2(g7[k], gsum[k]) for k in g7}
        grads[gm] = g7
        entry = {"system": f"acq{acq_type}", "model": gm, "test": "seven_vs_per_shot",
                 "gradient_rel_l2": rels,
                 "gradient_l2": {k: float(np.linalg.norm(g7[k].astype(np.float64))) for k in g7}}
        result["comparisons"].append(entry)
        table_rows.append([f"acq{acq_type}", f"7-shot vs per-shot gradient, model={gm}",
                           ", ".join(f"{k}={v:.3e}" for k, v in rels.items())])

        # --- control: only one shot's residual kept (shot 3), seven-shot vs single-shot shot 3
        adj_one = np.zeros_like(adj7)
        adj_one[:, CONTROL_SHOT * nr:(CONTROL_SHOT + 1) * nr] = adj7[:, CONTROL_SHOT * nr:(CONTROL_SHOT + 1) * nr]
        wave7.forward_modeling({k: np.ascontiguousarray(v, np.float32) for k, v in model.items()})
        g7_one = wave7.gradient({"taux": adj_one, "tauz": adj_one})
        adj_s = np.ascontiguousarray(adj_one[:, CONTROL_SHOT * nr:(CONTROL_SHOT + 1) * nr], np.float32)
        waves1[CONTROL_SHOT].forward_modeling(
            {k: np.ascontiguousarray(v, np.float32) for k, v in model.items()})
        gs_one = waves1[CONTROL_SHOT].gradient({"taux": adj_s, "tauz": adj_s})
        rels_ctrl = {k: rel_l2(g7_one[k], gs_one[k]) for k in g7_one}
        result["comparisons"].append(
            {"system": f"acq{acq_type}", "model": gm,
             "test": f"control_shot{CONTROL_SHOT}_seven_vs_single",
             "gradient_rel_l2": rels_ctrl,
             "gradient_l2": {k: float(np.linalg.norm(g7_one[k].astype(np.float64))) for k in g7_one}})
        table_rows.append([f"acq{acq_type}",
                           f"control shot{CONTROL_SHOT} residual, model={gm}",
                           ", ".join(f"{k}={v:.3e}" for k, v in rels_ctrl.items())])

    # same adjoint source, BL vs ML gradient checkpoints (quantifies model linearization)
    entry = {"system": f"acq{acq_type}", "test": "gradient_model_bl_vs_ml",
             "gradient_rel_l2": {k: rel_l2(grads["bl"][k], grads["ml"][k])
                                 for k in grads["bl"]}}
    result["comparisons"].append(entry)
    table_rows.append([f"acq{acq_type}", "same adjoint source, gradient model BL vs ML",
                       ", ".join(f"{k}={v:.3e}" for k, v in entry["gradient_rel_l2"].items())])

    del waves1, wave7
    gc.collect()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE.parent / "results_round2" / "p0")
    ap.add_argument("--device", default="0:1")
    args = ap.parse_args()
    os.environ["PYOPENCL_CTX"] = args.device
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    pcs, _, _ = layered_models()
    shape = pcs[0]["phi"].shape
    models = {
        "bl": {k: np.ascontiguousarray(v, np.float32) for k, v in pcs_to_dv(pcs[0]).items()},
        "ml": {k: np.ascontiguousarray(v, np.float32) for k, v in pcs_to_dv(pcs[1]).items()},
    }
    report = {"device": args.device, "dh": DH, "dt": DT, "t": T_REC, "fdom": FDOM,
              "gathers": {}, "systems": {}}
    table_rows = []

    geo = geometry_report(7, 2, shape)
    report["geometry"] = geo
    table_rows.append(["geometry", "acq2 tnz/tnx/nr", f"{geo['tnz']}/{geo['tnx']}/{geo['nr']}"])
    table_rows.append(["geometry", "acq2 blocks",
                       "; ".join(f"{k}={v['rows']} x={v['x_m']} z={v['z_m']}"
                                 for k, v in geo["receiver_blocks"].items())])
    table_rows.append(["geometry", "receiver collisions",
                       "; ".join(f"{d['cell_xz_dh']}->traces{d['traces']}"
                                 for d in geo["receiver_collisions"]) or "none"])
    for k, v in geo["trace_mapping"].items():
        if "r2" in v:
            table_rows.append(["trace_order", k, f"R2={v['r2']:.4f}"])

    for acq_type in (2, 1):
        sysres = run_system(acq_type, models, shape, table_rows)
        report["systems"][f"acq{acq_type}"] = sysres
        if acq_type == 1:
            report["systems"]["acq1"]["geometry"] = geometry_report(7, 1, shape)

    report["comparison_table"] = table_rows
    with (out / "acquisition_table.csv").open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["item", "check", "value"])
        w.writerows(table_rows)
    (out / "acquisition_check.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("Wrote", out, flush=True)


if __name__ == "__main__":
    main()
