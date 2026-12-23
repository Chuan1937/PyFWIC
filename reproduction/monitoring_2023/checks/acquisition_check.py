#!/usr/bin/env python3
"""P0-2: acquisition / geometry cross-checks for the Layered arc-artifact hunt.

Checks, all on the Layered model:
  A. geometry + kernel macro constants (coordinates, trace blocks, shot offsets)
  B. trace -> receiver coordinate mapping validated against first-arrival times
     (also tests whether the left-well block has to be reversed)
  C. seven-shot forward/gradient vs the sum of seven single-shot runs
  D. receiver-group data contributions (surface / left well / right well / all)
     for one shot and seven shots, with gradient maps saved for inspection
  E. surface-only acquisition (acq_type=1, elastic_surface.cl) parity check
"""
import argparse
import csv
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


def blocks_slices(nr, nr_well, nr_surface):
    return {"left_well": slice(0, nr_well),
            "surface": slice(nr_well, nr_well + nr_surface),
            "right_well": slice(nr_well + nr_surface, nr)}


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


def save_map(path, arr, title):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    lim = float(np.abs(arr).max())
    im = ax.imshow(arr, cmap="seismic", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_title(title, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE.parent / "results_round2" / "p0")
    ap.add_argument("--device", default="0:1")
    args = ap.parse_args()
    os.environ["PYOPENCL_CTX"] = args.device
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    pcs, elastic, initial_pcs = layered_models()
    shape = pcs[0]["phi"].shape
    device = args.device

    report = {"device": device, "shape": list(shape), "dh": DH, "dt": DT, "t": T_REC,
              "fdom": FDOM, "ns": 7, "acq_type": 2}
    table_rows = []   # configuration comparison table

    # ---------- A. geometry ----------
    params, sources, receivers, nr_s, nr_w = geometry(7, 2, shape)
    wave = make_wave(params, sources, receivers, shape, nr_w)
    nr = wave.nr
    blk = blocks_slices(nr, nr_w, nr_s)
    report["geometry"] = {
        "tnz": int(wave.tnz), "tnx": int(wave.tnx), "nr": int(nr),
        "nr_surface": int(nr_s), "nr_well_each": int(nr_w), "dxr": int(wave.dxr),
        "sources_xz_m": sources.tolist(),
        "source_grid_ij": [[int(i), int(j)] for i, j in zip(wave.srcx, wave.srcz)],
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
                            for k, v in blk.items()},
    }
    for k, v in report["geometry"]["receiver_blocks"].items():
        table_rows.append(["geometry", f"receivers_{k}", f"{v['x_m']} x {v['z_m']} m, rows {v['rows']}"])
    table_rows.append(["geometry", "nr", f"nr={nr} surface={nr_s} well_each={nr_w} dxr={wave.dxr}"])

    # ---------- B. trace -> receiver mapping via first-arrival time ----------
    hom = {k: np.full(shape, v, np.float32) for k, v in
           dict(vp=2500.0, vs=1200.0, rho=2000.0).items()}
    mid = 3
    src1 = sources[mid:mid + 1]
    wave1 = make_wave(params, src1, receivers, shape, nr_w)
    data_h = wave1.forward_modeling(hom)["taux"]
    trace_peak = np.argmax(np.abs(data_h), axis=0) * DT
    rec = receivers[:nr]
    dist = np.hypot(rec[:, 0] - float(src1[0, 0]), rec[:, 1] - float(src1[0, 1]))
    mapping = {}
    for name, sl in blk.items():
        d = dist[sl]
        t = trace_peak[sl]
        a = np.polyfit(d, t, 1)
        pred = np.polyval(a, d)
        r2 = 1 - np.sum((t - pred) ** 2) / max(np.sum((t - t.mean()) ** 2), 1e-30)
        mapping[name] = {"slope_s_per_m": float(a[0]), "1/slope_m_per_s": float(1 / a[0]),
                         "intercept_s": float(a[1]), "r2": float(r2)}
    # alternative: left well block reversed
    sl = blk["left_well"]
    d, t = dist[sl], trace_peak[sl][::-1]
    a = np.polyfit(d, t, 1)
    pred = np.polyval(a, d)
    r2flip = 1 - np.sum((t - pred) ** 2) / max(np.sum((t - t.mean()) ** 2), 1e-30)
    mapping["left_well_if_reversed"] = {"r2": float(r2flip),
                                        "1/slope_m_per_s": float(1 / a[0])}
    report["trace_mapping"] = mapping
    table_rows.append(["trace_order", "R2 by block",
                       "; ".join(f"{k}={v['r2']:.4f}" for k, v in mapping.items() if "r2" in v and "if_reversed" not in k)])
    table_rows.append(["trace_order", "left well reversed R2", f"{r2flip:.4f} (vs {mapping['left_well']['r2']:.4f} normal)"])

    # ---------- C/D: seven-shot vs single-shot ----------
    model_dv = {k: np.ascontiguousarray(v, np.float32) for k, v in pcs_to_dv(pcs[0]).items()}
    model_dv_ml = {k: np.ascontiguousarray(v, np.float32) for k, v in pcs_to_dv(pcs[1]).items()}

    d7_bl = wave.forward_modeling(model_dv)["taux"]
    d7_ml = wave.forward_modeling(model_dv_ml)["taux"]
    resid = lowpass(d7_ml - d7_bl, 10.0)
    adj = np.ascontiguousarray(0.5 * resid, np.float32)
    grad7 = wave.gradient({"taux": adj, "tauz": adj})

    per_shot_data = []
    grad_sum = {k: np.zeros(shape) for k in ("vp", "vs", "rho")}
    waves = []
    for s in range(7):
        w1 = make_wave(params, sources[s:s + 1], receivers, shape, nr_w)
        waves.append(w1)
        per_shot_data.append(w1.forward_modeling(model_dv)["taux"])
        gs = w1.gradient({"taux": np.ascontiguousarray(adj[:, s * nr:(s + 1) * nr], np.float32),
                          "tauz": np.ascontiguousarray(adj[:, s * nr:(s + 1) * nr], np.float32)})
        for k in grad_sum:
            grad_sum[k] += gs[k]
    data_cat = np.concatenate(per_shot_data, axis=1)
    rel_data = float(np.linalg.norm(d7_bl - data_cat) / max(np.linalg.norm(d7_bl), 1e-30))
    rel_grad = {k: float(np.linalg.norm(grad7[k] - grad_sum[k]) / max(np.linalg.norm(grad7[k]), 1e-30))
                for k in grad7}
    report["seven_shot_vs_single"] = {
        "forward_relative_l2": rel_data,
        "gradient_relative_l2": rel_grad}
    table_rows.append(["7shot_vs_1shot", "acq_type=2 forward rel L2", f"{rel_data:.3e}"])
    table_rows.append(["7shot_vs_1shot", "acq_type=2 gradient rel L2",
                       ", ".join(f"{k}={v:.3e}" for k, v in rel_grad.items())])

    # ---------- D. receiver-group contributions ----------
    group_rows = []
    losses = {}
    for label, shot_idx in (("single_shot", mid), ("seven_shot", None)):
        for gname in ("all", "surface", "left_well", "right_well"):
            mask = np.zeros(nr, dtype=bool)
            if gname == "all":
                mask[:] = True
            else:
                mask[blk[gname]] = True
            if shot_idx is None:
                cols = np.concatenate([np.arange(s * nr, (s + 1) * nr)[mask] for s in range(7)])
                r = adj[:, cols]
                g = wave.gradient({"taux": np.ascontiguousarray(r, np.float32),
                                   "tauz": np.ascontiguousarray(r, np.float32)})
            else:
                cols = np.arange(shot_idx * nr, (shot_idx + 1) * nr)[mask]
                r = adj[:, cols]
                g = waves[shot_idx].gradient({"taux": np.ascontiguousarray(r, np.float32),
                                              "tauz": np.ascontiguousarray(r, np.float32)})
            loss = float(0.5 * np.sum(r.astype(np.float64) ** 2))
            losses[f"{label}:{gname}"] = loss
            group_rows.append({
                "shot": label, "group": gname, "n_traces": int(mask.sum()),
                "adjoint_energy": loss,
                "gradient_l2": {k: float(np.linalg.norm(g[k])) for k in g},
            })
            if shot_idx is None:
                save_map(out / f"grad_vp_{label}_{gname}.png", g["vp"],
                         f"7-shot adjoint gradient vp — {gname}")
            else:
                save_map(out / f"grad_vp_{label}_{gname}.png", g["vp"],
                         f"shot {mid} adjoint gradient vp — {gname}")
    report["receiver_groups"] = group_rows
    with (out / "receiver_groups.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["shot", "group", "n_traces", "adjoint_energy", "grad_vp_l2", "grad_vs_l2", "grad_rho_l2"])
        for r in group_rows:
            w.writerow([r["shot"], r["group"], r["n_traces"], r["adjoint_energy"],
                        r["gradient_l2"]["vp"], r["gradient_l2"]["vs"], r["gradient_l2"]["rho"]])
    table_rows.append(["receiver_groups", "adjoint energy share (7-shot)",
                       ", ".join(f"{k.split(':')[1]}={v / max(losses['seven_shot:all'], 1e-30):.3f}"
                                 for k, v in losses.items() if k.startswith('seven_shot'))])

    # ---------- E. surface-only acquisition (acq_type=1) ----------
    params_s, src_s, rec_s, nrs_s, nrw_s = geometry(7, 1, shape)
    wave_s = make_wave(params_s, src_s, rec_s, shape, nrw_s)
    nrs = wave_s.nr
    d7_s = wave_s.forward_modeling(model_dv)["taux"]
    resid_s = lowpass(wave_s.forward_modeling(model_dv_ml)["taux"] - d7_s, 10.0)
    adj_s = np.ascontiguousarray(0.5 * resid_s, np.float32)
    grad7_s = wave_s.gradient({"taux": adj_s, "tauz": adj_s})
    per_data_s, grad_sum_s = [], {k: np.zeros(shape) for k in ("vp", "vs", "rho")}
    for s in range(7):
        w1 = make_wave(params_s, src_s[s:s + 1], rec_s, shape, nrw_s)
        per_data_s.append(w1.forward_modeling(model_dv)["taux"])
        gs = w1.gradient({"taux": np.ascontiguousarray(adj_s[:, s * nrs:(s + 1) * nrs], np.float32),
                          "tauz": np.ascontiguousarray(adj_s[:, s * nrs:(s + 1) * nrs], np.float32)})
        for k in grad_sum_s:
            grad_sum_s[k] += gs[k]
    rel_data_s = float(np.linalg.norm(d7_s - np.concatenate(per_data_s, 1)) /
                       max(np.linalg.norm(d7_s), 1e-30))
    rel_grad_s = {k: float(np.linalg.norm(grad7_s[k] - grad_sum_s[k]) /
                           max(np.linalg.norm(grad7_s[k]), 1e-30)) for k in grad7_s}
    report["acq_type1_surface"] = {"nr": int(nrs), "nr_surface": int(nrs_s),
                                   "seven_vs_single_forward_rel_l2": rel_data_s,
                                   "seven_vs_single_gradient_rel_l2": rel_grad_s,
                                   "receiver_x_m": [float(rec_s[:, 0].min()), float(rec_s[:, 0].max())],
                                   "receiver_z_m": float(rec_s[0, 1])}
    table_rows.append(["acq_type=1 surface", "7shot_vs_1shot forward rel L2", f"{rel_data_s:.3e}"])
    table_rows.append(["acq_type=1 surface", "7shot_vs_1shot gradient rel L2",
                       ", ".join(f"{k}={v:.3e}" for k, v in rel_grad_s.items())])

    # ---------- write tables ----------
    report["comparison_table"] = table_rows
    with (out / "acquisition_table.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "check", "value"])
        w.writerows(table_rows)
    (out / "acquisition_check.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("Wrote", out, flush=True)


if __name__ == "__main__":
    main()
