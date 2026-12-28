#!/usr/bin/env python3
"""Round 9 residual-gather and band-spectrum outputs for a saved model.

Uses the actual 30 Hz 7-shot observations, computes one forward prediction and
writes shot-gather maps (observed/predicted/residual), per-band normalized
residual energies and a frequency spectrum CSV/PNG.  Truth is not used.
"""
from __future__ import annotations

import argparse
import csv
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

from case import DT, save_arrays  # noqa: E402
from invert import pressure  # noqa: E402
from round5_common import build_wave  # noqa: E402
from round5_pcs_chain import pcs_to_dv_coeff  # noqa: E402
from round7_common import C_MAIN, get_observations7, save_csv, save_json, truth_models  # noqa: E402
from round9_metrics import load_model_npz  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="model")
    ap.add_argument("--device", default="0:1")
    ap.add_argument("--shot", type=int, default=3)
    ap.add_argument("--cutoffs", default="10,20,25,35,40,55")
    ap.add_argument("--cache-dir", type=Path, default=REPO / "runs/round7/cache")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    truth, _, _ = truth_models()
    wave, pcs, elastic, uniform, parameters, sources, receivers, nrs, nrw, source = \
        build_wave(args.device, fdom=30.0, duration=0.8)
    source.Ricker(30.0)
    obs, obs_meta = get_observations7(wave, source, truth, 30.0, 0.8, C_MAIN,
                                      args.cache_dir, verify=False)
    model = load_model_npz(args.model)
    pred = pressure(wave, pcs_to_dv_coeff(model, C_MAIN)).copy()
    resid = (pred - obs).astype(np.float32)
    save_arrays(args.out / "prediction_residual.npz", pred=pred, residual=resid)
    nt, ntr = obs.shape
    nr = ntr // 7
    cutoffs = [float(x) for x in args.cutoffs.split(",") if x.strip()]
    from invert import Lowpass
    bands = []
    for co in cutoffs:
        lp = Lowpass(nt, co)
        o = lp.apply(obs).astype(np.float64)
        r = lp.apply(resid).astype(np.float64)
        eo = float(np.sum(o * o)); er = float(np.sum(r * r))
        bands.append({"cutoff_Hz": co, "obs_energy": eo, "residual_energy": er,
                      "residual_norm_l2": float(0.5 * er / max(eo, 1e-30)),
                      "residual_relative_l2": float(np.sqrt(er / max(eo, 1e-30)))})
    save_csv(args.out / "band_spectra.csv", bands)
    per_shot = []
    for s in range(7):
        sel = np.arange(s * nr, (s + 1) * nr)
        eo = float(np.sum(obs[:, sel].astype(np.float64) ** 2))
        er = float(np.sum(resid[:, sel].astype(np.float64) ** 2))
        per_shot.append({"shot": s, "source_x_m": float(sources[s, 0]),
                         "obs_energy": eo, "residual_energy": er,
                         "residual_norm_l2": float(0.5 * er / max(eo, 1e-30)),
                         "relative_l2": float(np.sqrt(er / max(eo, 1e-30)))})
    save_csv(args.out / "per_shot_residual.csv", per_shot)
    # global spectrum
    spec_o = np.mean(np.abs(np.fft.rfft(obs.astype(np.float64), axis=0)) ** 2, axis=1)
    spec_r = np.mean(np.abs(np.fft.rfft(resid.astype(np.float64), axis=0)) ** 2, axis=1)
    freq = np.fft.rfftfreq(nt, DT)
    save_csv(args.out / "frequency_spectrum.csv", [
        {"freq_Hz": float(freq[i]), "obs_power": float(spec_o[i]),
         "residual_power": float(spec_r[i])}
        for i in range(len(freq))])
    # shot gather figure
    s = int(args.shot) % 7
    sel = np.arange(s * nr, (s + 1) * nr)
    vmax = max(float(np.max(np.abs(obs[:, sel]))),
               float(np.max(np.abs(pred[:, sel]))), 1e-12)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    extent = (0, 1.0, 1.0, 0)  # generic receiver-group axis / depth
    for ax, arr, title in [
        (axes[0], obs[:, sel], "Observed"),
        (axes[1], pred[:, sel], "Predicted"),
        (axes[2], resid[:, sel], "Residual (amplified x2)"),
    ]:
        scale = 2.0 if "Residual" in title else 1.0
        im = ax.imshow(arr * scale, cmap="seismic", vmin=-vmax, vmax=vmax,
                       aspect="auto", extent=extent, interpolation="nearest")
        ax.set_title(f"{title} shot {s} (x={float(sources[s,0]):.1f} m)")
        ax.set_xlabel("Receiver index within shot (normalized)")
        ax.set_ylabel("Time (s)")
        fig.colorbar(im, ax=ax, shrink=.8)
    fig.suptitle(f"{args.label}: 30 Hz residual shot gather")
    fig.savefig(args.out / "residual_gathers.png", dpi=170)
    fig.savefig(args.out / "residual_gathers.pdf")
    plt.close(fig)
    # spectrum figure
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    axes[0].semilogy(freq, np.maximum(spec_o, 1e-30), label="obs")
    axes[0].semilogy(freq, np.maximum(spec_r, 1e-30), label="residual")
    for co in cutoffs:
        axes[0].axvline(co, color="grey", ls=":", lw=.5)
    axes[0].set_xlim(0, 70); axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Mean power"); axes[0].grid(alpha=.3); axes[0].legend(fontsize=8)
    axes[0].set_title("Observation and residual spectra")
    axes[1].plot([b["cutoff_Hz"] for b in bands],
                 [b["residual_relative_l2"] for b in bands], "o-")
    axes[1].set_xlabel("Lowpass cutoff (Hz)")
    axes[1].set_ylabel("Residual relative L2")
    axes[1].grid(alpha=.3); axes[1].set_title("Band residual energy")
    fig.savefig(args.out / "residual_spectrum.png", dpi=170)
    fig.savefig(args.out / "residual_spectrum.pdf")
    plt.close(fig)
    summary = {"label": args.label, "model": str(args.model),
               "bands": bands, "per_shot": per_shot,
               "observation_meta": {k: obs_meta.get(k) for k in
                                    ("fdom_Hz", "duration_s", "obs_sha256")},
               "forward": 1, "complete": True}
    save_json(args.out / "residual_summary.json", summary)
    print(f"residuals done {args.label} bands=" +
          ",".join(f"{b['cutoff_Hz']:g}:{b['residual_norm_l2']:.3e}" for b in bands))


if __name__ == "__main__":
    main()
