#!/usr/bin/env python3
"""Shared Round 5 utilities for source-frequency and calibration runs."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyopencl as cl

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(MON))
sys.path.insert(0, str(HERE))

from PyFWI import acquisition  # noqa: E402
from PyFWI.wave_propagation import WavePropagator  # noqa: E402

from case import (DT, FDOM, PCS_KEYS, PCS_LIMITS, PCS_SCALE, DV_KEYS,  # noqa: E402
                  layered_models, pcs_to_dv, save_arrays, save_json)
from invert import pressure  # noqa: E402
from round4_common import BandObjective  # noqa: E402

LAYERS = (("top", slice(0, 37)), ("middle", slice(37, 65)), ("deep", slice(65, 100)))
DH = 10.0
NS = 7


def sha256_arrays(**arrays):
    h = hashlib.sha256()
    for key in sorted(arrays):
        arr = np.ascontiguousarray(arrays[key])
        h.update(key.encode())
        h.update(str(arr.shape).encode())
        h.update(str(arr.dtype).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def backend_fingerprint():
    files = [REPO / "src" / "PyFWI" / name
             for name in ("elastic.cl", "wave_propagation.py", "rock_physics.py",
                          "grad_switcher.py", "acquisition.py")]
    files += [MON / "case.py", MON / "invert.py", HERE / "round4_common.py",
              HERE / "round5_common.py"]
    out = {}
    for path in files:
        if path.exists():
            out[str(path.relative_to(REPO))] = sha256_file(path)[:16]
    return out


def build_wave(device, fdom=30.0, duration=0.8, energy_balancing_kernel=False):
    """Build the fixed 7-shot Layered acquisition at source fdom and duration."""
    pcs, elastic, uniform_pcs = layered_models()
    shape = pcs[0]["phi"].shape
    parameters = {"dh": DH, "dt": DT, "t": float(duration), "fdom": float(fdom),
                  "sdo": 4, "npml": 20, "pmlR": 1e-5, "pml_dir": 2,
                  "rec_dis": DH, "acq_type": 2, "seimogram_shape": "2d",
                  "energy_balancing": bool(energy_balancing_kernel)}
    sources, receivers, nr_surface, nr_well = acquisition.acq_parameters(
        NS, DH, DH * shape[1], DH * shape[0], DH, parameters["sdo"], acq_type=2)
    sources[:, 0] = np.rint(sources[:, 0] / DH) * DH
    receivers[nr_well:nr_well + nr_surface, 1] -= 2 * DH
    source = acquisition.Source(sources, DH, DT)
    source.Ricker(float(fdom))
    os.environ["PYOPENCL_CTX"] = str(device)
    wave = WavePropagator(parameters, source, receivers, shape, components=0,
                          chpr=100, n_well_rec=nr_well)
    wave.energy_balancing = False
    return (wave, pcs, elastic, uniform_pcs, parameters, sources, receivers,
            nr_surface, nr_well, source)


def wavelet_diagnostics(source, fdom, duration, nt_ext):
    """Spectral peak, true injection delay, sampled length and record truncation."""
    t = np.asarray(source.t, dtype=np.float64)
    w = np.asarray(source.w, dtype=np.float64)
    dt = float(source.dt)
    # Ricker is injected in increasing source-sample order starting at ext t=0.
    k_peak = int(np.argmax(np.abs(w)))
    delay = float(t[k_peak] - t[0])
    start_time = float(t[0])
    end_inj_time = float((len(w) - 1) * dt)
    # spectrum of the source samples (zero-pad to a power of two / long trace)
    nfft = max(16384, int(2 ** np.ceil(np.log2(max(len(w), nt_ext) * 4))))
    spec = np.fft.rfft(w, n=nfft)
    power = np.abs(spec) ** 2
    freq = np.fft.rfftfreq(nfft, dt)
    mask = freq > 0.05
    peak_hz = float(freq[mask][int(np.argmax(power[mask]))]) if mask.any() else float("nan")
    centroid = float((freq * power).sum() / max(power.sum(), 1e-300))
    energy = float(np.sum(w * w))
    nonzero = np.where(np.abs(w) > 1e-10)[0]
    return {
        "fdom_requested_Hz": float(fdom),
        "source_dt_s": dt,
        "source_start_time_s": start_time,
        "source_samples": int(len(w)),
        "source_nominal_first_time_s": float(t[0]),
        "source_nominal_last_time_s": float(t[-1]),
        "source_peak_sample_index": k_peak,
        "source_injection_delay_s": delay,
        "source_last_injection_time_s": end_inj_time,
        "record_duration_s": float(duration),
        "record_samples_ext": int(nt_ext),
        "wavelet_truncated_by_record": bool(end_inj_time > duration + 1e-12),
        "wavelet_nonzero_index_range": [int(nonzero[0]), int(nonzero[-1])] if nonzero.size else [],
        "wavelet_min": float(w.min()), "wavelet_max": float(w.max()),
        "wavelet_energy_sum_w2": energy,
        "wavelet_spectral_peak_Hz": peak_hz,
        "wavelet_spectral_centroid_Hz": centroid,
    }


def gather_diagnostics(obs, duration, nr=288, ns=NS):
    """Energy, late-window fraction and significant-arrival extent."""
    arr = np.asarray(obs, dtype=np.float64)
    nt = arr.shape[0]
    # raw columns are receiver-fast within each shot after seismic_section reshape
    shot_energy = []
    for s in range(ns):
        block = arr[:, s * nr:(s + 1) * nr]
        shot_energy.append(float(np.sum(block * block)))
    total = float(np.sum(arr * arr))
    times = DT * np.arange(nt)
    env = np.sqrt(np.mean(arr ** 2, axis=1))
    mx = float(env.max()) if env.size else 0.0
    significant = np.where(env > max(0.01 * mx, 1e-12))[0]
    peak_time = float(times[int(np.argmax(env))]) if env.size else 0.0
    last_sig = float(times[int(significant[-1])]) if significant.size else 0.0
    first_sig = float(times[int(significant[0])]) if significant.size else 0.0
    late10 = float(np.mean(times >= duration * 0.9))
    late_mask = times >= duration * 0.9
    spec = np.fft.rfft(arr, axis=0)
    freq = np.fft.rfftfreq(nt, DT)
    power = np.mean(np.abs(spec) ** 2, axis=1)
    with np.errstate(invalid="ignore"):
        dom = float(freq[1:][int(np.argmax(power[1:]))]) if power.size > 1 else 0.0
    return {
        "gather_shape": list(arr.shape),
        "gather_total_energy": total,
        "gather_per_shot_energy": shot_energy,
        "gather_envelope_peak_time_s": peak_time,
        "gather_first_significant_time_s": first_sig,
        "gather_last_significant_time_s": last_sig,
        "gather_late_10pct_energy_fraction": float(
            np.sum(arr[late_mask] ** 2) / max(total, 1e-300)),
        "gather_late_10pct_env_fraction": float(
            np.sum(env[late_mask] ** 2) / max(np.sum(env ** 2), 1e-300)),
        "gather_spectral_peak_Hz": dom,
        "gather_abs_max": float(np.max(np.abs(arr))),
    }


def observation_key(wave, truth_pcs, fdom, duration, source):
    truth_dv = pcs_to_dv(truth_pcs)
    data = {
        "fdom": np.array([float(fdom)]),
        "duration": np.array([float(duration)]),
        "dh": np.array([DH]),
        "dt": np.array([DT]),
        "srcx": np.asarray(wave.srcx, dtype=np.int64),
        "srcz": np.asarray(wave.srcz, dtype=np.int64),
        "recx": np.asarray(wave.rec_loc[:, 0], dtype=np.float64),
        "recz": np.asarray(wave.rec_loc[:, 1], dtype=np.float64),
        "source_t": np.asarray(source.t, dtype=np.float64),
        "source_w": np.asarray(source.w, dtype=np.float64),
        "backend": np.frombuffer(json.dumps(backend_fingerprint(), sort_keys=True).encode(), dtype=np.uint8),
    }
    for key in DV_KEYS:
        data[f"truth_{key}"] = np.asarray(truth_dv[key], dtype="<f8")
    return sha256_arrays(**data)


def get_observations(wave, source, truth_pcs, fdom, duration, cache_dir,
                     device, verify=True, force=False):
    """Load or create observations for this source wavelet with verified key."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    source.Ricker(float(fdom))
    key = observation_key(wave, truth_pcs, fdom, duration, source)
    stem = f"obs_f{fdom:g}_t{duration:g}_{key[:16]}"
    path = cache_dir / f"{stem}.npz"
    meta_path = cache_dir / f"{stem}.json"
    truth_dv = pcs_to_dv(truth_pcs)
    hit = path.exists() and not force
    verified_diff = None
    if hit:
        with np.load(path) as saved:
            obs = np.array(saved["pressure_bl"], dtype=np.float32)
            saved_key = str(saved["cache_key"]) if "cache_key" in saved else ""
            saved_sha = str(saved["obs_sha256"]) if "obs_sha256" in saved else ""
        if saved_key != key:
            raise RuntimeError(f"cache key mismatch {path}: {saved_key} != {key}")
        if sha256_arrays(obs=obs) != saved_sha:
            raise RuntimeError(f"cached observation sha mismatch {path}")
        if verify:
            recomputed = pressure(wave, truth_dv)
            verified_diff = float(np.max(np.abs(recomputed - obs)))
            if verified_diff > 0.0:
                raise RuntimeError(f"cached observation differs from fresh forward: {verified_diff}")
            del recomputed
    else:
        obs = pressure(wave, truth_dv)
        save_arrays(path, pressure_bl=obs, pressure_delta=obs,
                    time_s=DT * np.arange(wave.nt_ext),
                    cache_key=np.array(key), obs_sha256=np.array(sha256_arrays(obs=obs)),
                    fdom=np.array(float(fdom)), duration=np.array(float(duration)))
    obs_sha = sha256_arrays(obs=obs)
    meta = {
        "fdom_Hz": float(fdom), "duration_s": float(duration),
        "cache_path": str(path), "cache_key": key, "cache_hit": bool(hit),
        "cache_verified_max_abs_diff": verified_diff,
        "obs_sha256": obs_sha,
        "wavelet": wavelet_diagnostics(source, fdom, duration, wave.nt_ext),
        "gather": gather_diagnostics(obs, duration, nr=int(wave.nr)),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    return obs, meta


def make_weights_map(shape, xi=0.1, beta=1.0):
    """Diagonal variable-transform scales D = sqrt(weights) matching trial weights."""
    values = (1.0, float(xi), float(beta))
    return {k: np.full(shape, np.sqrt(v), dtype=np.float64)
            for k, v in zip(PCS_KEYS, values)}


def gradient_layer_rows(label, band, cutoff, point, model, truth, objective,
                        model_start_for_update=None, active=None):
    """Compute total/data gradients, layer norms, cosines, updates and bounds."""
    active = list(PCS_KEYS) if active is None else list(active)
    y = objective.pack(model)
    loss, grad_y, detail = objective.evaluate(y)
    # grad_u = gradient wrt PCS in u-space (PCS_SCALE=1); remove penalty to get data
    grad_u_flat = grad_y / objective.D_flat
    offset = 0
    grad_u = {}
    for key in active:
        size = int(np.prod(objective.shape))
        grad_u[key] = grad_u_flat[offset:offset + size].reshape(objective.shape)
        offset += size
    penalty, grad_pen = objective.penalty(model)
    rows = []
    for key in PCS_KEYS:
        lo, hi = PCS_LIMITS[PCS_KEYS.index(key)]
        if key in grad_u:
            g_total = grad_u[key]
            g_data = g_total - grad_pen[key]
        else:
            g_total = np.zeros_like(model[key], dtype=np.float64)
            g_data = np.zeros_like(model[key], dtype=np.float64)
        err = np.asarray(truth[key], np.float64) - np.asarray(model[key], np.float64)
        arr = np.asarray(model[key], np.float64)
        delta = (arr - np.asarray(model_start_for_update[key], np.float64)
                 if model_start_for_update is not None else np.zeros_like(arr))
        for layer, sl in LAYERS:
            ge = err[sl]
            gt = g_total[sl]
            gd = g_data[sl]
            upd = delta[sl]
            norm_e = float(np.linalg.norm(ge))
            nt = float(np.linalg.norm(gt))
            nd = float(np.linalg.norm(gd))
            nu = float(np.linalg.norm(upd))
            rows.append({
                "label": label, "band": int(band), "cutoff_Hz": float(cutoff),
                "point": point, "param": key, "layer": layer,
                "is_active": bool(key in active),
                "objective_total": float(loss), "data_loss": float(detail["data"]),
                "penalty": float(penalty),
                "grad_total_l2": nt, "grad_data_l2": nd,
                "grad_total_max_abs": float(np.max(np.abs(gt))) if gt.size else 0.0,
                "grad_data_max_abs": float(np.max(np.abs(gd))) if gd.size else 0.0,
                "descent_cos_total": (float(np.sum(-gt * ge)) / (nt * norm_e)
                                      if nt * norm_e > 0 else None),
                "descent_cos_data": (float(np.sum(-gd * ge)) / (nd * norm_e)
                                     if nd * norm_e > 0 else None),
                "update_l2": nu,
                "update_max_abs": float(np.max(np.abs(upd))) if upd.size else 0.0,
                "update_cos_error": (float(np.sum(upd * ge)) / (nu * norm_e)
                                     if nu * norm_e > 0 else None),
                "bound_touch_fraction": float(np.mean((arr[sl] <= lo + 1e-6)
                                                      | (arr[sl] >= hi - 1e-6))),
                "near_bound_fraction": float(np.mean(
                    (arr[sl] <= lo + 0.01 * (hi - lo)) |
                    (arr[sl] >= hi - 0.01 * (hi - lo)))),
                "param_mean": float(np.mean(arr[sl])), "param_std": float(np.std(arr[sl])),
                "param_min": float(np.min(arr[sl])), "param_max": float(np.max(arr[sl])),
            })
    return rows, {"loss": float(loss), "data": float(detail["data"]),
                  "penalty": float(penalty), "loss_check": float(detail["data"] + penalty)}


def reference_30hz_evaluation(wave, source, truth_pcs, start_model, final_model,
                              duration, cache_dir, cutoffs, device, verify=False,
                              tikhonov_x=0.01):
    """Evaluate start/final models under 30 Hz observations and unified objectives."""
    from round4_common import unified_objective_value
    source.Ricker(30.0)
    obs, meta = get_observations(wave, source, truth_pcs, 30.0, duration,
                                 cache_dir, device, verify=verify)
    rows = []
    for cutoff in cutoffs:
        uf, df, pf = unified_objective_value(wave, obs, final_model, cutoff,
                                             tikhonov_x=tikhonov_x)
        u0, d0, p0 = unified_objective_value(wave, obs, start_model, cutoff,
                                             tikhonov_x=tikhonov_x)
        rows.append({
            "cutoff_Hz": float(cutoff),
            "start_unified": float(u0), "start_data": float(d0), "start_penalty": float(p0),
            "final_unified": float(uf), "final_data": float(df), "final_penalty": float(pf),
            "ratio_final_start": float(uf / u0) if u0 else None,
            "relative_reduction": float((u0 - uf) / u0) if u0 else None,
        })
    return {"observations": meta, "bands": rows,
            "sum_final_data": float(sum(r["final_data"] for r in rows)),
            "sum_start_data": float(sum(r["start_data"] for r in rows))}
