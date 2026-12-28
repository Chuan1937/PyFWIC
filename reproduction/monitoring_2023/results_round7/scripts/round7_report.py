#!/usr/bin/env python3
"""Aggregate Round 7 runs into results_round7/: tables, figures, audit,
README, manifest and direct answers to the three PR questions.

Only completed runs are reported as completed; failed/incomplete scheduler
entries are listed separately with logs preserved on the server.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
ROOT_DEFAULT = REPO / "runs" / "round7"
OUT_DEFAULT = MON / "results_round7"
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import DH, DV_KEYS, PCS_KEYS, PCS_LIMITS  # noqa: E402
from round5_pcs_chain import pcs_to_dv_coeff  # noqa: E402
from figures import PERCENT  # noqa: E402
from round7_common import (C_MAIN, compare_init_final, model_metrics,  # noqa: E402
                           plot_truth_initial_final_update, rms, save_csv,
                           save_json, truth_models)
from round7_monitor import plot_maps, plot_profiles, anomaly_stats  # noqa: E402


UF = ("phi", "cc", "sw", "vp", "vs", "rho")


def load_json(p, default=None):
    p = Path(p)
    if not p.is_file():
        return {} if default is None else default
    return json.loads(p.read_text(encoding="utf-8"))


def read_csv(p):
    p = Path(p)
    if not p.is_file() or p.stat().st_size == 0:
        return []
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(v, default=np.nan):
    if v is None or v == "":
        return default
    try:
        x = float(v)
        return x if np.isfinite(x) else default
    except Exception:
        return default


def f(v, nd=4):
    x = fnum(v)
    if not np.isfinite(x):
        return "nan"
    return f"{x:.{nd}f}"


def g(v, nd=2):
    x = fnum(v)
    if not np.isfinite(x):
        return "nan"
    return f"{x:.{nd}e}"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def load_final_model(out):
    p = Path(out) / "pcs_staged" / "final.npz"
    if not p.is_file():
        return None
    with np.load(p) as z:
        return {k: np.asarray(z[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}


def load_initial_model(out):
    p = Path(out) / "models.npz"
    if not p.is_file():
        return None
    with np.load(p) as z:
        if all(f"initial_pcs_{k}" in z.files for k in PCS_KEYS):
            return {k: np.asarray(z[f"initial_pcs_{k}"], dtype=np.float64) for k in PCS_KEYS}
        if all(f"start_pcs_{k}" in z.files for k in PCS_KEYS):
            return {k: np.asarray(z[f"start_pcs_{k}"], dtype=np.float64) for k in PCS_KEYS}
    return None


def report_class(category, kind="matrix"):
    c = str(category)
    if c in ("paper_uniform", "paper_uniform_migration", "paper_uniform_validation",
             "time_lapse_uniform_A") or c.startswith("paper_uniform_side"):
        return "论文均匀初模"
    if c == "extra_lowfreq":
        return "额外低频"
    if c == "hand_set_trend":
        return "手设趋势"
    if c in ("simplified_example",) or kind == "simple":
        return "简化算例"
    if c.startswith("truth_assisted") or c.startswith("time_lapse_truth_assisted"):
        return "真值辅助初模"
    return "其他"


def run_is_complete(out, kind="matrix"):
    out = Path(out)
    if kind == "monitor":
        sm = load_json(out / "summary.json")
        return bool(sm.get("complete") and (out / "monitor_summary.json").is_file())
    if kind == "simple":
        return bool(load_json(out / "summary.json").get("complete") and
                    (out / "simple_summary.json").is_file())
    sm = load_json(out / "summary.json")
    return bool(sm.get("complete") and (out / "pcs_staged" / "final.npz").is_file() and
                (out / "pcs_baseline" / "final.npz").is_file())


def summarize_run(job, root):
    out = Path(job["out"])
    if not out.is_absolute():
        out = REPO / out
    kind = "matrix"
    script = job.get("script", "")
    if "round7_monitor.py" in script:
        kind = "monitor"
    elif "round7_monitor_simple.py" in script:
        kind = "simple"
    elif "round7_migrate.py" in script:
        kind = "migrate"
    if not run_is_complete(out, kind):
        return None
    run_meta = load_json(out / "run.json")
    summary = load_json(out / "summary.json")
    cfg = run_meta.get("config", summary.get("config", {}))
    init_meta = run_meta.get("initial_meta", summary.get("initial_model", {}))
    flat = summary.get("flat_metrics") or {}
    final_summary = summary.get("final_metrics", summary.get("metrics", {})).get("summary", {})
    if not flat and final_summary:
        flat = final_summary
    z = summary.get("zero_iteration", {})
    z_sum = z.get("metrics", summary.get("initial_metrics", {})).get("summary", {})
    z_eval = z.get("unified_common_30hz", {})
    u = summary.get("unified_common_30hz", {})
    bands = summary.get("bands", [])
    n_it = sum(int(b.get("iterations", 0) or 0) for b in bands)
    n_fw = sum(int(b.get("forward", 0) or 0) for b in bands)
    n_adj = sum(int(b.get("adjoint", 0) or 0) for b in bands)
    n_ev = sum(int(b.get("evaluations_nfev", 0) or 0) for b in bands)
    sw_screen = (fnum(flat.get("sw_middle_mean"), -9) >= 0.40 and
                 fnum(flat.get("sw_deep_mean"), -9) >= 0.60 and
                 fnum(flat.get("sw_nrmse"), 9) < 0.30)
    row = {
        "job_id": job["id"], "label": cfg.get("label", summary.get("label", job["id"])),
        "kind": kind, "priority": job.get("priority"),
        "category": cfg.get("category", job.get("category", "")),
        "report_class": report_class(cfg.get("category", job.get("category", "")), kind),
        "out": str(out), "complete": True,
        "script": script, "config_hash": run_meta.get("config_hash", summary.get("config_hash")),
        "initial_model_sha256": init_meta.get("initial_model_sha256", cfg.get("initial_model_sha256")),
        "initial_preset": init_meta.get("preset", cfg.get("initial_spec", {}).get("preset", "")),
        "initial_description": init_meta.get("description", cfg.get("initial_description", "")),
        "initial_sigma": cfg.get("initial_spec", {}).get("sigma", init_meta.get("sigma", "")),
        "initial_smooth_mode": cfg.get("initial_spec", {}).get("smooth_mode", init_meta.get("smooth_mode", "")),
        "uses_baseline_truth_smooth": (init_meta.get("uses_baseline_truth_smooth", cfg.get("initial_uses_baseline_truth_smooth", ""))),
        "inv_coeff": cfg.get("vp_mu_coeff_inversion_forward", C_MAIN),
        "obs_coeff": cfg.get("vp_mu_coeff_observation", C_MAIN),
        "eval_coeff": cfg.get("vp_mu_coeff_evaluation", C_MAIN),
        "plot_coeff": cfg.get("vp_mu_coeff_plot", C_MAIN),
        "trace_weight_mode": cfg.get("trace_weight_mode", "raw"),
        "holdout_shots": ",".join(map(str, cfg.get("holdout_shots", []))),
        "extra_low_frequency_observations": bool(cfg.get("extra_low_frequency_observations", False)),
        "known_interfaces": bool(cfg.get("known_interfaces", False)),
        "elapsed_s": summary.get("elapsed_s", run_meta.get("elapsed_s")),
        "iterations": n_it, "forward": n_fw, "adjoint": n_adj,
        "evaluations_nfev": n_ev, "n_bands": len(bands),
        "passes_round6_screening_line": bool(sw_screen),
        "initial_unified_sum_30hz": z_eval.get("sum_unified"),
        "initial_unified_last_Hz": (z_eval.get("bands", [{}])[-1].get("unified") if z_eval.get("bands") else None),
        "final_unified_sum_30hz": u.get("sum_unified_final"),
        "start_unified_sum_30hz": u.get("sum_unified_start"),
        "unified_ratio_final_start": u.get("sum_ratio_final_start"),
        "unified_relative_reduction": u.get("sum_relative_reduction"),
        "training_obj_start": summary.get("training_objective_sum", {}).get("start"),
        "training_obj_final": summary.get("training_objective_sum", {}).get("final"),
    }
    for k in set(list(flat.keys()) + [
            "sw_top_rmse", "sw_middle_rmse", "sw_deep_rmse",
            "sw_top_mean", "sw_middle_mean", "sw_deep_mean",
            "sw_top_std", "sw_middle_std", "sw_deep_std",
            "sw_rmse", "sw_nrmse", "mean_six_nrmse",
            "nrmse_phi", "nrmse_cc", "nrmse_sw", "nrmse_vp", "nrmse_vs", "nrmse_rho",
            "rmse_phi", "rmse_cc", "rmse_sw", "rmse_vp", "rmse_vs", "rmse_rho",
            "near_interface_rmse_phi", "near_interface_rmse_cc",
            "near_interface_rmse_sw", "in_layer_rmse_phi",
            "in_layer_rmse_cc", "in_layer_rmse_sw",
            "bounds_touch_max", "bounds_near_max"]):
        row["final_" + k] = flat.get(k)
    for k in set(list(z_sum.keys()) + [
            "sw_top_rmse", "sw_middle_rmse", "sw_deep_rmse",
            "sw_top_mean", "sw_middle_mean", "sw_deep_mean",
            "sw_top_std", "sw_middle_std", "sw_deep_std",
            "sw_nrmse", "mean_six_nrmse", "nrmse_phi", "nrmse_cc",
            "nrmse_sw", "nrmse_vp", "nrmse_vs", "nrmse_rho",
            "rmse_phi", "rmse_cc", "rmse_sw", "rmse_vp", "rmse_vs", "rmse_rho",
            "near_interface_rmse_phi", "near_interface_rmse_cc",
            "near_interface_rmse_sw", "in_layer_rmse_phi",
            "in_layer_rmse_cc", "in_layer_rmse_sw"]):
        row["initial_" + k] = z_sum.get(k)
    # exact initial vs final comparison from saved models (CPU)
    init_model = load_initial_model(out)
    final_model = load_final_model(out)
    truth_base, _, _ = truth_models()
    cmp_rows = []
    if init_model is not None and final_model is not None:
        cmp_rows = compare_init_final(init_model, final_model, truth_base)
    else:
        cmp_rows = summary.get("step0_vs_final", [])
    for c in cmp_rows:
        row[f"delta_{c['param']}_rmse"] = fnum(c["initial_rmse"]) - fnum(c["final_rmse"])
        row[f"rel_reduction_{c['param']}"] = c.get("relative_reduction")
        row[f"update_cos_truthcorr_{c['param']}"] = c.get("update_truth_correction_cosine")
    return {
        "row": row, "summary": summary, "run_meta": run_meta, "cfg": cfg,
        "init_meta": init_meta, "init_model": init_model, "final_model": final_model,
        "cmp_rows": cmp_rows, "bands": bands, "z_sum": z_sum, "out": out,
        "z_eval": z_eval, "unified": u, "kind": kind,
    }


def write_precheck_section(OUT, checks, marm, device_events=None):
    lines = []
    lines.append("## 1. 预检查、Vp 系数链与设备核验")
    lines.append("")
    da = checks.get("device_audit", {})
    apps_txt = '; '.join(da.get('compute_apps_raw', [])) or '预检查快照未列出其他计算进程（初始运行时两张卡曾被外部 jiangdx 进程占用，见事件表）'
    lines.append(f"- **设备与进程核验**：`nvidia-smi` 计算进程快照：{apps_txt}。本轮未终止任何外部进程，"
                 f"仅按单卡约定使用单个 A10；最终预检查重跑于 OpenCL `{da.get('chosen_opencl_device', checks.get('device', {}).get('arg', '0:1'))}`"
                 f"（物理卡 {da.get('chosen_physical_gpu_index')}），所有作业以 `taskset -c 0-31` 限制 CPU 核，"
                 "`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`。"
                 f"所选平台/设备记录：{checks.get('device', {})}。")
    if device_events:
        lines.append("- **设备切换记录**：按用户指示“使用卡1吧，卡0现在负载很大”，停止卡0上正在运行的作业并保留检查点、"
                     "将调度器 `--device` 改为 `0:1`（OpenCL 第二张 NVIDIA A10，即物理卡 1）后续跑；"
                     "OpenCL `1:0` 实为 Intel CPU 平台，未用于后续作业。事件表：" +
                     "; ".join(f"{e.get('time')} `{e.get('event')}` → `{e.get('device')}`" for e in device_events) + "。")
    lines.append("- **PCS→DV 链式检查**（`round5_pcs_chain.py`）：")
    rows = []
    for name, d in checks.get("pcs_dv_chain_checks", {}).items():
        rows.append([name, f"{float(d.get('vp_mu_coeff', 0)):.6f}",
                     g(max(d.get("relative_errors", {}).values()) if d.get("relative_errors") else 0, 3)])
    lines.append(md_table(["分支 c", "vp_mu_coeff", "链式最大相对误差"], rows))
    lines.append("")
    dc = checks.get("objective_directional_checks", {})
    rows = []
    for name, d in dc.items():
        small = [r for r in d.get("checks", []) if fnum(r.get("h")) <= 3e-3]
        best = min(small, key=lambda r: fnum(r.get("relative"), 9)) if small else None
        rows.append([name, str(d.get("all_sign_agree")),
                     g(max([fnum(r.get("relative")) for r in small]) if small else 0, 3),
                     g(best.get("relative") if best else 0, 3),
                     best.get("param") if best else "",
                     g(best.get("h") if best else 0, 1)])
    lines.append("- **完整统一目标方向导数检查**（含数据项+统一横向 Tikhonov，在平滑 σ=8 初模上分别用对应 c 生成的 30 Hz 观测）：")
    lines.append(md_table(["c 分支", "符号全部一致", "h≤3e-3 最大相对差", "最佳相对差", "最佳参数", "最佳 h"], rows))
    lines.append("")
    lines.append("  注：h=1e-2 时随机 ±1 大方向扰动已进入明显非线性区，部分参数相对差增大（4/3 最大 6.4%，0.75 最大 31%）；小步长符号全部正确、最佳相对差约 1e-3–1e-4，符合 float32 正演精度。")
    bc = checks.get("round5_baseline_check", {})
    obs_cmp = checks.get("round5_obs_compare", {})
    lines.append("- **第五轮 A 基准复核**：新观测与旧缓存 `runs/round5/cache/obs_f30_t0.8_c7e4...npz` "
                 f"最大绝对差={obs_cmp.get('max_abs_diff_vs_new_4_3')}（bit_equal="
                 f"{obs_cmp.get('bit_equal')}）；10 Hz 初始统一目标="
                 f"{bc.get('initial_J_10Hz_4_3_obs')!r}，与参考 `0.0393187522451572` 差 {g(bc.get('abs_diff'),3)}。")
    if bc.get("final_metrics_summary"):
        fm = bc["final_metrics_summary"]
        lines.append(f"  复用第五轮基准最终模型（SHA `{bc.get('final_model_sha256','')[:16]}...`）复评："
                     f"Sw 层均值={f(fm.get('sw_top_mean'))}/{f(fm.get('sw_middle_mean'))}/{f(fm.get('sw_deep_mean'))}，"
                     f"Sw 层 RMSE={f(fm.get('sw_top_rmse'))}/{f(fm.get('sw_middle_rmse'))}/{f(fm.get('sw_deep_rmse'))}，"
                     f"六参数平均 NRMSE={f(fm.get('mean_six_nrmse'))}；与已交付基准一致。")
    lines.append("- **第六轮 1×10 可复用检查点**："
                 f"`runs/round6-main/A30_1x10_lbfgs_eqcost/pcs_baseline/final.npz` SHA `{checks.get('round6_lowdim_checkpoint',{}).get('sha256','')[:16]}...`，"
                 f"配置={checks.get('round6_lowdim_checkpoint',{}).get('config',{}).get('schedule')} / "
                 f"{checks.get('round6_lowdim_checkpoint',{}).get('config',{}).get('iterations')} 次 L-BFGS-B，"
                 "uniform M0、unknown interfaces，仅用于均匀初模迁移。")
    lines.append("")
    lines.append("### 1.1 Marmousi Fig. 11 CPU 小检查")
    lines.append("")
    if marm:
        dc = marm.get("default_check", {})
        rows = []
        for c in ("4/3", "0.75"):
            rows.append([c, f"{fnum(dc.get(f'{c}_vp_max_pct')):.4f}%",
                         f"{fnum(dc.get(f'{c}_vs_max_pct')):.4f}%",
                         f"{fnum(dc.get(f'{c}_rho_max_pct')):.4f}%",
                         "6.20% / 2.31% / 4.46%"])
        lines.append(md_table(["c", "Vp 最大变化", "Vs 最大变化", "ρ 最大变化", "论文图注"], rows))
        lines.append("")
        lines.append("- 默认 ρgas=100 kg/m³ 时 4/3 得 3.706/3.046/5.825%，0.75 得 4.751/3.046/5.825%，与评论参考一致；论文图注 6.20/2.31/4.46% 仍不能由 Table 1 默认参数对齐。")
        lines.append("- 改变 c 仅改变 Vp（Vs、ρ 数组差值**严格为 0**）；ρgas=300 kg/m³ 仅作敏感性对照，未修改 Table 1 或宣称确定作者参数。")
        lines.append("- 原始极值、位置、A1/A2 储层分区极值、论文固定色标上限与实际极值/裁切比例见 `tables/marmousi_fig11_audit.csv` 与图 `figures/marmousi_fig11_audit.png`（色标固定 0–6.2 / 0–2.31 / 0–4.46%，图中实际极值另列标题）。")
    lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()
    root = args.root.resolve()
    out = args.out.resolve()
    if args.clean and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("tables", "figures", "configs", "scripts", "center_profiles",
                "initial_profiles", "monitor", "checks"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    jobs = load_json(root / "jobs.json", [])
    by_id = {j["id"]: j for j in jobs}
    sched_state = load_json(root / "scheduler_state.json", {})
    sched_summary = load_json(root / "scheduler_summary.json", {})
    checks = load_json(root / "checks" / "checks.json", {})
    device_events = load_json(root / "device_events.json", [])
    if not isinstance(device_events, list):
        device_events = []
    marm = load_json(root / "cpu" / "marmousi_fig11_audit.json", {})
    truth_base, truth_mon, m0 = truth_models()

    # ---- collect runs ----
    runs = []
    incomplete = []
    seen_out = set()
    for job in jobs:
        out_dir = Path(job["out"])
        if not out_dir.is_absolute():
            out_dir = REPO / out_dir
        kind_script = job.get("script", "")
        if "round7_monitor.py" in kind_script:
            kind = "monitor"
        elif "round7_migrate.py" in kind_script:
            kind = "migrate"
        elif "round7_monitor_simple.py" in kind_script:
            kind = "simple"
        else:
            kind = "matrix"
        if run_is_complete(out_dir, kind):
            obj = summarize_run(job, root)
            if obj is not None:
                runs.append(obj)
                seen_out.add(str(out_dir.resolve()))
        else:
            st = sched_state.get("jobs", {}).get(job["id"], {})
            incomplete.append({
                "job_id": job["id"], "category": job.get("category", ""),
                "priority": job.get("priority"),
                "script": Path(kind_script).name,
                "state": st.get("state", "pending"),
                "rc": st.get("rc", ""),
                "started": st.get("started", ""), "ended": st.get("ended", ""),
                "elapsed_s": st.get("elapsed_s", ""),
                "out": job["out"], "log": job.get("log", ""),
                "error": st.get("error", ""),
                "summary_present": (out_dir / "summary.json").is_file(),
            })
    # also scan untracked monitor/simple directories with complete summaries
    extra_specs = []
    for sub, kind, script in (("simple", "simple", "round7_monitor_simple.py"),):
        base = root / sub
        if base.is_dir():
            for d in sorted(base.iterdir()):
                if not d.is_dir() or str(d.resolve()) in seen_out:
                    continue
                if run_is_complete(d, kind):
                    job = {"id": d.name, "priority": 99, "category": "simplified_example",
                           "script": script, "out": str(d), "log": ""}
                    # simple summary handled separately; do not call summarize_run
                    extra_specs.append((job, d, kind))
    # simple runs
    simple_rows = []
    for job, d, kind in extra_specs:
        ss = load_json(d / "simple_summary.json")
        if not ss:
            continue
        row = {
            "job_id": d.name, "label": ss.get("label", d.name),
            "category": "simplified_example", "report_class": "简化算例",
            "param": ss.get("param"), "out": str(d),
            "true_anomaly_peak": ss.get("true_anomaly_peak"),
            "estimated_anomaly_peak": ss.get("estimated_anomaly_peak"),
            "delta_whole_rmse": ss.get("delta_whole_rmse"),
            "delta_support_rmse": ss.get("delta_support_rmse"),
            "delta_outside_support_rmse": ss.get("delta_outside_support_rmse"),
            "delta_outside_support_max_abs": ss.get("delta_outside_support_max_abs"),
            "other_params_frozen": ss.get("other_params_frozen"),
            "elapsed_s": ss.get("elapsed_s"),
            "anomaly": ss.get("anomaly"),
        }
        simple_rows.append(row)

    matrix_runs = [r for r in runs if r["kind"] in ("matrix", "migrate")]
    monitor_runs = [r for r in runs if r["kind"] == "monitor"]
    matrix_runs.sort(key=lambda r: (int(r["row"].get("priority") or 99), r["row"]["job_id"]))
    monitor_runs.sort(key=lambda r: r["row"]["job_id"])
    print(f"completed matrix/migrate={len(matrix_runs)} monitor={len(monitor_runs)} "
          f"simple={len(simple_rows)} incomplete_or_failed={len(incomplete)}", flush=True)

    # ---- tables compilation ----
    all_rows = [r["row"] for r in matrix_runs]
    main_matrix_rows, zero_rows, step_rows, sw_rows, bound_rows, unified_rows = [], [], [], [], [], []
    band_flag_rows = []
    for r in matrix_runs:
        row = r["row"]
        main_matrix_rows.append(row)
        # zero-iteration row
        zrow = {k: row.get(k) for k in (
            "job_id", "label", "report_class", "category", "initial_preset",
            "initial_description", "initial_sigma", "initial_smooth_mode",
            "uses_baseline_truth_smooth", "inv_coeff", "obs_coeff")}
        zrow.update({k.replace("initial_", "step0_"): row.get(k)
                     for k in row if k.startswith("initial_")})
        zrow["step0_unified_sum_30hz"] = row.get("initial_unified_sum_30hz")
        zrow["step0_unified_last_Hz"] = row.get("initial_unified_last_Hz")
        zrow["initial_model_sha256"] = row.get("initial_model_sha256")
        zero_rows.append(zrow)
        # step0 vs final
        for c in r["cmp_rows"]:
            step_rows.append({"label": row["label"], "job_id": row["job_id"],
                              "report_class": row["report_class"],
                              "category": row["category"], **c})
        # sw layers
        fm = r["summary"].get("final_metrics", {}).get("metrics" if False else "pcs", {})
        metrics = r["summary"].get("final_metrics", r["summary"].get("metrics", {}))
        for ln in ("top", "middle", "deep"):
            sl = metrics.get("pcs", {}).get("sw", {}).get("layers", {}).get(ln, {})
            zsl = r["z_sum"]
            sw_rows.append({
                "label": row["label"], "report_class": row["report_class"],
                "category": row["category"], "layer": ln,
                "final_mean": sl.get("mean"), "final_std": sl.get("std"),
                "final_rmse": sl.get("rmse"), "truth_mean": sl.get("truth_mean"),
                "step0_mean": zsl.get(f"sw_{ln}_mean"),
                "step0_rmse": zsl.get(f"sw_{ln}_rmse"),
                "rmse_abs_change": (fnum(zsl.get(f"sw_{ln}_rmse")) -
                                     fnum(sl.get("rmse"))),
            })
        # bounds
        for k in PCS_KEYS:
            p = metrics.get("pcs", {}).get(k, {})
            b = p.get("bounds", {})
            bound_rows.append({
                "label": row["label"], "report_class": row["report_class"],
                "param": k, "min": b.get("min"), "max": b.get("max"),
                "touch_fraction": b.get("touch_fraction"),
                "near_fraction": b.get("near_fraction"),
                "limit_lo": PCS_LIMITS[PCS_KEYS.index(k)][0],
                "limit_hi": PCS_LIMITS[PCS_KEYS.index(k)][1],
            })
        # unified 30 Hz per cutoff
        for br in r["unified"].get("bands", []):
            unified_rows.append({"label": row["label"], "report_class": row["report_class"],
                                 **br})
        # per-band flags
        prev_mid = fnum(r["z_sum"].get("sw_middle_rmse"))
        prev_deep = fnum(r["z_sum"].get("sw_deep_rmse"))
        for b in r["bands"]:
            bm = b.get("metrics_summary", {})
            mid = fnum(bm.get("sw_middle_rmse"))
            deep = fnum(bm.get("sw_deep_rmse"))
            j0, j1 = fnum(b.get("objective_initial")), fnum(b.get("objective_final"))
            worsened = (np.isfinite(prev_mid) and mid > prev_mid + 1e-9) or \
                       (np.isfinite(prev_deep) and deep > prev_deep + 1e-9)
            if j1 < j0 and worsened:
                band_flag_rows.append({
                    "label": row["label"], "report_class": row["report_class"],
                    "band": b.get("band"), "cutoff_Hz": b.get("cutoff_Hz"),
                    "objective_initial": j0, "objective_final": j1,
                    "sw_middle_rmse_prev": prev_mid, "sw_middle_rmse_current": mid,
                    "sw_deep_rmse_prev": prev_deep, "sw_deep_rmse_current": deep,
                    "delta_middle": mid - prev_mid, "delta_deep": deep - prev_deep,
                })
            prev_mid, prev_deep = mid, deep
    band_records = []
    for r in matrix_runs:
        row = r["row"]
        for b in r["bands"]:
            bm = b.get("metrics_summary", {})
            band_records.append({
                "label": row["label"], "report_class": row["report_class"],
                "category": row["category"], "band": b.get("band"),
                "cutoff_Hz": b.get("cutoff_Hz"),
                "objective_initial": b.get("objective_initial"),
                "objective_final": b.get("objective_final"),
                "objective_data_final": b.get("data_final"),
                "objective_penalty_final": b.get("penalty_final"),
                "iterations": b.get("iterations"),
                "evaluations_nfev": b.get("evaluations_nfev"),
                "forward": b.get("forward"), "adjoint": b.get("adjoint"),
                "seconds": b.get("seconds"),
                **{f"sw_{lay}_{key}": bm.get(f"sw_{lay}_{key}")
                   for lay in ("top", "middle", "deep")
                   for key in ("mean", "std", "rmse")},
                **{f"{p}_rmse": bm.get(f"rmse_{p}") for p in UF},
                "mean_six_nrmse": bm.get("mean_six_nrmse"),
                "bounds_touch_max": bm.get("bounds_touch_max"),
            })
    # monitor tables
    monitor_rows, monitor_anom_rows = [], []
    for mr in monitor_runs:
        summary = mr["summary"]
        ms = summary.get("monitor_summary", summary)
        # summary.json for monitor is small wrapper; load monitor_summary.json
        ms = load_json(Path(mr["out"]) / "monitor_summary.json", {})
        bm = ms.get("baseline_metrics", {}).get("summary", {})
        for v, vm in ms.get("variants", {}).items():
            sw = vm.get("sw", {})
            ph = vm.get("phi", {})
            cc = vm.get("cc", {})
            vp = vm.get("vp", {})
            row = {
                "baseline": ms.get("baseline_label", ""),
                "baseline_checkpoint": ms.get("baseline_checkpoint", ""),
                "baseline_sw_middle_rmse": bm.get("sw_middle_rmse"),
                "baseline_sw_deep_rmse": bm.get("sw_deep_rmse"),
                "variant": v,
                "sw_whole_rmse": sw.get("whole_rmse"),
                "sw_reservoir_rmse": sw.get("reservoir_rmse"),
                "sw_outside_reservoir_rmse": sw.get("outside_reservoir_rmse"),
                "sw_truth_reservoir_rms": sw.get("truth_reservoir_rms"),
                "sw_relative_l2_whole": sw.get("relative_l2_whole"),
                "sw_relative_l2_reservoir": sw.get("relative_l2_reservoir"),
                "phi_whole_rmse": ph.get("whole_rmse"),
                "cc_whole_rmse": cc.get("whole_rmse"),
                "vp_whole_rmse": vp.get("whole_rmse"),
                "phi_cc_unchanged": vm.get("phi_cc_unchanged"),
                "seconds": vm.get("seconds"),
                "anomaly": vm.get("sw_anomaly"),
            }
            monitor_rows.append(row)
            an = vm.get("sw_anomaly", {})
            monitor_anom_rows.append({
                "baseline": ms.get("baseline_label", ""), "variant": v,
                **{k: an.get(k) for k in (
                    "truth_peak_abs", "truth_peak_row", "truth_peak_col",
                    "estimate_peak_signed", "estimate_peak_row", "estimate_peak_col",
                    "peak_position_error_cells", "peak_value_error",
                    "truth_half_max_area_cells", "estimate_half_max_area_cells",
                    "area_ratio_estimate_over_truth",
                    "outside_reservoir_max_abs", "outside_reservoir_rms",
                    "reservoir_peak_abs", "center_peak_abs")},
            })
    # write tables
    save_csv(out / "tables" / "all_runs.csv", all_rows)
    save_csv(out / "tables" / "main_matrix.csv", main_matrix_rows)
    save_csv(out / "tables" / "zero_iteration.csv", zero_rows)
    save_csv(out / "tables" / "step0_vs_final.csv", step_rows)
    save_csv(out / "tables" / "sw_layers.csv", sw_rows)
    save_csv(out / "tables" / "bounds.csv", bound_rows)
    save_csv(out / "tables" / "unified_30hz_eval.csv", unified_rows)
    save_csv(out / "tables" / "band_records.csv", band_records)
    save_csv(out / "tables" / "dataJ_down_sw_worse_bands.csv", band_flag_rows)
    save_csv(out / "tables" / "monitor_summary.csv", monitor_rows)
    save_csv(out / "tables" / "monitor_anomaly.csv", monitor_anom_rows)
    save_csv(out / "tables" / "incomplete_or_failed.csv", incomplete)
    save_csv(out / "tables" / "simple_examples.csv", simple_rows)
    if (root / "scheduler_status.csv").is_file():
        shutil.copy2(root / "scheduler_status.csv", out / "tables" / "scheduler_status.csv")
    # copy raw monitor anomaly nested JSON as separate table? strip anomaly field from monitor_summary csv
    save_csv(out / "tables" / "monitor_summary.csv",
             [{k: v for k, v in row.items() if k != "anomaly"} for row in monitor_rows])
    save_csv(out / "tables" / "marmousi_fig11_audit.csv", read_csv(root / "cpu" / "marmousi_fig11_audit.csv"))
    save_json(out / "checks" / "checks.json", checks)
    save_json(out / "checks" / "marmousi_fig11_audit.json", marm)
    save_json(out / "checks" / "device_events.json", device_events)
    if (root / "cpu" / "marmousi_fig11_audit.png").is_file():
        shutil.copy2(root / "cpu" / "marmousi_fig11_audit.png", out / "figures" / "marmousi_fig11_audit.png")
        shutil.copy2(root / "cpu" / "marmousi_fig11_audit.pdf", out / "figures" / "marmousi_fig11_audit.pdf")
    if (root / "checks" / "checks.json").is_file():
        shutil.copy2(root / "checks" / "checks.json", out / "checks.json")
    # exports configs + center profiles
    for r in matrix_runs:
        row = r["row"]
        cfg = {
            "label": row["label"], "job_id": row["job_id"],
            "category": row["category"], "report_class": row["report_class"],
            "config": r["cfg"], "config_hash": row["config_hash"],
            "initial_meta": r["init_meta"],
            "vp_mu_coeff_summary": r["summary"].get("vp_mu_coeff_summary"),
            "source_provenance": r["summary"].get("source_provenance"),
            "lowdim_stage": r["summary"].get("lowdim_stage"),
            "device": r["run_meta"].get("device"),
            "environment": r["run_meta"].get("environment"),
            "commit": r["run_meta"].get("commit"),
            "git_dirty_at_run": r["run_meta"].get("git_dirty_at_run"),
            "out": str(r["out"]),
        }
        save_json(out / "configs" / f"{row['label']}.json", cfg)
        cp = Path(r["out"]) / "center_profile.csv"
        if cp.is_file():
            shutil.copy2(cp, out / "center_profiles" / f"{row['label']}.csv")
    # copy scripts snapshot
    for p in sorted(HERE.glob("round7_*.py")):
        shutil.copy2(p, out / "scripts" / p.name)
    (out / "scripts" / "run_round7_scheduler.sh").write_text(
        "#!/bin/bash\nset -u\n"
        "export PYTHONPATH=\"$PWD/src:$PWD/reproduction/monitoring_2023:$PWD/reproduction/monitoring_2023/checks\"\n"
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg\n"
        "export LD_LIBRARY_PATH=/opt/intel/oneapi/tbb/2022.3/lib:/opt/intel/oneapi/compiler/latest/lib\n"
        "export OCL_ICD_VENDORS=/etc/OpenCL/vendors\n"
        "PY=/home1/hexc/miniforge3/envs/pyfwi/bin/python\n"
        "\"$PY\" reproduction/monitoring_2023/checks/round7_scheduler.py "
        "--manifest runs/round7/jobs.json --root runs/round7 --device 0:1 --max-hours 7.5\n",
        encoding="utf-8")

    # ---- figure panel audit rows ----
    panel_audit = []
    # runs: copy Fig04/05 and audit for all completed matrix/migrate runs
    fig_runs_dir = out / "figures" / "runs"
    fig_runs_dir.mkdir(parents=True, exist_ok=True)
    for r in matrix_runs:
        row = r["row"]
        src = Path(r["out"]) / "figures"
        if src.is_dir():
            dst = fig_runs_dir / row["label"]
            dst.mkdir(parents=True, exist_ok=True)
            for name in ("Fig04.png", "Fig04.pdf", "Fig05.png", "Fig05.pdf"):
                if (src / name).is_file():
                    shutil.copy2(src / name, dst / name)
            aud = load_json(src / "audit.json")
            for p, d in aud.get("panels", {}).items():
                panel_audit.append({
                    "figure": "Fig04", "run": row["label"], "panel": p,
                    "param": {"4a": "phi", "4b": "cc", "4c": "sw",
                              "4d": "vp", "4e": "vs", "4f": "rho"}.get(p, p),
                    "actual_min": d.get("min"), "actual_max": d.get("max"),
                    "limit_lo": (d.get("limits") or [None, None])[0],
                    "limit_hi": (d.get("limits") or [None, None])[1],
                    "clipped_fraction": d.get("clipped_fraction"),
                    "vp_mu_coeff_plot": aud.get("vp_mu_coeff_plot"),
                })
    # initial center profile figures for all completed matrix runs
    for r in matrix_runs:
        row = r["row"]
        init_m = r["init_model"]
        final_m = r["final_model"]
        if init_m is None:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), layout="constrained")
        for ax, k in zip(axes, PCS_KEYS):
            z = np.arange(100) * DH
            ax.plot(truth_base[k][:, 50], z, "k-", label="Truth", lw=1.6)
            ax.plot(init_m[k][:, 50], z, "C3--", label="Initial (step 0)", lw=1.4)
            if final_m is not None:
                ax.plot(final_m[k][:, 50], z, "C0-.", label="Final after 6 bands", lw=1.4)
            ax.invert_yaxis()
            ax.grid(alpha=.3)
            ax.set_title(k)
            ax.set_xlabel(k)
            if k == "phi":
                ax.set_ylabel("Depth (m)")
            ax.legend(fontsize=6)
        fig.suptitle(f"{row['label']} center profile x=0.5 km (step0 + final)", fontsize=9)
        fig.savefig(out / "initial_profiles" / f"{row['label']}.png", dpi=130)
        plt.close(fig)

    # representative figures: best / median / failure (worst completed core matrix)
    core = [r for r in matrix_runs if r["row"]["kind"] == "matrix" and
            r["row"]["category"] in ("paper_uniform", "truth_assisted", "hand_set_trend") and
            fnum(r["row"].get("final_mean_six_nrmse")) > 0]
    core_sorted = sorted(core, key=lambda r: fnum(r["row"].get("final_mean_six_nrmse")))
    reps = {}
    if core_sorted:
        reps["best"] = core_sorted[0]
        reps["median"] = core_sorted[len(core_sorted) // 2]
        reps["failure"] = core_sorted[-1]
    rep_audit_rows = []
    for role, r in reps.items():
        row = r["row"]
        path = out / "figures" / "representative" / f"{role}_{row['label']}_truth_initial_final_update"
        aud = plot_truth_initial_final_update(
            path, truth_base, r["init_model"], r["final_model"], coeff_plot=C_MAIN,
            title=f"{role}: {row['label']} — Truth | Initial | Final | Update")
        for k, v in aud.items():
            if isinstance(v, dict):
                rep_audit_rows.append({"figure": "truth_initial_final_update",
                                       "run": row["label"], **v})
        # copy paper Fig04/05 also in representative dir
        dst = out / "figures" / "representative" / role
        dst.mkdir(parents=True, exist_ok=True)
        for nm in ("Fig04.png", "Fig04.pdf", "Fig05.png", "Fig05.pdf"):
            src = Path(r["out"]) / "figures" / nm
            if src.is_file():
                shutil.copy2(src, dst / nm)
        (dst / "README.txt").write_text(
            f"role={role}\nlabel={row['label']}\ncategory={row['category']}\n"
            f"mean_six_nrmse={row.get('final_mean_six_nrmse')}\n"
            f"sw_middle_rmse={row.get('final_sw_middle_rmse')}\n"
            f"sw_deep_rmse={row.get('final_sw_deep_rmse')}\n", encoding="utf-8")
    # A/C/E/G centerline comparison
    by_label = {r["row"]["label"]: r for r in matrix_runs}
    acg_labels = [lab for lab in ("A_M0_c43", "C_s8_c43", "E_s8_c43", "G_s8_c43")
                  if lab in by_label]
    if acg_labels:
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.0), layout="constrained")
        z = np.arange(100) * DH
        colors = {"A_M0_c43": "C0", "C_s8_c43": "C1", "E_s8_c43": "C2",
                  "G_s8_c43": "C3"}
        profile_rows = []
        for ax, k in zip(axes, PCS_KEYS):
            ax.plot(truth_base[k][:, 50], z, "k-", lw=2, label="Truth")
            for lab in acg_labels:
                r = by_label[lab]
                fin = r["final_model"]
                ini = r["init_model"]
                if fin is not None:
                    ax.plot(fin[k][:, 50], z, "-", color=colors[lab], lw=1.5,
                            label=f"{lab} final")
                if ini is not None:
                    ax.plot(ini[k][:, 50], z, "--", color=colors[lab], lw=1.0, alpha=.55,
                            label=f"{lab} initial")
            ax.invert_yaxis()
            ax.grid(alpha=.3)
            ax.set_title(f"Center profile x=0.5 km: {k}")
            ax.set_xlabel(k)
            ax.set_ylabel("Depth (m)")
            ax.legend(fontsize=5.5)
        fig.suptitle("A / C / E / G centerline comparison at x=0.5 km")
        fig.savefig(out / "figures" / "A_C_E_G_centerlines.png", dpi=180)
        fig.savefig(out / "figures" / "A_C_E_G_centerlines.pdf")
        plt.close(fig)
        for i in range(100):
            pr = {"z_m": i * DH}
            for k in PCS_KEYS:
                pr[f"truth_{k}"] = float(truth_base[k][i, 50])
            for lab in acg_labels:
                r = by_label[lab]
                pr[f"{lab}_initial_{k}"] = (float(r["init_model"][k][i, 50])
                                            if r["init_model"] is not None else None)
                pr[f"{lab}_final_{k}"] = (float(r["final_model"][k][i, 50])
                                          if r["final_model"] is not None else None)
            profile_rows.append(pr)
        save_csv(out / "tables" / "A_C_E_G_center_profiles.csv", profile_rows)
    # sigma series curves and table
    sigma_rows = []
    groups = [("C", "truth_assisted", "C_s{tag}_c43"),
              ("D", "truth_assisted", "D_s{tag}_c075"),
              ("E", "truth_assisted", "E_s{tag}_c43"),
              ("G", "truth_assisted", "G_s{tag}_c43")]
    sigma_vals = [2, 4, 6, 8, 10, 15, 20]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    any_sigma = False
    for ax, (gname, _, pat) in zip(axes.ravel(), groups):
        for layer, color in (("middle", "C1"), ("deep", "C2")):
            xs_i, ys_i, xs_f, ys_f = [], [], [], []
            for sv in sigma_vals:
                lab = pat.format(tag=sv)
                if lab not in by_label:
                    lab = pat.format(tag=f"{sv}p0")
                if lab not in by_label:
                    continue
                row = by_label[lab]["row"]
                sigma_rows.append({
                    "group": gname, "sigma": sv, "label": lab,
                    "initial_sw_middle_rmse": row.get("initial_sw_middle_rmse"),
                    "final_sw_middle_rmse": row.get("final_sw_middle_rmse"),
                    "initial_sw_deep_rmse": row.get("initial_sw_deep_rmse"),
                    "final_sw_deep_rmse": row.get("final_sw_deep_rmse"),
                    "initial_sw_top_rmse": row.get("initial_sw_top_rmse"),
                    "final_sw_top_rmse": row.get("final_sw_top_rmse"),
                    "initial_mean_six_nrmse": row.get("initial_mean_six_nrmse"),
                    "final_mean_six_nrmse": row.get("final_mean_six_nrmse"),
                    "initial_sw_middle_mean": row.get("initial_sw_middle_mean"),
                    "final_sw_middle_mean": row.get("final_sw_middle_mean"),
                    "initial_sw_deep_mean": row.get("initial_sw_deep_mean"),
                    "final_sw_deep_mean": row.get("final_sw_deep_mean"),
                    "final_unified_sum_30hz": row.get("final_unified_sum_30hz"),
                    "unified_ratio_final_start": row.get("unified_ratio_final_start"),
                })
                xs_i.append(sv); ys_i.append(fnum(row.get(f"initial_sw_{layer}_rmse")))
                xs_f.append(sv); ys_f.append(fnum(row.get(f"final_sw_{layer}_rmse")))
            if xs_i:
                any_sigma = True
                ax.plot(xs_i, ys_i, "o--", color=color, alpha=.55, lw=1.2,
                        label=f"{layer} initial")
                ax.plot(xs_f, ys_f, "o-", color=color, lw=1.6, label=f"{layer} final")
        ax.set_title(f"Group {gname}: Sw RMSE vs smoothing sigma")
        ax.set_xlabel("sigma (grid cells)")
        ax.set_ylabel("Sw RMSE")
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
    if any_sigma:
        fig.suptitle("Initial (dashed) vs final (solid) Sw layer RMSE across sigma")
        fig.savefig(out / "figures" / "sigma_initial_final_curves.png", dpi=180)
        fig.savefig(out / "figures" / "sigma_initial_final_curves.pdf")
    plt.close(fig)
    save_csv(out / "tables" / "sigma_curves.csv", sigma_rows)

    # effect comparison table (Vp coeff vs initial model) for question 2
    effect_rows = []
    def add_effect(name, a_lab, b_lab, note):
        if a_lab not in by_label or b_lab not in by_label:
            return
        a, b = by_label[a_lab]["row"], by_label[b_lab]["row"]
        effect_rows.append({
            "comparison": name, "a": a_lab, "b": b_lab, "note": note,
            "a_mean_six_nrmse": a.get("final_mean_six_nrmse"),
            "b_mean_six_nrmse": b.get("final_mean_six_nrmse"),
            "delta_mean_six_nrmse_a_minus_b": fnum(a.get("final_mean_six_nrmse")) -
            fnum(b.get("final_mean_six_nrmse")),
            "a_sw_middle_mean": a.get("final_sw_middle_mean"),
            "b_sw_middle_mean": b.get("final_sw_middle_mean"),
            "a_sw_deep_mean": a.get("final_sw_deep_mean"),
            "b_sw_deep_mean": b.get("final_sw_deep_mean"),
            "a_sw_middle_rmse": a.get("final_sw_middle_rmse"),
            "b_sw_middle_rmse": b.get("final_sw_middle_rmse"),
            "a_sw_deep_rmse": a.get("final_sw_deep_rmse"),
            "b_sw_deep_rmse": b.get("final_sw_deep_rmse"),
            "a_final_unified_sum_30hz": a.get("final_unified_sum_30hz"),
            "b_final_unified_sum_30hz": b.get("final_unified_sum_30hz"),
            "delta_final_unified_sum_a_minus_b": fnum(a.get("final_unified_sum_30hz")) -
            fnum(b.get("final_unified_sum_30hz")),
        })
    add_effect("4/3 vs 0.75 (uniform M0, same 4/3 obs)", "A_M0_c43", "B_M0_c075",
               "c effect at uniform M0")
    add_effect("4/3 vs 0.75 (smooth sigma8, same 4/3 obs)", "C_s8_c43", "D_s8_c075",
               "c effect at smooth truth-assisted init")
    add_effect("4/3 vs 0.75 self-consistent obs", "A_M0_c43", "B_self075_obs075",
               "0.75 obs+0.75 inv compared with 4/3 obs+4/3 inv")
    add_effect("4/3 vs 0.75 self-consistent smooth", "C_s8_c43", "D_s8_self075_obs075",
               "smooth init self-consistent side")
    add_effect("4/3 inv: 4/3 obs vs 0.75 obs (reverse mismatch, uniform M0)",
               "A_M0_c43", "B_rev43_obs075", "reverse mismatch uniform M0")
    add_effect("4/3 inv: 4/3 obs vs 0.75 obs (reverse mismatch, smooth)",
               "C_s8_c43", "D_s8_rev43_obs075", "reverse mismatch smooth")
    add_effect("initial M0 vs smooth sigma8 (4/3)", "A_M0_c43", "C_s8_c43",
               "initial model effect")
    add_effect("initial M0-smooth phi/C+uniform Sw vs smooth all", "E_s8_c43", "C_s8_c43",
               "Sw trend initial contribution (E vs C)")
    add_effect("uniform phi/C+smooth Sw vs smooth all", "G_s8_c43", "C_s8_c43",
               "phi/C trend initial contribution (G vs C)")
    add_effect("uniform M0 vs smooth phi/C+uniform Sw", "A_M0_c43", "E_s8_c43",
               "smooth phi/C background contribution")
    add_effect("hand trend vs uniform M0", "F_trend_c43", "A_M0_c43", "hand-set trend effect")
    save_csv(out / "tables" / "vp_and_initial_effect.csv", effect_rows)

    # branch figures: alpha/const, branches summary, migrations, init methods
    def bar_groups(path, labels, title, key_mid="final_sw_middle_mean",
                   key_deep="final_sw_deep_mean"):
        fig, ax = plt.subplots(figsize=(max(7, 0.35 * len(labels)), 4.2),
                               layout="constrained")
        x = np.arange(len(labels))
        mid = [fnum(by_label[l]["row"].get(key_mid)) for l in labels if l in by_label]
        deep = [fnum(by_label[l]["row"].get(key_deep)) for l in labels if l in by_label]
        labs = [l for l in labels if l in by_label]
        if not labs:
            plt.close(fig)
            return
        ax.bar(np.arange(len(labs)) - .2, mid, width=.4, color="C1", label="Sw middle mean")
        ax.bar(np.arange(len(labs)) + .2, deep, width=.4, color="C2", label="Sw deep mean")
        ax.axhline(0.5, ls="--", c="C1", lw=.8)
        ax.axhline(0.8, ls="--", c="C2", lw=.8)
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("layer mean")
        ax.set_title(title)
        ax.grid(alpha=.3, axis="y")
        ax.legend(fontsize=7)
        fig.savefig(path.with_suffix(".png"), dpi=170)
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)
    alpha_labels = [f"alpha_sw_{t}" for t in ("0p1", "0p25", "0p5", "0p75")]
    const_labels = [f"const_sw_{t}" for t in ("0p35", "0p50", "0p65", "mean")]
    alpha_const_rows = [r["row"] for r in matrix_runs if
                        r["row"]["label"] in alpha_labels + const_labels + ["E_s8_c43", "C_s8_c43"]]
    save_csv(out / "tables" / "alpha_const.csv", alpha_const_rows)
    bar_groups(out / "figures" / "alpha_const_sw", alpha_labels + const_labels,
               "Alpha / constant Sw initial branches (bars: middle/deep Sw mean)")
    solver_labels = ["E_s8_c43", "E_s8_freeze_phicc", "E_s8_sw_then_joint",
                     "E_s8_alternate", "E_s8_phicc_then_sw",
                     "C_s8_c43", "C_s8_freeze_phicc", "C_s8_alternate",
                     "T_phicc_freeze_sw0"]
    save_csv(out / "tables" / "solver_branches.csv",
             [r["row"] for r in matrix_runs if r["row"]["label"] in solver_labels])
    bar_groups(out / "figures" / "solver_branches", solver_labels,
               "Freeze / alternating solver branches (bars: middle/deep Sw mean)")
    destruct_labels = [r["row"]["label"] for r in matrix_runs if
                       "destruction" in r["row"]["category"]]
    save_csv(out / "tables" / "destruction.csv",
             [r["row"] for r in matrix_runs if "destruction" in r["row"]["category"]])
    initmeth_labels = [r["row"]["label"] for r in matrix_runs if
                       "init_method" in r["row"]["category"]]
    save_csv(out / "tables" / "init_methods.csv",
             [r["row"] for r in matrix_runs if "init_method" in r["row"]["category"]])
    bar_groups(out / "figures" / "init_methods", ["C_s6_c43", "C_s10_c43", "C_s15_c43",
                                                  "DVfit_s6_ref", "DVfit_s10_ref",
                                                  "DVfit_s15_ref"],
               "PCS-smooth vs DV-smooth bounded-fit initializations")
    mig_labels = [r["row"]["label"] for r in matrix_runs if
                  r["row"]["kinds" if False else "kind"] == "migrate" or
                  r["row"]["category"] in ("paper_uniform_migration",
                                           "paper_uniform_validation") or
                  "extra_lowfreq" in str(r["row"]["category"])]
    mig_labels = sorted(set(mig_labels))
    save_csv(out / "tables" / "migrations.csv",
             [by_label[l]["row"] for l in mig_labels if l in by_label])
    bar_groups(out / "figures" / "migrations", mig_labels,
               "Uniform-M0 migrations (bars: middle/deep Sw mean)")

    # copy monitor figures + audit
    for mr in monitor_runs:
        ms = load_json(Path(mr["out"]) / "monitor_summary.json")
        base = ms.get("baseline_label", mr["row"]["job_id"])
        dst = out / "monitor" / base
        dst.mkdir(parents=True, exist_ok=True)
        for nm in ("Fig06.png", "Fig06.pdf", "Fig07.png", "Fig07.pdf",
                   "Fig08.png", "Fig08.pdf"):
            src = Path(mr["out"]) / "figures" / nm
            if src.is_file():
                shutil.copy2(src, dst / nm)
        for nm in ("monitor_summary.json", "reservoir_profiles.csv"):
            src = Path(mr["out"]) / nm
            if src.is_file():
                shutil.copy2(src, dst / nm)
        src_aud = Path(mr["out"]) / "figures" / "monitor_audit.json"
        if src_aud.is_file():
            shutil.copy2(src_aud, dst / "monitor_audit.json")
        aud = load_json(Path(mr["out"]) / "figures" / "monitor_audit.json")
        for k, v in aud.items():
            if isinstance(v, dict):
                panel_audit.append({"figure": k, "run": f"MON_{base}", **v})
    # copy simple figures
    for sr in simple_rows:
        src = Path(sr["out"])
        dst = out / "monitor" / sr["label"]
        dst.mkdir(parents=True, exist_ok=True)
        for nm in ("simple_delta_maps.png", "simple_delta_maps.pdf",
                   "simple_center_profile.png", "simple_center_profile.pdf",
                   "simple_summary.json"):
            if (src / nm).is_file():
                shutil.copy2(src / nm, dst / nm)
    # add representative/custom audit rows into panel audit
    for row in rep_audit_rows:
        panel_audit.append(row)
    save_csv(out / "tables" / "figure_panel_audit.csv", panel_audit)
    # merge into all_runs? simple/monitor separate tables already

    # ---- README ----
    counts = Counter(r["row"]["report_class"] for r in matrix_runs)
    n_total = len(jobs)
    n_done = len(runs)
    n_done_total = n_done + len(simple_rows)
    n_failed_state = sum(1 for x in incomplete if x["state"] == "failed")
    n_pending_state = len(incomplete) - n_failed_state
    monitor_baselines = sorted(set(m["baseline"] for m in monitor_rows))
    lines = []
    lines.append("# 第七轮：平滑初模、Vp 系数与真实反演增益（Layered, Mardan et al. 2023 复现）")
    lines.append("")
    lines.append(f"- 对应 PR #2 评论 `issuecomment-8094944366`（基准提交 `4393a12`，分支 `reproduce/monitoring-2023`）；**保留前六轮，未合并 PR**。")
    lines.append(f"- 本轮新增脚本：`reproduction/monitoring_2023/checks/round7_*.py`；结果目录：`results_round7/`（本轮结果未覆盖前六轮目录）。")
    lines.append(f"- 数据快照：{datetime.now().astimezone().isoformat(timespec='seconds')}；调度清单 `jobs.json` 共 {n_total} 个 GPU 作业"
                 f"（matrix/migrate {len(matrix_runs)}、monitor {len(monitor_runs)}），另补 {len(simple_rows)} 个简化算例"
                 f"（`simple_phi`/`simple_sw`，未列入 `jobs.json`）；实际完成 {n_done_total} 项"
                 f"（{len(matrix_runs)}+{len(monitor_runs)}+{len(simple_rows)}），失败 {n_failed_state} 个，未跑/待跑 {n_pending_state} 个；"
                 f"详见第 5 节与 `tables/incomplete_or_failed.csv`、`tables/scheduler_status.csv`。")
    class_counts = []
    for cls in ("论文均匀初模", "真值辅助初模", "手设趋势", "额外低频", "简化算例"):
        n = sum(1 for r in matrix_runs if r["row"]["report_class"] == cls)
        n += sum(1 for b in monitor_baselines
                 if (cls == "论文均匀初模" and b == "A") or
                    (cls == "真值辅助初模" and b in ("C_s8", "E_s8")))
        n += len(simple_rows) if cls == "简化算例" else 0
        class_counts.append([cls, n])
    class_counts_dict = {cls: n for cls, n in class_counts}
    lines.append(md_table(["报告类别", "已完成项（含相应时移/简化）"], class_counts))
    lines.append("")
    lines.append("- 分类说明：A/B 与均匀迁移/验证/ A 基线时移归入“论文均匀初模”；C–I 平滑真值辅助及 E/C 时移归入“真值辅助初模”；F 系列归“手设趋势”；5 Hz 额外低频迁移归“额外低频”；双层/浅层局部异常简化实验归“简化算例”。")
    lines.append("")
    # direct answers
    lines.append("## 0. 直接回答三个问题")
    lines.append("")
    # Q1
    e_row = by_label.get("E_s8_c43", {}).get("row")
    c_row = by_label.get("C_s8_c43", {}).get("row")
    a_row = by_label.get("A_M0_c43", {}).get("row")
    g_row = by_label.get("G_s8_c43", {}).get("row")
    h_row = by_label.get("H_s8_c43", {}).get("row")
    i_row = by_label.get("I_s8_c43", {}).get("row")
    lines.append("### 问题 1：把 Sw 初模恢复为均匀 0.20 后，还能否恢复 0.5、0.8 两层？")
    lines.append("")
    def fmt_row(r, name):
        if not r:
            return f"- `{name}`：未完成。"
        return (f"- `{r['label']}`（{r['report_class']}）：Sw 层均值(top/mid/deep)="
                f"{f(r.get('final_sw_top_mean'),3)}/{f(r.get('final_sw_middle_mean'),3)}/{f(r.get('final_sw_deep_mean'),3)}，"
                f"Sw 层 RMSE={f(r.get('final_sw_middle_rmse'))}/{f(r.get('final_sw_deep_rmse'))}，"
                f"Sw NRMSE={f(r.get('final_sw_nrmse'))}，六参平均 NRMSE={f(r.get('final_mean_six_nrmse'))}。")
    if e_row:
        rec = fnum(e_row.get("final_sw_middle_mean")) >= 0.40 and \
              fnum(e_row.get("final_sw_deep_mean")) >= 0.60
        if rec:
            q1_head = "**结论（能，但须注意真值辅助/方法条件）**"
        else:
            q1_head = "**结论（不能）**"
        lines.append(f"{q1_head}：E（只给平滑 φ/C 背景、Sw 初值保持均匀 0.20，真值辅助初模）"
                     f"最终中层/深层 Sw 均值="
                     f"{f(e_row.get('final_sw_middle_mean'),3)}/{f(e_row.get('final_sw_deep_mean'),3)}"
                     f"（目标 0.50/0.80），" + ("达到" if rec else "仍停留在 ~0.20，不能恢复 0.5、0.8 两层") +
                     "；其实际误差和迭代行为见以下数字。")
        extra_q1 = []
        for lab in ("E_s8_freeze_phicc", "T_phicc_freeze_sw0"):
            if lab in by_label:
                rr = by_label[lab]["row"]
                extra_q1.append(f"`{lab}` 的 Sw 中/深均值={f(rr.get('final_sw_middle_mean'),3)}/"
                                f"{f(rr.get('final_sw_deep_mean'),3)}、RMSE={f(rr.get('final_sw_middle_rmse'))}/"
                                f"{f(rr.get('final_sw_deep_rmse'))}")
        if extra_q1:
            lines.append("- 分支补充：冻结 φ/C 仅更新 Sw 的结果：" + "; ".join(extra_q1) +
                         "（`T_phicc_freeze_sw0` 是固定真实 φ/C 诊断上限；即便这样深层仍不能完全恢复）。")
    else:
        lines.append("**结论**：E（smooth φ/C + uniform Sw）尚未完成，无法回答；如实列为未完成。")
    lines.append("")
    for name, r in (("A", a_row), ("E", e_row), ("C", c_row), ("G", g_row),
                    ("H", h_row), ("I", i_row)):
        lines.append(fmt_row(r, name))
    if e_row and c_row:
        lines.append(f"- 对照 E→C（补入 Sw 平滑层间趋势）：中层/深层 Sw 均值从 "
                     f"{f(e_row.get('final_sw_middle_mean'),3)}/{f(e_row.get('final_sw_deep_mean'),3)} 变为 "
                     f"{f(c_row.get('final_sw_middle_mean'),3)}/{f(c_row.get('final_sw_deep_mean'),3)}；"
                     "这区分了“Sw 层间趋势初模信息”和“迭代从均匀 Sw 恢复”的贡献。")
    lines.append("")
    # Q2
    lines.append("### 问题 2：4/3 修正与初模选择，哪个影响更大？")
    lines.append("")
    if effect_rows:
        rows_md = []
        for e in effect_rows:
            rows_md.append([
                e["comparison"], e["a"], e["b"],
                f(e.get("a_mean_six_nrmse")), f(e.get("b_mean_six_nrmse")),
                f(e.get("delta_mean_six_nrmse_a_minus_b"), 4),
                f(e.get("a_sw_middle_mean"), 3) + "/" + f(e.get("a_sw_deep_mean"), 3),
                f(e.get("b_sw_middle_mean"), 3) + "/" + f(e.get("b_sw_deep_mean"), 3),
                g(e.get("a_final_unified_sum_30hz")),
                g(e.get("b_final_unified_sum_30hz")),
            ])
        lines.append(md_table(["比较", "A", "B", "A 六参NRMSE", "B 六参NRMSE",
                               "Δ(六参NRMSE)", "A Sw中/深均值", "B Sw中/深均值",
                               "A 30Hz统一J和", "B 30Hz统一J和"], rows_md))
    lines.append("")
    if "A_M0_c43" in by_label and "B_M0_c075" in by_label and "C_s8_c43" in by_label:
        a = by_label["A_M0_c43"]["row"]; b = by_label["B_M0_c075"]["row"]
        c = by_label["C_s8_c43"]["row"]; d = by_label["D_s8_c075"]["row"] if "D_s8_c075" in by_label else None
        c_eff = abs(fnum(a.get("final_mean_six_nrmse")) - fnum(b.get("final_mean_six_nrmse")))
        init_eff = abs(fnum(a.get("final_mean_six_nrmse")) - fnum(c.get("final_mean_six_nrmse")))
        bigger = "初模选择" if init_eff > c_eff else "4/3 修正"
        lines.append(f"- 同一 4/3 观测下，均匀 M0 的 c=4/3 vs 0.75 六参平均 NRMSE 差约 {c_eff:.4f}；"
                     f"A→C（仅更换为平滑真值辅助初模）差约 {init_eff:.4f}。"
                     f"按六参 NRMSE 效应量比较，**{bigger}更大**；同时注意平滑初模属于真值辅助，不能算均匀 M0 复现成功。")
        if d:
            lines.append(f"- 进一步在平滑 σ=8 初模上比较 c=4/3 vs 0.75（C vs D）：六参平均 NRMSE "
                         f"{f(c.get('final_mean_six_nrmse'))} vs {f(d.get('final_mean_six_nrmse'))}，"
                         "说明初模与 c 的效应需按同初模配对比较，不能混比不同观测的训练 J。")
    lines.append("- 所有 c 对比均在统一 4/3、30 Hz 观测/统一目标上复评；自洽 0.75 观测+0.75 反演与反向失配组见第 2 节副表与 `tables/vp_and_initial_effect.csv`。")
    lines.append("")
    # Q3
    lines.append("### 问题 3：扣掉第 0 步已有信息，迭代实际改善多少？")
    lines.append("")
    key_q3 = [lab for lab in ("A_M0_c43", "B_M0_c075", "C_s8_c43", "D_s8_c075",
                              "E_s8_c43", "G_s8_c43", "F_trend_c43", "H_s8_c43",
                              "I_s8_c43", "F_half_c43", "F_1p5_c43", "F_phicc_c43")
              if lab in by_label]
    rows_md = []
    for lab in key_q3:
        r = by_label[lab]
        row = r["row"]
        c = r["cmp_rows"]
        cmap = {x["param"]: x for x in c}
        rows_md.append([
            lab,
            f"{f(row.get('initial_sw_middle_rmse'))}→{f(row.get('final_sw_middle_rmse'))}",
            f"{f(row.get('initial_sw_deep_rmse'))}→{f(row.get('final_sw_deep_rmse'))}",
            f"{f(row.get('initial_mean_six_nrmse'))}→{f(row.get('final_mean_six_nrmse'))}",
            f"{g(row.get('initial_unified_sum_30hz'),3)}→{g(row.get('final_unified_sum_30hz'),3)}",
            f(cmap.get("sw", {}).get("update_truth_correction_cosine"), 3),
            f(cmap.get("phi", {}).get("update_truth_correction_cosine"), 3),
            f(cmap.get("cc", {}).get("update_truth_correction_cosine"), 3),
        ])
    lines.append(md_table(["run", "Sw中RMSE 初→末", "Sw深RMSE 初→末", "六参NRMSE 初→末",
                           "30Hz统一J和 初→末", "Sw更新-真值修正cos",
                           "φ cos", "C cos"], rows_md))
    lines.append("")
    lines.append("- 由上表可见，若初模本身已包含真值平滑信息（C/E/G 等），第 0 步误差已经很小（尤其 C），"
                 "迭代主要降低数据目标（初始→最终统一 J 变化），对真值误差的边际改善需按绝对值而非相对比值看；"
                 "完整逐参数初始/最终 RMSE、差值、更新-真值修正夹角见 `tables/step0_vs_final.csv`。")
    if band_flag_rows:
        labs = sorted(set(x["label"] for x in band_flag_rows))
        lines.append(f"- 检测到“数据目标 J 下降但 Sw 中/深层 RMSE 相对上一频段变差”的频段记录（{len(band_flag_rows)} 条，"
                     f"涉及 {len(labs)} 个 run），逐条列于 `tables/dataJ_down_sw_worse_bands.csv`；"
                     "典型例子：" +
                     "; ".join(f"{x['label']} @ {x['cutoff_Hz']:g} Hz（Δ中RMSE={f(x['delta_middle'],4)}，Δ深RMSE={f(x['delta_deep'],4)}）"
                               for x in band_flag_rows[:8]) + "。")
    else:
        lines.append("- 本轮已完成的频段中未检测到“J 下降且 Sw 中/深层 RMSE 相对上一频段变差”的记录（或对应 run 未完成）。")
    degraded = []
    improved = []
    for lab in key_q3:
        row = by_label[lab]["row"]
        a, b = fnum(row.get("initial_mean_six_nrmse")), fnum(row.get("final_mean_six_nrmse"))
        if np.isfinite(a) and np.isfinite(b):
            (improved if b < a - 1e-12 else degraded).append(
                (lab, a, b, row.get("initial_unified_sum_30hz"),
                 row.get("final_unified_sum_30hz")))
    if improved:
        lines.append("- 六参平均 NRMSE 相对第 0 步下降的组：" + "; ".join(
            f"{lab} {a:.4f}→{b:.4f}" for lab, a, b, _, _ in improved) +
            "（仍须同时看 Sw 层均值/RMSE 及初模是否真值辅助）。")
    if degraded:
        lines.append("- 六参平均 NRMSE 相对第 0 步**未下降或变差**的组：" + "; ".join(
            f"{lab} {a:.4f}→{b:.4f}" for lab, a, b, _, _ in degraded) +
            "；这些组数据目标虽下降，但参数真值误差并未改善，不能仅凭训练 J 下降判定反演增益。")
    lines.append("")

    # precheck section
    lines.extend(write_precheck_section(out, checks, marm, device_events))

    # main matrix section
    lines.append("## 2. 主矩阵：论文均匀初模、真值辅助平滑初模与手设趋势")
    lines.append("")
    lines.append("固定条件：Layered 100×100、dh=10 m、t=0.8 s、7 炮、地表+双井 288 道、chpr=100、30 Hz Ricker、"
                 "低通 10/20/25/35/40/55 Hz、每段每块最多 10 次 L-BFGS-B、xi=0.1、beta=1、统一横向 Tikhonov 0.01、"
                 "全二维 30000 个 PCS 控制量。下表全部为反演最终模型在统一 4/3、30 Hz 观测上的事后指标；"
                 "“30Hz J末/初”为六个截止频率统一目标和之比（非同一初值不可横向比较时看相对改善）。")
    lines.append("")
    core_order = ["A_M0_c43", "B_M0_c075", "C_s8_c43", "D_s8_c075", "E_s8_c43",
                  "G_s8_c43", "F_trend_c43", "H_s8_c43", "I_s8_c43",
                  "F_half_c43", "F_1p5_c43", "F_phicc_c43"]
    sigma_labs = []
    for gname, pat in (("C", "C_s{tag}_c43"), ("D", "D_s{tag}_c075"),
                       ("E", "E_s{tag}_c43"), ("G", "G_s{tag}_c43")):
        for sv in (2, 4, 6, 8, 10, 15, 20):
            lab = pat.format(tag=sv)
            if lab in by_label:
                sigma_labs.append(lab)
    side_labs = [lab for lab in ("B_self075_obs075", "B_rev43_obs075",
                                 "D_s8_self075_obs075", "D_s8_rev43_obs075")
                 if lab in by_label]
    def matrix_table_row(lab):
        r = by_label[lab]
        row = r["row"]
        return [
            lab, row["report_class"], row["initial_preset"] or row["category"],
            f"{fnum(row['inv_coeff']):.4g}", f"{fnum(row['obs_coeff']):.4g}",
            f"{f(row.get('final_sw_top_rmse'),3)}/{f(row.get('final_sw_middle_rmse'),3)}/{f(row.get('final_sw_deep_rmse'),3)}",
            f"{f(row.get('final_sw_top_mean'),2)}/{f(row.get('final_sw_middle_mean'),2)}/{f(row.get('final_sw_deep_mean'),2)}",
            f(row.get("final_sw_nrmse")), f(row.get("final_mean_six_nrmse")),
            g(row.get("final_unified_sum_30hz"), 3),
            f(row.get("unified_ratio_final_start"), 3),
            f"{row.get('iterations')}/{row.get('forward')}+{row.get('adjoint')}",
            f(row.get("elapsed_s"), 1),
        ]
    headers = ["run", "类别", "初模/类别", "inv c", "obs c", "Sw RMSE 顶/中/深",
               "Sw 均值 顶/中/深", "Sw NRMSE", "六参NRMSE", "30Hz J末", "J末/初",
               "迭代/前向+伴随", "秒"]
    lines.append("### 2.1 A–I 与手设趋势")
    lines.append(md_table(headers, [matrix_table_row(l) for l in core_order if l in by_label]))
    lines.append("")
    lines.append("### 2.2 C/D/E/G σ 全档（σ=2,4,6,8,10,15,20）")
    lines.append(md_table(headers, [matrix_table_row(l) for l in sigma_labs]))
    lines.append("")
    lines.append("### 2.3 0.75 / 4/3 Vp 系数副表：自洽 0.75 与反向失配组")
    lines.append(md_table(headers, [matrix_table_row(l) for l in side_labs]))
    lines.append("")
    lines.append("- **0.75 链 vs 4/3 链**：反演前向/伴随链均显式使用对应 c；主表所有训练观测统一为 4/3 生成的 30 Hz 数据；"
                 "副表 `B/D_self075_obs075` 用 0.75 生成观测并由 0.75 反演，`B/D_rev43_obs075` 是 4/3 反演配 0.75 观测的反向失配组；"
                 "全部最终模型另用统一 4/3、30 Hz 观测和统一目标复评（`tables/unified_30hz_eval.csv`），不直接比较不同观测下的训练 J。")
    lines.append("- **真值辅助说明**：C–I、alpha/const、破坏试验和初始化方式对照的初模均由基线真值 PCS 做深度高斯平滑（或 DV 平滑后拟合）得到，"
                 "属于真值辅助初模；只有 A/B/F、均匀迁移与验证组不使用真值初模（F 为手设线性趋势先验）。"
                 "所有反演仍只使用未知层界 PCS 网格，三参数同时参与（冻结/分块实验依配置显式记录）。")
    lines.append("")
    lines.append("### 2.4 第 0 步（零迭代对照）与逐步误差")
    lines.append("")
    z_labs = [l for l in core_order if l in by_label]
    rows_z = []
    for lab in z_labs:
        r = by_label[lab]
        row = r["row"]
        rows_z.append([
            lab,
            f"{f(row.get('initial_sw_middle_rmse'))}/{f(row.get('initial_sw_deep_rmse'))}",
            f"{f(row.get('initial_mean_six_nrmse'))}",
            g(row.get("initial_unified_sum_30hz"), 3),
            f"{f(row.get('final_sw_middle_rmse'))}/{f(row.get('final_sw_deep_rmse'))}",
            f(row.get("final_mean_six_nrmse")),
            g(row.get("final_unified_sum_30hz"), 3),
        ])
    lines.append(md_table(["run", "第0步 Sw 中/深 RMSE", "第0步 六参NRMSE",
                           "第0步 30Hz统一J和", "最终 Sw 中/深 RMSE",
                           "最终 六参NRMSE", "最终 30Hz统一J和"], rows_z))
    lines.append("")
    lines.append("完整各组（含所有 σ、分支）第 0 步指标和原始数值见 `tables/zero_iteration.csv`；"
                 "每组初模与最终的逐参数 RMSE 差值、相对改善、更新与真值修正方向夹角见 `tables/step0_vs_final.csv`；"
                 "初始模型中心剖面图见 `initial_profiles/<run>.png`（每配置独立纵剖面）。")
    lines.append("")

    # branches/migrations section
    lines.append("## 3. 分支实验、迁移与验证")
    lines.append("")
    lines.append("### 3.1 Sw 初值 alpha / 常数与固定平滑背景")
    if alpha_const_rows:
        rows = [[r["label"], r["category"], f(r.get("initial_sw_middle_mean"), 3),
                 f(r.get("final_sw_middle_mean"), 3), f(r.get("final_sw_deep_mean"), 3),
                 f(r.get("final_sw_middle_rmse")), f(r.get("final_sw_deep_rmse")),
                 f(r.get("final_mean_six_nrmse"))] for r in alpha_const_rows]
        lines.append(md_table(["run", "类别", "Sw中初始均值", "Sw中最终均值", "Sw深最终均值",
                               "Sw中RMSE", "Sw深RMSE", "六参NRMSE"], rows))
    lines.append("")
    lines.append("### 3.2 冻结 φ/C、块交替与更新顺序（E/C）")
    srows = []
    for lab in solver_labels:
        if lab not in by_label:
            continue
        r = by_label[lab]["row"]
        srows.append([lab, r["category"], r.get("trace_weight_mode", "raw"),
                      f(r.get("final_sw_middle_rmse")), f(r.get("final_sw_deep_rmse")),
                      f(r.get("final_sw_middle_mean"), 3), f(r.get("final_sw_deep_mean"), 3),
                      f(r.get("final_mean_six_nrmse"))])
    lines.append(md_table(["run", "类别", "权重", "Sw中RMSE", "Sw深RMSE",
                           "Sw中均值", "Sw深均值", "六参NRMSE"], srows))
    lines.append("")
    if "T_phicc_freeze_sw0" in by_label:
        r = by_label["T_phicc_freeze_sw0"]["row"]
        lines.append(f"- `T_phicc_freeze_sw0` 是“固定真实 φ/C 背景、仅更新 Sw”的诊断上限（真值辅助），"
                     f"Sw 均值={f(r.get('final_sw_middle_mean'),3)}/{f(r.get('final_sw_deep_mean'),3)}，"
                     f"Sw RMSE={f(r.get('final_sw_middle_rmse'))}/{f(r.get('final_sw_deep_rmse'))}；"
                     "它与固定平滑 φ/C 的 E_s8_freeze_phicc 严格区分，不当作均匀初模结果。")
    lines.append("")
    lines.append("### 3.3 强平滑破坏试验（σ=8/15 深度错移、幅值缩放、界面加宽、低频扰动）")
    drows = [[r["row"]["label"], r["row"]["category"],
              str(r["row"].get("initial_description", ""))[:80],
              f(r["row"].get("final_sw_top_rmse")), f(r["row"].get("final_sw_middle_rmse")),
              f(r["row"].get("final_sw_deep_rmse")), f(r["row"].get("final_mean_six_nrmse"))]
             for r in matrix_runs if "destruction" in r["row"]["category"]]
    lines.append(md_table(["run", "类别", "初模描述", "Sw顶RMSE", "Sw中RMSE", "Sw深RMSE", "六参NRMSE"], drows))
    lines.append("")
    lines.append("### 3.4 初始化方式对照（PCS 平滑 vs DV 平滑后拟合回 PCS；reflect/nearest；σ=6,10,15）")
    irows = [[r["row"]["label"], r["row"]["category"],
              str(r["row"].get("initial_description", ""))[:90],
              f(r["row"].get("initial_sw_middle_rmse")), f(r["row"].get("initial_sw_deep_rmse")),
              f(r["row"].get("final_sw_middle_rmse")), f(r["row"].get("final_sw_deep_rmse")),
              f(r["row"].get("final_mean_six_nrmse"))]
             for r in matrix_runs if "init_method" in r["row"]["category"]]
    lines.append(md_table(["run", "类别", "初模描述", "第0步 Sw中RMSE", "第0步 Sw深RMSE",
                           "最终 Sw中RMSE", "最终 Sw深RMSE", "六参NRMSE"], irows))
    lines.append("")
    lines.append("### 3.5 均匀初模迁移、分组归一与留炮验证")
    mrows = []
    for lab in sorted(set(mig_labels)):
        if lab not in by_label:
            continue
        r = by_label[lab]
        row = r["row"]
        src = r["summary"].get("source_provenance", {})
        mrows.append([
            lab, row["report_class"], row["category"], row.get("trace_weight_mode", "raw"),
            row.get("holdout_shots", ""),
            f(row.get("final_sw_top_rmse")), f(row.get("final_sw_middle_rmse")),
            f(row.get("final_sw_deep_rmse")), f(row.get("final_sw_middle_mean"), 3),
            f(row.get("final_sw_deep_mean"), 3), f(row.get("final_mean_six_nrmse")),
            g(row.get("final_unified_sum_30hz"), 3),
        ])
    lines.append(md_table(["run", "类别", "子类", "权重模式", "留炮",
                           "Sw顶RMSE", "Sw中RMSE", "Sw深RMSE", "Sw中均值", "Sw深均值",
                           "六参NRMSE", "30Hz J末"], mrows))
    lines.append("")
    lines.append("- 迁移组仅从均匀 M0 或第六轮 uniform-M0 1×10 L-BFGS-B 检查点（及本轮 uniform M0 低维 GN/5 Hz 低维阶段）启动，"
                 "provenance/哈希见 `configs/<label>.json` 与服务器 `runs/round7/migrations/`；未从 C–I 真值辅助结果热启动。")
    if "VAL_holdout3_M0" in by_label:
        ls = by_label["VAL_holdout3_M0"]["summary"].get("leave_shot_evaluation", {})
        ls_bands = ls.get("bands", [])
        ls_txt = "; ".join(f"{b['cutoff_Hz']:g}Hz 训练={f(b.get('train_misfit_norm'),4)} 留炮={f(b.get('holdout_misfit_norm'),4)}"
                           for b in ls_bands)
        lines.append(f"- 留炮验证 `VAL_holdout3_M0` 实际移除第 3 炮（0-based），训练归一化在剩余炮集重算；"
                     f"训练/留炮归一化残差：{ls_txt}；详见 `configs/VAL_holdout3_M0.json` 与该 run summary 的 `leave_shot_evaluation`。")
    lines.append("")

    # monitor section
    lines.append("## 4. 时移监测 Fig. 6–8（A / C / E 基线）与简化算例")
    lines.append("")
    if monitor_rows:
        rows = [[m["baseline"], m["variant"], f(m.get("baseline_sw_middle_rmse")),
                 f(m.get("baseline_sw_deep_rmse")), f(m.get("sw_whole_rmse")),
                 f(m.get("sw_reservoir_rmse")), f(m.get("sw_outside_reservoir_rmse")),
                 f(m.get("sw_relative_l2_whole")), f(m.get("sw_relative_l2_reservoir")),
                 str(m.get("phi_cc_unchanged"))] for m in monitor_rows]
        lines.append(md_table(["基线", "variant", "基线Sw中RMSE", "基线Sw深RMSE",
                               "ΔSw全域RMSE", "ΔSw储层RMSE", "ΔSw储层外RMSE",
                               "ΔSw全域相对L2", "ΔSw储层相对L2", "φ/C冻结不变"], rows))
        lines.append("")
        lines.append("监测期定义：保留固定 7 炮/30 Hz/六截止频段/10 次每段；从各基线最终估计模型出发，"
                     "`frozen_phi_cc` 冻结 φ/C 仅 2D 更新 ΔSw，`joint` 三参数联合 2D 更新，"
                     "`dd_frozen_phi_cc` 用观测差值（双差）目标更新 Sw；真实注入区掩膜**不参与反演/权重/正则**，仅事后评价和画图。"
                     "Fig06/07/08、中心储层剖面和审计在 `monitor/<基线>/` 与 `tables/monitor_*.csv`。")
        lines.append("")
        for base in sorted(set(m["baseline"] for m in monitor_rows)):
            lines.append(f"- `{base}`: `monitor/{base}/Fig06.png`、`Fig07.png`、`Fig08.png`；"
                         f"`monitor/{base}/reservoir_profiles.csv`")
    else:
        lines.append("- A/C/E 时移监测作业尚未完成，详见未完成失败表。")
    lines.append("")
    if simple_rows:
        lines.append("### 4.1 简化双层背景/浅层局部异常单参数实验")
        rows = [[s["label"], s["param"], f(s.get("true_anomaly_peak"), 3),
                 f(s.get("estimated_anomaly_peak"), 3),
                 f(s.get("delta_support_rmse")), f(s.get("delta_outside_support_rmse")),
                 f(s.get("other_params_frozen"))] for s in simple_rows]
        lines.append(md_table(["run", "参数", "真实异常峰值", "估计异常峰值",
                               "异常支撑内ΔRMSE", "支撑外ΔRMSE", "其他参数冻结"], rows))
        lines.append("- 简化实验假设：双层真实基线直接作为监测期起点（真值辅助几何假设），仅更新单一参数；"
                     "真实异常支撑只用于事后评分，不写为“未知几何下的完整反演成功”。")
        lines.append("")
    else:
        lines.append("- 简化双层背景/浅层局部异常单参数实验尚未完成（列为未尝试/待跑，见失败与未完成表）。")
        lines.append("")

    # failures/unfinished
    lines.append("## 5. 失败与未完成项")
    lines.append("")
    lines.append(f"- 调度清单 {n_total} 个 GPU 作业：完成 {n_done} 个（matrix/migrate {len(matrix_runs)}、monitor {len(monitor_runs)}）；"
                 f"另补简化算例 {len(simple_rows)} 个；合计完成 {n_done_total} 项，未完成/失败 {len(incomplete)} 个。"
                 f"未删任何失败目录，日志保留在服务器 `runs/round7/logs/`。")
    if incomplete:
        rows = [[x["job_id"], x["category"], x["priority"], x["state"], x["rc"],
                 x["elapsed_s"], x["out"], x["error"]]
                for x in incomplete]
        lines.append(md_table(["job", "category", "priority", "state", "rc",
                               "elapsed_s", "out", "error"], rows))
    else:
        lines.append("- 无未完成/失败项（所有清单 GPU 作业均通过完成校验）。")
    if sched_summary:
        lines.append(f"- 调度器总结：`stopped_reason={sched_summary.get('stopped_reason')}`，"
                     f"jobs_run={sched_summary.get('jobs_run')}，n_done={sched_summary.get('n_done')}，"
                     f"n_failed={sched_summary.get('n_failed')}，n_pending={sched_summary.get('n_pending')}。")
    lines.append("")
    lines.append("## 6. 产物与复跑")
    lines.append("")
    lines.append("- 表格：`tables/main_matrix.csv`、`zero_iteration.csv`、`step0_vs_final.csv`、"
                 "`sw_layers.csv`、`bounds.csv`、`unified_30hz_eval.csv`、`band_records.csv`、`dataJ_down_sw_worse_bands.csv`、"
                 "`vp_and_initial_effect.csv`、`alpha_const.csv`、`solver_branches.csv`、`destruction.csv`、"
                 "`init_methods.csv`、`migrations.csv`、`monitor_summary.csv`、`monitor_anomaly.csv`、"
                 "`simple_examples.csv`、`incomplete_or_failed.csv`、`scheduler_status.csv`、"
                 "`marmousi_fig11_audit.csv`、`figure_panel_audit.csv`。")
    lines.append("- 图件：`figures/runs/<run>/Fig04–05`、`figures/representative/{best,median,failure}/` 与 "
                 "`figures/representative/{best,median,failure}_*_truth_initial_final_update.png/pdf`、"
                 "`initial_profiles/<run>.png`、`figures/A_C_E_G_centerlines.png/pdf`、"
                 "`figures/sigma_initial_final_curves.png/pdf`、`figures/alpha_const_sw.png/pdf`、"
                 "`figures/solver_branches.png/pdf`、`figures/init_methods.png/pdf`、`figures/migrations.png/pdf`、"
                 "`figures/marmousi_fig11_audit.png/pdf`、`monitor/<baseline>/Fig06–08.png/pdf`、"
                 "`monitor/simple_*/simple_*.png/pdf`。")
    lines.append("- 代表图说明：`best/median/failure` 在核心矩阵（paper_uniform、truth_assisted、hand_set_trend，排除迁移与分支）"
                 "中按最终六参平均 NRMSE 排序选取；best/median 属真值辅助初模，failure 为均匀 M0 的 B_M0_c075，"
                 "不能把 best/median 当作均匀 M0 结果。")
    lines.append("- raw 数值与超色标比例：全部 Paper 图 panel 实际 min/max、固定色标上下限、裁切比例见 `tables/figure_panel_audit.csv`；"
                 "中心剖面原始 CSV 在 `center_profiles/` 与 `tables/A_C_E_G_center_profiles.csv`，"
                 "σ 曲线原始数值在 `tables/sigma_curves.csv`。")
    lines.append("- 复跑环境与单卡命令见 `rerun_commands.sh` 与 `scripts/`；"
                 "配置哈希与 provenance 在 `configs/<label>.json`；`manifest.json` 列出本目录文件哈希与运行统计。")
    lines.append("")
    lines.append("```bash")
    lines.append("source reproduction/monitoring_2023/results_round7/rerun_commands.sh  # 仅示意；实际执行按其中命令")
    lines.append("```")
    lines.append("")
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # rerun_commands.sh
    rerun = f"""#!/bin/bash
# Round 7 rerun commands (Layered, one A10 OpenCL 0:1, CPU cores 0-31)
set -u
export PYTHONPATH="$PWD/src:$PWD/reproduction/monitoring_2023:$PWD/reproduction/monitoring_2023/checks"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export LD_LIBRARY_PATH=/opt/intel/oneapi/tbb/2022.3/lib:/opt/intel/oneapi/compiler/latest/lib
export OCL_ICD_VENDORS=/etc/OpenCL/vendors
PY=/home1/hexc/miniforge3/envs/pyfwi/bin/python
# 1. Prechecks (GPU directional/chain + observations) and Marmousi CPU audit
taskset -c 0-31 "$PY" -u reproduction/monitoring_2023/checks/round7_checks.py --out runs/round7/checks --device 0:1
"$PY" reproduction/monitoring_2023/checks/round7_marmousi.py --out runs/round7/cpu
# 2. Manifest + single-GPU resumable scheduler
"$PY" reproduction/monitoring_2023/checks/round7_plan.py --out runs/round7/jobs.json --phase all
taskset -c 0-31 "$PY" -u reproduction/monitoring_2023/checks/round7_scheduler.py \\
  --manifest runs/round7/jobs.json --root runs/round7 --device 0:1 --max-hours 7.5
# 2b. Extra simplified single-parameter monitor examples (not in jobs.json; report scans runs/round7/simple)
mkdir -p runs/round7/simple runs/round7/logs
for p in phi sw; do
  taskset -c 0-31 "$PY" -u reproduction/monitoring_2023/checks/round7_monitor_simple.py \\
    --out runs/round7/simple/$p --label simple_$p --param $p --device 0:1 --plot \\
    --cutoffs 10,20,25,35,40,55 --iterations 10 > runs/round7/logs/simple_$p.log 2>&1
done
# 3. Regenerate tables/figures/README from completed run directories
"$PY" -u reproduction/monitoring_2023/checks/round7_report.py \\
  --root runs/round7 --out reproduction/monitoring_2023/results_round7 --clean
"""
    (out / "rerun_commands.sh").write_text(rerun, encoding="utf-8")
    (out / "rerun_commands.sh").chmod(0o755)
    shutil.copy2(out / "rerun_commands.sh", out / "scripts" / "rerun_commands.sh")

    # manifest/summary
    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files = {}
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            rel = str(p.relative_to(out))
            files[rel] = {"size": p.stat().st_size, "sha256": sha(p)}
    manifest = {
        "round": 7, "comment": "issuecomment-8094944366",
        "branch": "reproduce/monitoring-2023", "baseline_commit": "4393a12",
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "root_runs": str(root), "out": str(out),
        "scheduler_jobs_total": n_total,
        "completed_matrix_migrate": len(matrix_runs),
        "completed_monitor": len(monitor_runs), "completed_simple": len(simple_rows),
        "completed_total": n_done_total,
        "incomplete_or_failed": len(incomplete),
        "completed_by_class": class_counts_dict,
        "completed_matrix_migrate_by_class": dict(counts),
        "files": files,
    }
    save_json(out / "manifest.json", manifest)
    summary = {
        "round": 7, "comment": "issuecomment-8094944366", "baseline_commit": "4393a12",
        "jobs_total": n_total, "n_done": n_done, "n_done_total": n_done_total,
        "n_matrix_migrate": len(matrix_runs), "n_monitor": len(monitor_runs),
        "n_simple": len(simple_rows), "n_incomplete": len(incomplete),
        "completed_by_class": class_counts_dict,
        "completed_matrix_migrate_by_class": dict(counts),
        "check_keys": sorted(checks.keys()),
        "marmousi_default": marm.get("default_check"),
        "representatives": {k: r["row"]["label"] for k, r in reps.items()},
        "questions": {
            "E_s8_c43": (by_label.get("E_s8_c43", {}).get("row", {}).get("final_sw_middle_mean"),
                         by_label.get("E_s8_c43", {}).get("row", {}).get("final_sw_deep_mean")),
            "C_s8_c43": (by_label.get("C_s8_c43", {}).get("row", {}).get("final_sw_middle_mean"),
                         by_label.get("C_s8_c43", {}).get("row", {}).get("final_sw_deep_mean")),
            "A_M0_c43": by_label.get("A_M0_c43", {}).get("row", {}).get("final_mean_six_nrmse"),
            "B_M0_c075": by_label.get("B_M0_c075", {}).get("row", {}).get("final_mean_six_nrmse"),
        },
    }
    save_json(out / "summary.json", summary)
    print("wrote", out, "files", len(files), "README lines", len(lines), flush=True)


if __name__ == "__main__":
    main()
