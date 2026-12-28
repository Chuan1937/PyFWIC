#!/usr/bin/env python3
"""Aggregate Round 6 A/B controls, night queue, new methods and combinations.

Writes results_round6/night/: summary tables, failures, methods status,
paper-style Fig. 4/5 same-colour-scale panels and centre profiles, configs,
rerun commands and README.  Truth is used for post-hoc metrics only.
"""
import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(REPO / "src"), str(MON), str(HERE)]

from case import DV_KEYS, PCS_KEYS, PCS_LIMITS, layered_models, pcs_to_dv, save_json  # noqa: E402
from round6_core import DEPTH_SLICE, model_metrics, rms  # noqa: E402

METHODS32 = [
    (1, "小规模雅可比诊断", True), (2, "参数块消元(Schur)", True),
    (3, "截断SVD", False), (4, "自适应LM", False),
    (5, "近似Hessian对角缩放", False), (6, "逐控制点3x3块预条件", False),
    (7, "Broyden更新J", False), (8, "多方向子空间搜索", False),
    (9, "地表/双井分组能量归一", True), (10, "偏移距递进", False),
    (11, "随到时移动平滑窗", False), (12, "晚时增益", False),
    (13, "逐炮逐道归一互相关", False), (14, "伪Huber/Student-t", False),
    (15, "频谱白化", False), (16, "复频谱相位到复振幅", False),
    (17, "自适应深度分块", True), (18, "共享界面+层内参数", False),
    (19, "背景剖面+横向残差", False), (20, "横向低阶余弦基", False),
    (21, "多尺度Haar细节", False), (22, "分参数分辨率", False),
    (23, "差分稀疏/二阶趋势滤波", True), (24, "岩石物理局部敏感方向", False),
    (25, "阻抗参数化", False), (26, "模型尺度递进", False),
    (27, "交替块优化", True), (28, "有限多起点", False),
    (29, "非单调频率回访", False), (30, "波形能量累积分布差", False),
    (31, "多尺度时间移位容忍目标", False), (32, "独立复核", False),
]


def load_json(path, default=None):
    p = Path(path)
    if not p.is_file():
        return {} if default is None else default
    return json.loads(p.read_text(encoding="utf-8"))


def load_final_model(run_dir):
    p = Path(run_dir) / "pcs_baseline" / "final.npz"
    if not p.is_file():
        return None
    with np.load(p) as z:
        if not all(f"bl_{k}" in z.files for k in PCS_KEYS):
            return None
        return {k: np.asarray(z[f"bl_{k}"], dtype=np.float64) for k in PCS_KEYS}


_PCS_LIST, _DV_LIST, _INIT = layered_models()
TRUTH_PCS = {k: np.asarray(_PCS_LIST[0][k], dtype=np.float64) for k in PCS_KEYS}
TRUTH_DV = pcs_to_dv(TRUTH_PCS)


def compute_metrics(model):
    dv = pcs_to_dv(model)
    out = {}
    for k in PCS_KEYS:
        a, t = np.asarray(model[k], float), np.asarray(TRUTH_PCS[k], float)
        err = a - t
        layers = {}
        for ln, sl in DEPTH_SLICE.items():
            layers[ln] = {"mean": float(a[sl].mean()), "std": float(a[sl].std()),
                          "rmse": float(rms(err[sl])),
                          "truth_mean": float(t[sl].mean()), "truth_std": float(t[sl].std())}
        out[k] = {"rmse": float(rms(err)),
                  "nrmse": float(rms(err) / np.ptp(t)) if np.ptp(t) > 0 else 0.0,
                  "layers": layers,
                  "center_rmse": float(rms(err[:, 50])),
                  "center_mean_abs": float(np.mean(np.abs(err[:, 50])))}
    for k in DV_KEYS:
        a, t = np.asarray(dv[k], float), np.asarray(TRUTH_DV[k], float)
        out[k] = {"rmse": float(rms(a - t)),
                  "nrmse": float(rms(a - t) / np.ptp(t)) if np.ptp(t) > 0 else 0.0}
    touch = []
    for i, k in enumerate(PCS_KEYS):
        lo, hi = PCS_LIMITS[i]
        a = np.asarray(model[k], float)
        touch.append(float(np.mean((a <= lo + 1e-6) | (a >= hi - 1e-6))))
    out["_summary"] = {
        "sw_top_mean": out["sw"]["layers"]["top"]["mean"],
        "sw_top_std": out["sw"]["layers"]["top"]["std"],
        "sw_top_rmse": out["sw"]["layers"]["top"]["rmse"],
        "sw_middle_mean": out["sw"]["layers"]["middle"]["mean"],
        "sw_middle_std": out["sw"]["layers"]["middle"]["std"],
        "sw_middle_rmse": out["sw"]["layers"]["middle"]["rmse"],
        "sw_deep_mean": out["sw"]["layers"]["deep"]["mean"],
        "sw_deep_std": out["sw"]["layers"]["deep"]["std"],
        "sw_deep_rmse": out["sw"]["layers"]["deep"]["rmse"],
        "sw_rmse": out["sw"]["rmse"], "sw_nrmse": out["sw"]["nrmse"],
        "nrmse_phi": out["phi"]["nrmse"], "nrmse_cc": out["cc"]["nrmse"],
        "nrmse_sw": out["sw"]["nrmse"], "nrmse_vp": out["vp"]["nrmse"],
        "nrmse_vs": out["vs"]["nrmse"], "nrmse_rho": out["rho"]["nrmse"],
        "rmse_phi": out["phi"]["rmse"], "rmse_cc": out["cc"]["rmse"],
        "rmse_sw": out["sw"]["rmse"], "rmse_vp": out["vp"]["rmse"],
        "rmse_vs": out["vs"]["rmse"], "rmse_rho": out["rho"]["rmse"],
        "mean_six_nrmse": float(np.mean([out[k]["nrmse"] for k in
                                         ("phi", "cc", "sw", "vp", "vs", "rho")])),
        "bounds_touch_max": float(max(touch)),
        "bounds_touch_phi": touch[0], "bounds_touch_cc": touch[1],
        "bounds_touch_sw": touch[2],
        "sw_center_mean_abs": out["sw"]["center_mean_abs"],
        "sw_center_rmse": out["sw"]["center_rmse"],
    }
    return out


def stage_counts_from_outputs(run_dir, config, summary):
    """Extract objective/iteration/forward/adjoint counts from method outputs."""
    method = config.get("method") or config.get("combo")
    if method is None and "warm_release" in str(run_dir):
        method = "warm_release_2d"
    info = {"forward": None, "adjoint": None, "iterations": None,
            "objective_initial": None, "objective_final": None,
            "common_raw_objective": None, "n_bands": None, "statuses": []}
    if not method and isinstance(summary.get("bands"), list):
        bands = summary["bands"]
        info["n_bands"] = len(bands)
        fw = ad = it = 0
        for b in bands:
            fw += int(b.get("forward", 0) or 0)
            ad += int(b.get("adjoint", 0) or 0)
            it += int(b.get("iterations", 0) or 0)
            st = b.get("status")
            if st is not None:
                info["statuses"].append(st)
        info.update(forward=fw, adjoint=ad, iterations=it)
        if bands:
            info["objective_initial"] = bands[0].get("objective_initial")
            info["objective_final"] = bands[-1].get("objective_final")
        return info
    if method == "m01":
        d = load_json(run_dir / "method_diagnostics.json")
        states = d.get("states", [])
        if states:
            info["objective_initial"] = states[0].get("objective")
            info["objective_final"] = states[-1].get("objective")
            info["forward"] = states[-1].get("forward")
            info["adjoint"] = states[-1].get("adjoint")
            info["iterations"] = sum(1 for s in states if s.get("update_accepted"))
    elif method == "m02":
        d = load_json(run_dir / "schur_summary.json")
        hist = d.get("history", [])
        info.update(forward=d.get("forward"), adjoint=d.get("adjoint"),
                    iterations=len([h for h in hist if h.get("accepted")]))
        if hist:
            info["objective_initial"] = hist[0].get("objective")
            info["objective_final"] = hist[-1].get("accepted_objective",
                                                    hist[-1].get("objective"))
    elif method == "m09":
        d = load_json(run_dir / "m09_summary.json")
        stages = d.get("stages", [])
        info.update(forward=sum(s.get("forward", 0) for s in stages),
                    adjoint=sum(s.get("adjoint", 0) for s in stages),
                    iterations=sum(s.get("iterations", 0) for s in stages),
                    common_raw_objective=d.get("common_raw_objective"))
        if stages:
            h = stages[-1].get("history", [])
            if h:
                info["objective_final"] = h[-1].get("objective")
            info["objective_initial"] = stages[0].get("history", [{}])[0].get("objective")
        info["objective_final"] = info["objective_final"] or d.get("common_raw_objective")
    elif method in ("m14", "m15"):
        d = load_json(run_dir / f"{method}_summary.json")
        rows = d.get("rows", {})
        var = config.get("variant")
        row = rows.get({"raw": "raw", "huber": "huber", "global": "global", "shot": "shot"}.get(var, var))
        if row is None and rows:
            row = next(iter(rows.values()))
        if row:
            info.update(forward=row.get("forward"), adjoint=row.get("adjoint"),
                        iterations=row.get("iterations"),
                        objective_initial=row.get("objective_initial"),
                        objective_final=row.get("objective_final"))
    elif method == "m32":
        d = load_json(run_dir / "m32_summary.json")
        info.update(forward=d.get("forward"), adjoint=d.get("adjoint"),
                    iterations=d.get("iterations"),
                    objective_initial=d.get("objective_initial"),
                    objective_final=d.get("raw_all_shot_objective"))
    elif method == "m17":
        d = load_json(run_dir / "stage_summary.json")
        stages = d.get("stages", [])
        info.update(forward=sum(s.get("forward", 0) for s in stages),
                    adjoint=sum(s.get("adjoint", 0) for s in stages),
                    iterations=sum(int(s.get("iterations", 0) or 0) for s in stages))
        if stages:
            info["objective_initial"] = stages[0].get("objective_initial")
            info["objective_final"] = stages[-1].get("objective_final")
    elif method == "m23":
        d = load_json(run_dir / "m23_summary.json")
        stages = d.get("stages", [])
        fw = ad = it = 0
        last_obj = None
        first_obj = None
        for s in stages:
            if "outer_rows" in s:
                rows = s["outer_rows"]
                fw += sum(int(r.get("forward", 0) or 0) for r in rows)
                ad += sum(int(r.get("adjoint", 0) or 0) for r in rows)
                it += sum(int(r.get("inner_iterations", 0) or 0) for r in rows)
                if rows:
                    last_obj = (rows[-1].get("data_loss") or 0.0) + (rows[-1].get("l1_penalty") or 0.0)
                    if first_obj is None:
                        first_obj = (rows[0].get("data_loss") or 0.0) + (rows[0].get("l1_penalty") or 0.0)
            else:
                fw += int(s.get("forward", 0) or 0)
                ad += int(s.get("adjoint", 0) or 0)
                it += int(s.get("iterations", 0) or 0)
                if first_obj is None:
                    first_obj = s.get("objective_initial")
                last_obj = s.get("objective_final")
        info.update(forward=fw, adjoint=ad, iterations=it,
                    objective_initial=first_obj, objective_final=last_obj)
    elif method == "m27":
        d = load_json(run_dir / "m27_summary.json")
        stages = d.get("stages", [])
        info.update(forward=sum(s.get("forward", 0) for s in stages),
                    adjoint=sum(s.get("adjoint", 0) for s in stages),
                    iterations=sum(s.get("iterations_nit", 0) for s in stages))
        if stages:
            info["objective_initial"] = stages[0].get("objective_initial")
            info["objective_final"] = stages[-1].get("objective_final")
    elif method == "m28":
        d = load_json(run_dir / "m28_summary.json")
        starts = d.get("starts", [])
        if starts:
            info.update(iterations=len(starts) * int(config.get("iterations", 4)),
                        objective_initial=min(x["objective"] for x in starts),
                        objective_final=min(x["objective"] for x in starts))
    elif method == "m29":
        d = load_json(run_dir / "m29_summary.json")
        stages = d.get("stages", [])
        info.update(forward=sum(s.get("forward", 0) for s in stages),
                    adjoint=sum(s.get("adjoint", 0) for s in stages),
                    iterations=sum(s.get("iterations", 0) for s in stages))
        if stages:
            info["objective_initial"] = stages[0].get("objective_initial")
            info["objective_final"] = stages[-1].get("objective_final")
    elif method in ("combo1", "combo2", "warm_release_2d"):
        if method == "warm_release_2d":
            d = load_json(run_dir / "warm_release_summary.json")
        else:
            d = load_json(run_dir / "combo_summary.json")
        if method == "warm_release_2d":
            stages = d.get("stages", [])
            info.update(forward=sum(s.get("forward", 0) for s in stages),
                        adjoint=sum(s.get("adjoint", 0) for s in stages),
                        iterations=sum(s.get("iterations", 0) for s in stages))
            if stages:
                info["objective_initial"] = stages[0].get("objective_initial")
                info["objective_final"] = stages[-1].get("objective_final")
            return info
        stages = d.get("stages", [])
        fw = ad = it = 0
        for s in stages:
            if "substages" in s:
                for sub in s["substages"]:
                    fw += int(sub.get("forward", 0) or 0)
                    ad += int(sub.get("adjoint", 0) or 0)
                    it += int(sub.get("iterations", 0) or 0)
            else:
                fw += int(s.get("forward", 0) or 0)
                ad += int(s.get("adjoint", 0) or 0)
                it += int(s.get("iterations", 0) or 0)
        info.update(forward=fw, adjoint=ad, iterations=it)
        if stages:
            info["objective_initial"] = stages[0].get("objective_initial")
            info["objective_final"] = stages[-1].get("objective_final")
        info["common_raw_objective"] = d.get("common_raw_objective_final") or d.get("common_raw_objective")
    return info


def scan_runs(root):
    runs = []
    root = Path(root).resolve()
    for run_json in sorted(root.rglob("run.json")):
        run_dir = run_json.parent
        if run_dir == root:
            continue
        meta = load_json(run_json)
        summary = load_json(run_dir / "summary.json")
        config = meta.get("config", {})
        rel = run_dir.relative_to(root)
        parts = rel.parts
        name = run_dir.name
        method = config.get("method") or config.get("combo")
        if method is None and "warm_release" in name:
            method = "warm_release_2d"
        category = "other"
        if "checks" in parts:
            category = "consistency_check"
        elif method in ("combo1", "combo2", "warm_release_2d"):
            category = "combination"
        elif method:
            category = "method"
        elif "night" in parts or name.startswith("j0") or name.startswith("j1"):
            category = "night_queue"
        elif "B" in parts or name.startswith("B"):
            category = "B_staged"
        elif name.startswith("A"):
            category = "A_control"
        label = name if not any(parts[:-1]) else name
        model = load_final_model(run_dir)
        row = {
            "label": label, "path": str(run_dir.relative_to(REPO)),
            "category": category, "method": method or "",
            "variant": config.get("variant", ""),
            "complete": bool((run_dir / "pcs_baseline" / "final.npz").is_file()),
            "fdom_Hz": config.get("fdom", config.get("fdom_Hz")),
            "grid": config.get("grid", config.get("schedule", "")),
            "basis": config.get("basis", ""), "solver": config.get("solver", ""),
            "iterations_requested": config.get("iterations", config.get("iterations_per_band")),
            "xi": config.get("xi"), "beta": config.get("beta"),
            "reg": config.get("reg", config.get("tikhonov_x")),
            "cutoff_Hz": config.get("cutoff"),
            "cutoffs_Hz": config.get("cutoffs"),
            "seconds": summary.get("elapsed_s") or meta.get("elapsed_s"),
            "run_config": config, "summary": summary, "device": meta.get("device"),
            "commit": meta.get("commit"), "git_dirty": meta.get("git_dirty_at_run"),
            "script_sha256": meta.get("script_sha256", meta.get("script")),
        }
        counts = stage_counts_from_outputs(run_dir, config, summary)
        row.update(counts)
        if model is not None:
            metrics = compute_metrics(model)
            row["metrics"] = metrics
            row.update(metrics["_summary"])
            row["status"] = "complete"
        else:
            row["status"] = "incomplete"
            if category == "consistency_check":
                row["status"] = "check_complete"
        # simple log failure detection
        log_candidates = []
        if run_dir.parent.name == "logs":
            pass
        log_candidates.append(run_dir.with_suffix(".log"))
        log_candidates.append(REPO / "runs" / "round6-main" / "logs" / f"{name}.log")
        log_candidates.append(REPO / "runs" / "round6-main" / "logs" / f"B_{name}.log")
        log_text = ""
        for lp in log_candidates:
            if lp.is_file():
                log_text += lp.read_text(errors="ignore")[-5000:]
        if "Traceback (most recent call last)" in log_text or "MemoryError" in log_text or "Segmentation fault" in log_text:
            row["status"] = "failed"
            row["failure_reason"] = "traceback/error in log"
        runs.append(row)
    return runs


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fields is None:
        fields = []
        seen = set()
        for r in rows:
            for k in r:
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
                        for k, v in r.items() if k in fields})


def flatten_run(row):
    out = {k: v for k, v in row.items() if k not in ("metrics", "summary", "run_config", "device")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=REPO / "runs" / "round6-main")
    ap.add_argument("--out", type=Path,
                    default=MON / "results_round6" / "night")
    ap.add_argument("--skip-figures", action="store_true")
    args = ap.parse_args()
    args.root = args.root.resolve()
    args.out = args.out.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    (out / "configs").mkdir(exist_ok=True)
    (out / "center_profiles").mkdir(exist_ok=True)
    runs = scan_runs(args.root)
    # attach queue/night job info
    jobs = []
    for jd in sorted(args.root.rglob("jobs.json")):
        jobs_path = jd
        night_root = jd.parent
        if "night" not in str(night_root):
            continue
        try:
            jobs = json.loads(jd.read_text())
        except Exception:
            jobs = []
        break
    queue_rows = []
    by_path = {r["path"]: r for r in runs}
    if jobs:
        for i, cfg in enumerate(jobs):
            out_dir = None
            for cand in args.root.rglob(f"j{i:03d}"):
                if "night" in str(cand):
                    out_dir = cand
                    break
            if out_dir is None:
                out_dir = next((p.parent / "night" / f"j{i:03d}" for p in []), None)
            # locate night root robustly
            night_dirs = [p for p in args.root.rglob("j%03d" % i) if p.is_dir()]
            out_dir = night_dirs[0] if night_dirs else None
            rel = str(out_dir.relative_to(REPO)) if out_dir else ""
            row = by_path.get(rel) if out_dir else None
            qr = {"job_index": i, "job_id": f"j{i:03d}",
                  "args": " ".join(cfg),
                  "fdom": cfg[cfg.index("--fdom") + 1] if "--fdom" in cfg else "",
                  "schedule": cfg[cfg.index("--schedule") + 1] if "--schedule" in cfg else "",
                  "basis": cfg[cfg.index("--basis") + 1] if "--basis" in cfg else "",
                  "iterations": cfg[cfg.index("--iterations") + 1] if "--iterations" in cfg else "",
                  "solver": cfg[cfg.index("--solver") + 1] if "--solver" in cfg else "",
                  "status": "not_run" if out_dir is None or not (out_dir / "summary.json").exists()
                  else ("incomplete" if row is None or not row["complete"] else "complete")}
            if row is not None and row.get("metrics"):
                qr.update({k: v for k, v in row["metrics"]["_summary"].items()})
                qr["seconds"] = row.get("seconds")
            queue_rows.append(qr)
    # main tables
    flat_rows = [flatten_run(r) for r in runs]
    write_csv(out / "tables" / "all_runs.csv", flat_rows)
    failures = []
    for r in runs:
        if r["status"] in ("failed", "incomplete"):
            failures.append({"label": r["label"], "category": r["category"],
                             "path": r["path"], "status": r["status"],
                             "reason": r.get("failure_reason", "missing final.npz / incomplete")})
    for q in queue_rows:
        if q["status"] in ("not_run", "incomplete"):
            failures.append({"label": q["job_id"], "category": "night_queue",
                             "path": "", "status": q["status"],
                             "reason": "queue job not executed or incomplete"})
    write_csv(out / "tables" / "failures.csv", failures)
    if queue_rows:
        write_csv(out / "tables" / "queue_status.csv", queue_rows)
    # category summary and method status
    cat_rows = []
    for cat in sorted({r["category"] for r in runs}):
        sel = [r for r in runs if r["category"] == cat and r["complete"] and r.get("metrics")]
        if not sel:
            cat_rows.append({"category": cat, "n": 0})
            continue
        vals = [r["metrics"]["_summary"] for r in sel]
        cat_rows.append({
            "category": cat, "n": len(sel),
            "best_sw_mid_rmse_label": min(zip(sel, vals), key=lambda z: z[1]["sw_middle_rmse"])[0]["label"],
            "best_sw_mid_rmse": min(v["sw_middle_rmse"] for v in vals),
            "median_sw_mid_rmse": float(np.median([v["sw_middle_rmse"] for v in vals])),
            "best_sw_deep_rmse_label": min(zip(sel, vals), key=lambda z: z[1]["sw_deep_rmse"])[0]["label"],
            "best_sw_deep_rmse": min(v["sw_deep_rmse"] for v in vals),
            "median_sw_deep_rmse": float(np.median([v["sw_deep_rmse"] for v in vals])),
            "best_six_nrmse_label": min(zip(sel, vals), key=lambda z: z[1]["mean_six_nrmse"])[0]["label"],
            "best_six_nrmse": min(v["mean_six_nrmse"] for v in vals),
            "median_six_nrmse": float(np.median([v["mean_six_nrmse"] for v in vals])),
        })
    write_csv(out / "tables" / "category_summary.csv", cat_rows)
    # method status table
    method_dirs = {}
    for r in runs:
        if r["category"] == "method" and r["method"]:
            key = r["method"]
            method_dirs.setdefault(key, []).append(r)
    combo_dirs = [r for r in runs if r["category"] == "combination"]
    method_rows = []
    mapping = {1: "m01", 2: "m02", 9: "m09", 14: "m14", 15: "m15",
               17: "m17", 23: "m23", 27: "m27", 28: "m28", 29: "m29",
               32: "m32"}
    for num, name, priority in METHODS32:
        rs = method_dirs.get(mapping.get(num, ""), [])
        if num == 19:
            rs = [r for r in combo_dirs if r.get("method") == "combo1"
                  and r["variant"] == "full" and r["complete"]]
        if rs:
            status = "已验证" if any(r["complete"] for r in rs) else (
                "运行中/不完整" if any(r["status"] == "incomplete" for r in rs) else "失败")
            details = "; ".join(f"{r['label']}:{r['status']}" for r in rs[:6])
        else:
            status = "未尝试"
            details = "本轮未实现/未运行" if not (num in mapping) else "尚无输出"
        method_rows.append({"method": num, "name": name,
                            "priority": bool(priority), "status": status,
                            "details": details,
                            "implemented_in": ("round6_methods.py" if num in mapping else
                                               ("round6_combos.py" if num == 19 else ""))})
    write_csv(out / "tables" / "methods_status.csv", method_rows)
    # checks summary
    check_rows = []
    for r in runs:
        if r["category"] != "consistency_check":
            continue
        summary = load_json(REPO / r["path"] / "summary.json")
        for b in summary.get("bands", []):
            for c in b.get("checks", []):
                try:
                    sign_agree = bool(np.sign(float(c.get("adjoint"))) ==
                                      np.sign(float(c.get("fd"))) or abs(float(c.get("fd"))) < 1e-15)
                except Exception:
                    sign_agree = False
                check_rows.append({"label": r["label"], "grid": b.get("grid"),
                                   "cutoff_Hz": b.get("cutoff_Hz"),
                                   "variables": b.get("variables"), "param": c.get("key"),
                                   "h": c.get("h"), "adjoint": c.get("adjoint"),
                                   "fd": c.get("fd"), "relative": c.get("relative"),
                                   "sign_agree": sign_agree})
    write_csv(out / "tables" / "checks_summary.csv", check_rows)
    # configs + rerun commands
    rerun_lines = ["#!/bin/bash", "# Round 6 rerun skeleton; activate environment first",
                   "export PYTHONPATH=\"$PWD/src:$PWD/reproduction/monitoring_2023:$PWD/reproduction/monitoring_2023/checks\"",
                   "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg"]
    for r in runs:
        cfg = r["run_config"]
        (out / "configs" / f"{r['label']}.json").write_text(
            json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if r["path"]:
            cp = REPO / r["path"]
            if r["category"] == "method" or r["category"] == "combination":
                if r["label"].startswith("warm_release"):
                    rerun_lines.append(
                        f"python reproduction/monitoring_2023/checks/round6_warm_release.py "
                        f"--checkpoint {cfg.get('checkpoint')} --device 0:0 "
                        f"--out runs/round6-rerun/{r['label']} --cutoffs {cfg.get('cutoffs')} "
                        f"--iterations {cfg.get('iterations')}")
                else:
                    exe = "round6_methods.py" if r["category"] == "method" else "round6_combos.py"
                    key = "--method" if r["category"] == "method" else "--combo"
                    val = cfg.get("method") if r["category"] == "method" else cfg.get("combo")
                    rerun_lines.append(
                        f"python reproduction/monitoring_2023/checks/{exe} {key} {val} "
                        f"--device 0:0 --out runs/round6-rerun/{r['label']} "
                        + " ".join(f"--{k.replace('_','-')} {v}" for k, v in cfg.items()
                                   if k not in ("out", "method", "combo", "device", "cache_dir",
                                                "plot", "known_interfaces", "checkpoint", "cutoffs")))
    (out / "rerun_commands.sh").write_text("\n".join(rerun_lines) + "\n", encoding="utf-8")
    # full centre profile (x=0.5 km) for every completed run
    for r in runs:
        if not r["complete"]:
            continue
        model = load_final_model(REPO / r["path"])
        if model is None:
            continue
        prof_rows = []
        for k in PCS_KEYS:
            a = model[k][:, 50]
            t = TRUTH_PCS[k][:, 50]
            for iz in range(100):
                prof_rows.append({"label": r["label"], "param": k, "z_m": iz * 10.0,
                                  "estimate": float(a[iz]), "truth": float(t[iz]),
                                  "error": float(a[iz] - t[iz])})
        write_csv(out / "center_profiles" / f"{r['label']}.csv", prof_rows)
    # figures for selected complete candidates
    if not args.skip_figures:
        from figures import Paper, display
        selected = []
        # baseline B linear/full + best method/combos and best queue
        for r in runs:
            if not r["complete"]:
                continue
            if r["label"] in ("B30_linear", "B30_block", "B30_spline", "B30_full",
                              "A30_1x10_lbfgs", "A30_100x100_lbfgs"):
                selected.append(r)
        methods_done = [r for r in runs if r["complete"] and r["category"] in ("method", "combination")]
        if methods_done:
            selected.append(min(methods_done, key=lambda r: r["metrics"]["_summary"]["mean_six_nrmse"]))
        # best overall complete unknown-interface candidate with full staged objective? pick by six nrmse
        cands = [r for r in runs if r["complete"] and r["category"] not in ("consistency_check",)
                 and "known" not in str(r.get("label", ""))
                 and "equiv" not in str(r.get("label", ""))]
        if cands:
            selected.append(min(cands, key=lambda r: r["metrics"]["_summary"]["mean_six_nrmse"]))
        seen = set()
        audit_rows = []
        truth_d = display({**TRUTH_PCS, **TRUTH_DV})
        start = {k: np.asarray(ctx_val, float) for k, ctx_val in zip(PCS_KEYS, [0.30, 0.05, 0.20])}
        start_pcs = {k: np.full((100, 100), v) for k, v in zip(PCS_KEYS, (0.30, 0.05, 0.20))}
        start_d = display({**start_pcs, **pcs_to_dv(start_pcs)})
        for r in selected:
            if r["label"] in seen:
                continue
            seen.add(r["label"])
            model = load_final_model(REPO / r["path"])
            est_d = display({**model, **pcs_to_dv(model)})
            gdir = out / "figures" / r["label"]
            gdir.mkdir(parents=True, exist_ok=True)
            paper = Paper(gdir, False, {k: np.zeros_like(truth_d[k]) for k in truth_d})
            paper.maps(4, [("Final", est_d, 0, "base"), ("Final", est_d, 3, "base")])
            paper.curves(5, [truth_d, start_d, est_d])
            save_json(gdir / "audit.json", paper.audit)
            for panel, pk in zip(("4a", "4b", "4c", "4d", "4e", "4f"),
                                 ("phi", "cc", "sw", "vp", "vs", "rho")):
                p = paper.audit["panels"][panel]
                audit_rows.append({"label": r["label"], "figure": "Fig04",
                                   "panel": panel, "param": pk,
                                   "actual_min": p["min"], "actual_max": p["max"],
                                   "limit_lo": p["limits"][0], "limit_hi": p["limits"][1],
                                   "clipped_fraction": p["clipped_fraction"]})
            prof_rows = []
            for k in PCS_KEYS:
                a = model[k][:, 50]
                t = TRUTH_PCS[k][:, 50]
                for iz in range(100):
                    prof_rows.append({"label": r["label"], "param": k, "z_m": iz * 10.0,
                                      "estimate": float(a[iz]), "truth": float(t[iz]),
                                      "error": float(a[iz] - t[iz])})
            write_csv(out / "center_profiles" / f"{r['label']}.csv", prof_rows)
        write_csv(out / "tables" / "figure_panel_audit.csv", audit_rows)
    # summary of results for README consumed later
    summary_payload = {"n_runs": len(runs), "queue_jobs_total": len(jobs),
                       "queue_complete": sum(1 for q in queue_rows if q["status"] == "complete"),
                       "n_failures": len(failures), "runs": flat_rows,
                       "category_summary": cat_rows, "methods_status": method_rows}
    save_json(out / "summary.json", summary_payload)
    print(f"report scanned {len(runs)} runs, queue {len(jobs)} jobs, failures {len(failures)}", flush=True)


if __name__ == "__main__":
    main()
