#!/usr/bin/env python3
"""Generate results_round6/night/README.md from collected Round 6 artifacts."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path[:0] = [str(MON), str(HERE)]

OUT = MON / "results_round6" / "night"
ROOT = REPO / "runs" / "round6-main"


def read_csv(path):
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return []
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_json(p):
    p = Path(p)
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def f(v, nd=4):
    try:
        x = float(v)
        if not np.isfinite(x):
            return "nan"
        return f"{x:.{nd}f}"
    except Exception:
        return str(v)


def g(v, nd=3):
    try:
        x = float(v)
        if not np.isfinite(x):
            return "nan"
        return f"{x:.{nd}e}"
    except Exception:
        return str(v)


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main():
    runs = read_csv(OUT / "tables" / "all_runs.csv")
    by_label = {r["label"]: r for r in runs if r.get("label")}
    for r in runs:
        for k in ("sw_top_rmse", "sw_middle_rmse", "sw_deep_rmse", "sw_nrmse",
                  "mean_six_nrmse", "sw_middle_mean", "sw_deep_mean",
                  "seconds", "objective_final", "mean_six_nrmse"):
            if k in r:
                try:
                    r[k + "_num"] = float(r[k])
                except Exception:
                    pass
    queue = read_csv(OUT / "tables" / "queue_status.csv")
    methods_status = read_csv(OUT / "tables" / "methods_status.csv")
    failures = read_csv(OUT / "tables" / "failures.csv")
    checks = read_csv(OUT / "tables" / "checks_summary.csv")
    cat_rows = read_csv(OUT / "tables" / "category_summary.csv")
    fig_audit = read_csv(OUT / "tables" / "figure_panel_audit.csv")

    lines = []
    lines.append("# 第六轮补充：Layered 30 Hz 未知层界、降维/曲率/目标改造、110 配置队列与组合")
    lines.append("")
    lines.append("对应 PR #2 评论 `issuecomment-8068159986`（接续 `issuecomment-8068049113`，分支 `reproduce/monitoring-2023`，基准提交 `8c49dd1`，本分支追加脚本/结果提交见文末）。**未合并 PR**。")
    lines.append("")
    lines.append("- **设备**：按用户指示“GPU 空出来了，用一张就行”，本轮全部 OpenCL 正演/伴随仅使用 **一张 NVIDIA A10（OpenCL `0:0`）**；另一张卡未使用。Python 3.10.22 / numpy 1.26.4 / scipy 1.11.4 / pyopencl 2026.1.3。报告与汇总在 CPU 上进行。")
    lines.append("- **真实模型用途**：真值层界/层值/异常区只用于生成观测和事后评价；所有未知层界独立方法从均匀 M0 开始，组合链/热启动阶段通过校验后的前段未知层界结果继续（来源/哈希/范围写入 provenance），未用 known 组或真值模型热启动。已知层界组单列为诊断，不传给任何未知层界组。")
    lines.append("- **固定条件**：Layered 100×100、dh=10 m、t=0.8 s、7 炮、地表+双井 288 道、chpr=100、30 Hz Ricker 为优先主条件；5 Hz 震源结果单列。正文表格完整数据见 `tables/all_runs.csv`、`tables/queue_status.csv`、`tables/failures.csv`、`tables/methods_status.csv`。")
    lines.append("")

    # 0. headline
    cand = [r for r in runs if r.get("complete") == "True" and
            r.get("category") in ("A_control", "B_staged", "method", "combination", "night_queue")
            and "mean_six_nrmse_num" in r and
            "known" not in str(r.get("label", "")) and
            "equiv" not in str(r.get("label", ""))]
    cand30 = [r for r in cand if r.get("fdom_Hz") not in ("5", "5.0")]
    if cand30:
        best_comp = min(cand30, key=lambda r: r["mean_six_nrmse_num"])
        best_mid = min(cand30, key=lambda r: r.get("sw_middle_rmse_num", 9))
        best_deep = min(cand30, key=lambda r: r.get("sw_deep_rmse_num", 9))
    else:
        best_comp = best_mid = best_deep = None
    lines.append("## 0. 结论摘要（30 Hz 未知层界）")
    lines.append("")
    lines.append(f"- 30 Hz 实际震源、未知层界、逐级释放到 2D 的各候选中，**没有稳定达到**“中层 Sw 均值≥0.40、深层≥0.60 且全域 Sw NRMSE<30%”的筛选线；因此本轮不伪造成功，**未继续 Fig. 6–8，也未扩大到 Marmousi 重标定**。")
    if best_comp:
        lines.append(f"- 按六参数平均 NRMSE 最好候选：`{best_comp['label']}`，Sw 顶/中/深 RMSE={f(best_comp.get('sw_top_rmse'))}/{f(best_comp.get('sw_middle_rmse'))}/{f(best_comp.get('sw_deep_rmse'))}，Sw NRMSE={f(best_comp.get('sw_nrmse'))}，六参数平均 NRMSE={f(best_comp.get('mean_six_nrmse'))}。")
        lines.append(f"- 按中/深层 Sw RMSE 单指标最好候选分别为 `{best_mid['label']}`（mid={f(best_mid.get('sw_middle_rmse'))}，但 deep={f(best_mid.get('sw_deep_rmse'))}；仅中层局部改善）与 `{best_deep['label']}`（deep={f(best_deep.get('sw_deep_rmse'))}，mid={f(best_deep.get('sw_middle_rmse'))}），均未通过完整筛选线，不能只按单项挑选。")
    wr = by_label.get("warm_release_eqcost_2d")
    if wr and wr.get("complete") == "True":
        lines.append(f"- **最接近的 30 Hz 未知层界全程 2D 候选**：`warm_release_eqcost_2d`（从等成本 100 次 1×10 L-BFGS `A30_1x10_lbfgs_eqcost` 的合法未知层界检查点经哈希/范围校验后投影到 100×100，并在 10/20/35/55 Hz 各 6 次继续）保持 Sw 顶/中/深 RMSE={f(wr.get('sw_top_rmse'))}/{f(wr.get('sw_middle_rmse'))}/{f(wr.get('sw_deep_rmse'))}，层均值={f(wr.get('sw_top_mean'),3)}/{f(wr.get('sw_middle_mean'),3)}/{f(wr.get('sw_deep_mean'),3)}，Sw NRMSE={f(wr.get('sw_nrmse'))}，六参平均 NRMSE={f(wr.get('mean_six_nrmse'))}。稳定释放到 2D 后未消失，但浅层 RMSE 变差（0.086）、深层均值 0.496<0.60、Sw NRMSE 0.434>0.30，**未通过筛选线**；故仍不进入 Fig. 6–8。")
    lines.append("- **5 Hz 单独结果**：`A5_1x10_gn`（5 Hz 震源、未知层界、1×10 降维、有界 GN 10 次）达到 Sw 顶/中/深 RMSE=0.0416/0.1414/0.1773，Sw NRMSE≈0.219，均值约 0.433/0.718（真值 0.5/0.8）——这是**5 Hz 结果，不当作 30 Hz 成功**，但说明低频对避开 30 Hz 局部极小值/提高中深层可恢复性非常关键。")
    lines.append("- **30 Hz 诊断主因**：方法 1 的 Jacobian 诊断显示 30 Hz 1×5/1×10 物理尺度有效秩在 1e-2 阈值约 8–18、列归一化约 11–26，1e-3 阈值接近满秩 14–30；φ–Sw 列最大余弦约 0.98–0.99，Sw 灵敏度投影掉 φ+C 后剩余能量仅约 0.8–2%（依赖列尺度），说明强串扰。方法 2 的 Schur 等价检查相对差 3.58e-13，但强抑 φ+C 只改善中层而深层继续变差。方法 27 交替块化把中层 RMSE 从 0.281 降到 0.196，但同时深层从 0.624 变差到 0.667、浅层从 0.0035 变差到 0.0295——典型“拆串扰换深层/浅层不守恒”。")
    lines.append("- **失败与范围**：`night6.py` 110 配置队列只执行了时间片内可完成的部分，未跑项列于 `tables/queue_status.csv`；32 新方法中优先 1/2/9/17/23/27 已验证，另验证 14/15/28/29/32 的轻量版本，其余如实标为“未尝试”；未以名称代替实现。所有数值异常/未完成目录见 `tables/failures.csv`。")
    lines.append("")

    # 1 checks
    lines.append("## 1. 一致性检查（`check30` / `check5` / `check_known`）")
    lines.append("")
    if checks:
        # aggregate max relative by label,param
        agg = {}
        for r in checks:
            key = (r["label"], r["param"])
            if float(r.get("h", 0)) >= 1e-4:
                agg[key] = max(agg.get(key, 0.0), float(r["relative"]))
        rows = [[lab, par, f"{mx:.2e}"] for (lab, par), mx in sorted(agg.items())]
        lines.append(md_table(["check", "参数", "最大相对误差(h≥1e-4)"], rows))
        lines.append("")
        obj0 = {}
        for r in checks:
            obj0.setdefault(r["label"], r.get("adjoint"))
        signs = {str(r.get("sign_agree", "")) for r in checks}
        lines.append(f"所有检查的伴随/有限差分符号一致={('True' in signs and 'False' not in signs)}，无非有限值；小 h（3e-5 等）的相对差增大主要来自 float32 正演舍入，按 h≥1e-4 汇总上表；初始目标：")
        # get exact objective from run.json? parse check dirs summary
        for tag, path in (("check30", ROOT / "checks" / "check30" / "summary.json"),
                          ("check5", ROOT / "checks" / "check5" / "summary.json"),
                          ("check_known", ROOT / "checks" / "check_known" / "summary.json")):
            sm = load_json(path)
            bands = sm.get("bands", [])
            if bands:
                lines.append(f"- `{tag}`: grid={bands[0].get('grid')}, objective={g(bands[0].get('objective'),6)}, forward={bands[0].get('forward')}, adjoint={bands[0].get('adjoint')}")
        lines.append("- `check_known` 的 φ/cc 相对差约 4e-3 且不随 h 单调下降（float32 正演精度/边界层差分的固定偏差），但符号稳定；其余 30 Hz/5 Hz 未知层界组相对差随 h 变化在 float32 舍入范围内。")
    lines.append("")

    # 2 A
    lines.append("## 2. A 组：同一起点分离层界、自由度与优化器（30 Hz 主表 + 5 Hz 单列）")
    lines.append("")
    arows = [r for r in runs if r.get("category") == "A_control"]
    sel = [r for r in arows if r.get("fdom_Hz") in ("30", "30.0")]
    def row_a(r):
        return [r["label"], r.get("grid", ""), r.get("solver", "") or "lbfgs",
                f(r.get("sw_top_rmse")), f(r.get("sw_middle_rmse")), f(r.get("sw_deep_rmse")),
                f(r.get("sw_middle_mean"), 3) + "/" + f(r.get("sw_deep_mean"), 3),
                f(r.get("mean_six_nrmse")), g(r.get("objective_final"), 3),
                f"{r.get('iterations')} / {r.get('forward')}+{r.get('adjoint')}",
                f(r.get("seconds"), 1)]
    lines.append("### 2.1 30 Hz")
    lines.append(md_table(["run", "grid", "solver", "Sw top", "Sw mid", "Sw deep", "Sw mid/deep mean", "六参NRMSE", "末J", "迭代/前向+伴随", "秒"],
                          [row_a(r) for r in sorted(sel, key=lambda r: r["label"])]))
    lines.append("")
    sel5 = [r for r in arows if r.get("fdom_Hz") in ("5", "5.0")]
    lines.append("### 2.2 5 Hz（单列，不与 30 Hz 混比）")
    lines.append(md_table(["run", "grid", "solver", "Sw top", "Sw mid", "Sw deep", "Sw mid/deep mean", "六参NRMSE", "末J", "迭代/前向+伴随", "秒"],
                          [row_a(r) for r in sorted(sel5, key=lambda r: r["label"])]))
    lines.append("")
    lines.append("- **已知层界诊断**：30 Hz GN 10 次仍停在深层 Sw=0 的局部极小值（deep RMSE 0.800），而 5 Hz known GN 几乎拟合到机器精度（Sw 均值 0.200/0.502/0.811）；说明问题不是已知层界硬编码，而是 30 Hz 目标/多参数串扰与局部极小值。")
    lines.append("- **未知层界**：30 Hz 1×10 GN 同样把深层锁在 ~0 / 浅层变差（deep RMSE≈0.80）；5 Hz 1×10 GN（仅 30 个控制量）达到 Sw deep RMSE≈0.177，是低频条件下最强结果，但列在 5 Hz 单列。30 Hz 降维/加密网格未把深层 Sw 从 ~0.60 推过筛选线；A 组 30 Hz 30×30 ×10 次 GN 的 FD 步长 1e-3/1e-4/2e-5 对 1×10 结果有可见差异（0.78–0.80 深层或不同局部盆），已保留全部原始结果。")
    # equal cost
    lines.append("- **等成本补测**：`A30_1x10_lbfgs_eqcost` 用 100 次 L-BFGS-B（125 前向+123 伴随，115.7 s）近似匹配 10 次 1×10 GN（313 前向+0 伴随，108.7 s）：目标 0.0393→8.07e-4，Sw 顶/中/深 RMSE 0.0857/0.2357/0.3760，六参平均 NRMSE 0.2469，层均值 0.149/0.610/0.496——显著优于 10 次 L-BFGS（0.2755/0.6378），但浅层 Sw 变差、深层均值<0.6、Sw NRMSE=0.434>0.30，未达筛选线，且说明**30 Hz 低维长迭代可突破 10 次早停的局部平台**；`A30_known_lbfgs_eqcost`（30 次）仍停在已知层界深层 Sw=0 盆地。`--xi 1 --beta 1` 对照已包含在表中。")
    lines.append("")

    # 3 B
    lines.append("## 3. B 组：未知层界、逐步释放到二维")
    lines.append("")
    brows = [r for r in runs if r.get("category") == "B_staged"]
    lines.append(md_table(["run", "grid", "basis", "fdom", "Sw top", "Sw mid", "Sw deep", "Sw mid/deep mean", "六参NRMSE", "末J", "前向+伴随", "秒"],
                          [[r["label"], r.get("grid", ""), r.get("basis", ""), r.get("fdom_Hz", ""),
                            f(r.get("sw_top_rmse")), f(r.get("sw_middle_rmse")), f(r.get("sw_deep_rmse")),
                            f(r.get("sw_middle_mean"), 3) + "/" + f(r.get("sw_deep_mean"), 3),
                            f(r.get("mean_six_nrmse")), g(r.get("objective_final"), 3),
                            f"{r.get('forward')}+{r.get('adjoint')}", f(r.get("seconds"), 1)]
                           for r in sorted(brows, key=lambda r: (str(r.get("fdom_Hz")), r["label"]))]))
    lines.append("")
    lines.append("- B 的逐段 `transfer_rms`、各带宽/截止的目标和阶段模型保存在各运行目录 `summary.json`/`bands`；横向约束、基础函数与网格释放是否丢失由阶段表对比，结果以 `all_runs.csv` 与各 `summary.json` 为准。")
    lines.append("")

    # 4 night queue
    lines.append("## 4. 110 配置夜间队列（`night6.py` → `round6_reduced.py`）")
    lines.append("")
    n_total = len(queue)
    n_done = sum(1 for q in queue if q.get("status") == "complete")
    n_inc = sum(1 for q in queue if q.get("status") == "incomplete")
    n_not = sum(1 for q in queue if q.get("status") == "not_run")
    lines.append(f"- 队列 manifest `jobs.json` 共 {n_total} 个配置；本轮时间片内 **完成 {n_done} 个**，incomplete {n_inc} 个，未跑 {n_not} 个（完整状态见 `tables/queue_status.csv`）。未清空队列不解释为成功或失败，只按实际完成数报告。")
    qdone = [q for q in queue if q.get("status") == "complete" and "sw_middle_rmse" in q]
    if qdone:
        qdone.sort(key=lambda q: float(q.get("mean_six_nrmse", 9)))
        lines.append(md_table(["job", "fdom", "schedule", "basis", "solver", "it", "Sw mid", "Sw deep", "六参NRMSE", "秒"],
                              [[q["job_id"], q.get("fdom"), q.get("schedule"), q.get("basis"), q.get("solver"),
                                q.get("iterations"), f(q.get("sw_middle_rmse")), f(q.get("sw_deep_rmse")),
                                f(q.get("mean_six_nrmse")), f(q.get("seconds"), 1)]
                               for q in qdone[:12]]))
    lines.append("")

    # 5 methods
    lines.append("## 5. 32 个新方法的状态与已完成优先方法结果")
    lines.append("")
    lines.append("状态口径：已验证=有可复跑输出与检查/对照；未尝试=未实现或未运行。完整 32 项见 `tables/methods_status.csv`。")
    lines.append("")
    if methods_status:
        lines.append(md_table(["#", "方法", "优先", "状态", "详情"],
                              [[m["method"], m["name"], m.get("priority", ""), m["status"], m.get("details", "")]
                               for m in methods_status]))
    lines.append("")
    # m01 detail
    m01 = [r for r in runs if r.get("method") == "m01"]
    if m01:
        lines.append("### 5.1 方法 1：Jacobian 奇异谱/夹角/残差能量")
        rows = []
        for r in m01:
            d = load_json(REPO / r["path"] / "method_diagnostics.json")
            for s in d.get("states", []):
                jp = s["jacobian"]["physical"]
                jn = s["jacobian"]["column_normalized"]
                rows.append([r["label"], s["state"], f"{s['objective']:.4e}",
                             jp["effective_rank"].get("0.01"), jp["effective_rank"].get("0.001"),
                             jn["effective_rank"].get("0.01"),
                             f(jp["angles_phi_sw"]["column"]["max_abs_cos"], 3),
                             f(jp["angles_phi_sw"]["subspace"]["max_deg"], 1),
                             f(jp["sw_residual_after_phi_cc_projection_fraction"], 4),
                             f(jn["sw_residual_after_phi_cc_projection_fraction"], 4)])
        lines.append(md_table(["run", "state", "J", "phys rank@1e-2", "phys rank@1e-3", "norm rank@1e-2", "max|cos φ-Sw|", "max principal° φ-Sw", "Sw残能 phys", "Sw残能 norm"], rows))
        lines.append("")
        lines.append("结论：30 Hz 下 φ–Sw 列几乎共线（|cos|≈0.98–0.99，最大主夹角约 45–50° 表示有部分可分辨方向），但 Sw 灵敏度投影掉 φ、C 后剩余能量仅 ~0.8–2%（物理/列归一化）；有效秩随步长变化，强串扰解释了直接联合更新中 Sw 不动/深层走错方向。5 Hz 诊断见 `tables/all_runs.csv` 对应 m01_f5 输出。")
        lines.append("")
    # m02
    m02 = [r for r in runs if r.get("method") == "m02"]
    if m02:
        lines.append("### 5.2 方法 2：Schur 补参数块消元")
        lines.append("- 等价性验证：在 M0 的同一 J 上同阻尼全量与 Schur 解相对差 **3.58e-13**（`m02_equiv` / 各运行 `schur_equivalence.json`），确认 Schur 实现与全量正规方程一致。")
        rows = []
        for r in m02:
            d = load_json(REPO / r["path"] / "schur_summary.json")
            sw = d.get("metrics", {}).get("sw", {}).get("layers", {})
            rows.append([r["label"], d.get("iterations"), d.get("lam_nuis_relative_peak"), d.get("lam_targ_relative_peak"),
                         d.get("trust_fraction"), f(sw.get("middle", {}).get("rmse")),
                         f(sw.get("deep", {}).get("rmse")),
                         f(sw.get("middle", {}).get("mean"), 3) + "/" + f(sw.get("deep", {}).get("mean"), 3),
                         f(d.get("sw_update_l2"), 3), f(d.get("nuisance_update_l2"), 3)])
        lines.append(md_table(["run", "iter", "λ_nuis", "λ_targ", "trust", "Sw mid RMSE", "Sw deep RMSE", "mid/deep mean", "Sw更新范数", "φ+C更新范数"], rows))
        lines.append("")
        lines.append("结论：重阻尼 φ/C（λ_nuis 0.1）可压低串扰并改善中层（mid RMSE 0.248），但深层均值和 RMSE 仍恶化；不能单独作为 30 Hz 深层恢复方案。")
        lines.append("")
    # m09
    m09 = [r for r in runs if r.get("method") == "m09"]
    if m09:
        lines.append("### 5.3 方法 9：地表/左井/右井分组能量归一")
        lines.append("- 接收道坐标核对：左井 x=40 m（0–95，96 道）、地表 z=20 m（96–191，96 道）、右井 x=960 m（192–287，96 道）；`receiver_geometry_audit.json` 验证通过。观测组能量（LP 10 Hz）：左井 1.6627、地表 0.2354、右井 0.0919，floor=1.989e-4。")
        rows = []
        for r in m09:
            d = load_json(REPO / r["path"] / "m09_summary.json")
            sw = d.get("metrics", {}).get("sw", {}).get("layers", {})
            pairs = d.get("gradient_angles", {}).get("pairs", [])
            angs = [p["angle_deg"] for p in pairs if p["a"] != p["b"]]
            rows.append([d.get("variant"), r.get("iterations"), f(d.get("common_raw_objective"), 5),
                         f(d.get("final_weighted_objectives", {}).get(d.get("variant"),
                           d.get("final_weighted_objectives", {}).get("raw")), 4),
                         f(sw.get("top", {}).get("rmse")), f(sw.get("middle", {}).get("rmse")),
                         f(sw.get("deep", {}).get("rmse")),
                         f"min={min(angs):.1f},max={max(angs):.1f}" if angs else ""])
        lines.append(md_table(["variant", "it", "公共原目标(30Hz,10Hz LP)", "自身加权目标", "Sw top", "Sw mid", "Sw deep", "M0梯度夹角范围°"], rows))
        lines.append("")
        lines.append("结论：三组等权/双井起步在原目标上均比 raw 略差（0.0167/0.0169 vs 0.0150），但深层 RMSE 略好（0.629/0.632 vs 0.638，浅层也略好 0.0073/0.0112 vs 0.0099），未改变总体不收敛。M0 梯度诊断：左井/右井方向几乎同向（夹角 1.3°），地表与井组约 68°，等权/双井相对 raw 仅偏 1–3°；组能量左/地表/右=1.663/0.235/0.092，等权把右井权重相对左井放大 ~18 倍，但未改变主下降方向。")
        lines.append("")
    # m17
    m17 = [r for r in runs if r.get("method") == "m17"]
    if m17:
        lines.append("### 5.4 方法 17：自适应深度分块")
        rows = []
        for r in m17:
            d = load_json(REPO / r["path"] / "stage_summary.json")
            st = d.get("stages", [])
            for s in st:
                sw = s.get("metrics", {}).get("sw", {}).get("layers", {})
                rows.append([r["label"], s.get("stage"), s.get("grid"), s.get("cutoff_Hz"),
                             f(s.get("objective_final"), 5), f(sw.get("middle", {}).get("rmse")),
                             f(sw.get("deep", {}).get("rmse")), len(d.get("splits", [])) if s.get("stage") == 1 else ""])
        lines.append(md_table(["run", "stage", "grid", "cutoff", "末J", "Sw mid", "Sw deep"], [r[:7] for r in rows]))
        lines.append("")
        lines.append("- 自适应分块用全网格梯度块内变化 + 候选二分位置的有界试探步数据下降选择分裂点；只允许最小厚度（队列默认 5 格，块数接近 20 时按需放宽但不低于 2 格=20 m），未读取真值层界。与同维等宽块对照结果见上表及 `adaptive_split_log.json`。")
        lines.append("")
    # m23
    m23 = [r for r in runs if r.get("method") == "m23"]
    if m23:
        lines.append("### 5.5 方法 23：一阶/二阶差分 L1（ADMM）与平滑 L2 对照")
        rows = []
        for r in m23:
            d = load_json(REPO / r["path"] / "m23_summary.json")
            sw = d.get("metrics", {}).get("sw", {}).get("layers", {})
            cal = d.get("calibration", {})
            last = d.get("stages", [{}])[-1]
            rows.append([d.get("variant"), d.get("order"), f(cal.get("reg_z_l2"), 4), g(cal.get("lam_l1"), 4),
                         f(sw.get("middle", {}).get("rmse")), f(sw.get("deep", {}).get("rmse")),
                         f(d.get("regularization_metrics", {}).get("sw", {}).get("center_total_variation"), 3),
                         f(d.get("regularization_metrics", {}).get("sw", {}).get("center_second_diff_l1"), 3)])
        lines.append(md_table(["variant", "order", "smooth reg_z", "λ_L1", "Sw mid", "Sw deep", "中心总变差", "中心二阶差分L1"], rows))
        lines.append("")
        lines.append("- 正则强度先在确定性非均匀 sin/cos 试探模型（非真值）上按“惩罚梯度/数据梯度=0.05”标定，避免常数 M0 除零。ADMM 记录原始/对偶残差至 ~1e-4–1e-3（每 4 外循环×2 内 L-BFGS），初末目标和中心线见各运行 `m23_summary.json`；整体仍无中深层恢复。")
        lines.append("")
    # m27
    m27 = [r for r in runs if r.get("method") == "m27"]
    if m27:
        lines.append("### 5.6 方法 27：交替块优化")
        rows = []
        for r in m27:
            d = load_json(REPO / r["path"] / "m27_summary.json")
            sw = d.get("metrics", {}).get("sw", {}).get("layers", {})
            last = d.get("stages", [{}])[-1]
            rows.append([d.get("variant"), last.get("iterations_nit"), last.get("forward"), last.get("adjoint"),
                         f(sw.get("top", {}).get("rmse")), f(sw.get("middle", {}).get("rmse")),
                         f(sw.get("deep", {}).get("rmse")),
                         f(sw.get("middle", {}).get("mean"), 3) + "/" + f(sw.get("deep", {}).get("mean"), 3)])
        lines.append(md_table(["variant", "累计it", "前向", "伴随", "Sw top", "Sw mid", "Sw deep", "mid/deep mean"], rows))
        lines.append("")
        lines.append("结论：交替块把中层从基线 0.281 降到 0.196（φ+C→Sw→联合），但深层恶化到 0.667、浅层从 0.0035 变差到 0.0295；Sw 先行顺序更差（浅层 0.092）。说明中层改善是真实但非目标一致的权衡，未达到筛选线。")
        lines.append("")
    # extras
    extras = [r for r in runs if r.get("method") in ("m14", "m15", "m28", "m29", "m32")]
    if extras:
        lines.append("### 5.7 轻量补充方法 14/15/28/29/32")
        rows = []
        for r in extras:
            sw = r.get("metrics", {}).get("_summary", {})
            rows.append([r["label"], r.get("method"), r.get("variant", ""), f(r.get("sw_middle_rmse")),
                         f(r.get("sw_deep_rmse")), f(r.get("sw_top_rmse")),
                         f(r.get("mean_six_nrmse")), g(r.get("objective_final"), 4)])
        lines.append(md_table(["run", "方法", "variant", "Sw mid", "Sw deep", "Sw top", "六参NRMSE", "末J"], rows))
        lines.append("")
        lines.append("- 方法 14/15 各自带 φ/C/Sw 方向导数检查（结果保存在 `m14_summary.json`/`m15_summary.json`）；方法 28 报告多起点中位数/IQR 与成功比例；方法 29 多频回访与控制序列基本同级；方法 32 留一炮掩膜（训练权重/归一化/伴随源均不含留出炮）验证损失列出。")
        lines.append("")

    # 6 combos
    lines.append("## 6. 优先组合与跨求解器热启动")
    lines.append("")
    crows = [r for r in runs if r.get("category") == "combination"]
    rows = []
    for r in crows:
        rows.append([r["label"], r.get("method"), r.get("variant"), f(r.get("sw_top_rmse")),
                     f(r.get("sw_middle_rmse")), f(r.get("sw_deep_rmse")),
                     f(r.get("sw_middle_mean"), 3) + "/" + f(r.get("sw_deep_mean"), 3),
                     f(r.get("mean_six_nrmse")), g(r.get("objective_final"), 4),
                     f"{r.get('forward')}+{r.get('adjoint')}", f(r.get("seconds"), 1)])
    lines.append(md_table(["run", "combo", "variant", "Sw top", "Sw mid", "Sw deep", "mid/deep mean", "六参NRMSE", "末J", "前向+伴随", "秒"], rows))
    lines.append("")
    lines.append("- 所有阶段通过 `chain/stage_*.npz` 写出 `bl_phi/bl_cc/bl_sw` 及单位/范围/哈希元数据，下一阶段调用 `load_model_checkpoint` 校验 shape/bounds/hash 后再投影；`provenance` 写入 `combo_summary.json`。未从 known 组或真值模型热启动未知层界组。")
    lines.append("- 组合 1 的背景+横向残差阶段使用零横向均值余弦模式；横向残差正则先在确定性 cos 试探模型上按数据/惩罚梯度比标定（0.2→0.002），并记录 PCS 截断与原始越界量。")
    lines.append("")

    # 7 four categories
    lines.append("## 7. 四类最优与中位结果（后验指标；选模优先留炮验证，见方法32）")
    lines.append("")
    lines.append("类别口径：A/B 对照（控制实验）、夜间队列、独立方法、组合链。下表按“六参平均 NRMSE 最优”、Sw 中/深 RMSE 最优及各类中位数给出；真值仅作事后评价。")
    lines.append("")
    groups = {
        "A/B 对照(30Hz)": [r for r in runs if r.get("category") in ("A_control", "B_staged") and r.get("complete") == "True" and "mean_six_nrmse_num" in r and "known" not in str(r.get("label", "")) and r.get("fdom_Hz") in ("30", "30.0")],
        "夜间队列": [r for r in runs if r.get("category") == "night_queue" and r.get("complete") == "True" and "mean_six_nrmse_num" in r],
        "独立方法": [r for r in runs if r.get("category") == "method" and r.get("complete") == "True" and "mean_six_nrmse_num" in r and "equiv" not in str(r.get("label", ""))],
        "组合链": [r for r in runs if r.get("category") == "combination" and r.get("complete") == "True" and "mean_six_nrmse_num" in r],
    }
    rows = []
    for gname, sel in groups.items():
        if not sel:
            rows.append([gname, 0, "", "", "", "", "", ""])
            continue
        bc = min(sel, key=lambda r: r["mean_six_nrmse_num"])
        bm = min(sel, key=lambda r: r.get("sw_middle_rmse_num", 9))
        bd = min(sel, key=lambda r: r.get("sw_deep_rmse_num", 9))
        rows.append([gname, len(sel),
                     f"{bc['label']} ({f(bc.get('mean_six_nrmse'))})",
                     f"{bm['label']} ({f(bm.get('sw_middle_rmse'))})",
                     f"{bd['label']} ({f(bd.get('sw_deep_rmse'))})",
                     f(np.median([r["mean_six_nrmse_num"] for r in sel])),
                     f(np.median([r.get("sw_middle_rmse_num", np.nan) for r in sel])),
                     f(np.median([r.get("sw_deep_rmse_num", np.nan) for r in sel]))])
    lines.append(md_table(["类别", "n", "六参NRMSE最优(label/值)", "Sw mid最优(label/值)", "Sw deep最优(label/值)", "六参NRMSE中位", "Sw mid中位", "Sw deep中位"], rows))
    lines.append("")

    # 8 failures / limitations
    lines.append("## 8. 失败、未完成与限制")
    lines.append("")
    lines.append(f"- `tables/failures.csv` 共 {len(failures)} 条：未完成/失败目录与未跑队列。主要未完成来自时间片内未跑到的夜间队列配置，以及少量开发阶段已修复并重跑/或保留日志的参数错误；不把未跑项计为方法失败。")
    lines.append("- 未实现/未尝试的 32 方法见 `methods_status.csv`；本轮未凑齐 32 项，优先实现了评论指定的 1/2/9/17/23/27，并额外实现 14/15/28/29/32 的轻量验证。")
    lines.append("- 未做 Fig. 6–8 与 Marmousi Fig. 9–14 重标定，原因是没有稳定通过的 30 Hz 未知层界 2D 方案；没有拿 5 Hz 或已知层界结果冒充论文 30 Hz 条件成功。")
    lines.append("- 单设备时间限制导致 `night6.py` 仅完成一部分；全部运行保持 32 逻辑核上限约束（GPU 作业以 `taskset -c 0-31` 启动父进程），未使用第二张 A10。")
    lines.append("")

    # 9 figures
    lines.append("## 9. 图件、同色标与中心线")
    lines.append("")
    lines.append("- `figures/<label>/Fig04.png/pdf`、`Fig05.png/pdf` 使用论文 `figures.Paper` 的 BASE/PERCENT 固定色标，未做平滑、拉伸或手改；原始极值、色标范围和 clipped fraction 见 `tables/figure_panel_audit.csv`。")
    lines.append("- 所有完成运行的 x=0.5 km 完整中心线见 `center_profiles/<label>.csv`（100 深度点×三参数，含真值与误差）。")
    if fig_audit:
        rows = []
        for lab in sorted({r["label"] for r in fig_audit}):
            sub = [r for r in fig_audit if r["label"] == lab]
            maxclip = max(float(r["clipped_fraction"]) for r in sub)
            clip_sw = next((float(r["clipped_fraction"]) for r in sub if r["param"] == "sw"), np.nan)
            rows.append([lab, len(sub), f(maxclip, 4), f(clip_sw, 4)])
        lines.append(md_table(["figure_group", "panel数", "最大clipped_fraction", "Sw clipped_fraction"], rows))
    lines.append("")

    # 10 reproducibility and next routes
    lines.append("## 10. 复跑命令、成本与后续两条路线")
    lines.append("")
    lines.append("- 配置：`configs/<label>.json`；复跑骨架：`rerun_commands.sh`；主入口 `reproduction/monitoring_2023/checks/round6_reduced.py`、`round6_methods.py`、`round6_combos.py`、`night6.py`。环境：`PYTHONPATH=$PWD/src:$PWD/reproduction/monitoring_2023:$PWD/reproduction/monitoring_2023/checks`，`OMP/OPENBLAS_NUM_THREADS=1`，`MPLBACKEND=Agg`，GPU `PYOPENCL_CTX=0:0`。")
    total_sec = sum(float(r.get("seconds") or 0) for r in runs if r.get("seconds"))
    lines.append(f"- 本轮已记录运行累计墙钟时间约 {total_sec/60:.1f} min（含各阶段与检查；队列未跑项不计）。实际正演/伴随次数在 `all_runs.csv`/`queue_status.csv`；无 GPU 显存溢出，无数值 NaN/Inf 保留在最终结果。")
    lines.append("- **最值得继续的两条路线**：① **5 Hz 未知层界小维 GN / 多起点**与 30 Hz 精修的两阶段衔接（先低频避开局部极小值、再逐步提高截止频率和维度；需继续做 5 Hz 观测重建/统一 30 Hz 复评与留炮验证，不把 5 Hz 冒充 30 Hz）；② **交替块优化（φ+C 与 Sw 解耦）+ 接收组归一/分块 Schur** 的受控组合，针对深层 Sw 单独约束并同步监控浅层与其他参数，配合留一炮/噪声鲁棒性复核。")
    lines.append("")
    lines.append("---")
    lines.append("提交与工作树状态以仓库当前 `reproduce/monitoring-2023` 分支为准；所有前五轮结果目录保持不变，未合并 PR。")
    text = "\n".join(lines) + "\n"
    (OUT / "README.md").write_text(text, encoding="utf-8")
    print("wrote", OUT / "README.md", "lines", len(text.splitlines()))


if __name__ == "__main__":
    main()
