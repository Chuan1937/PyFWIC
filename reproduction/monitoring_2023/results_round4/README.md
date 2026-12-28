# Round 4 — 分离初始模型、参数更新顺序与深部照明的影响

按 PR #2 评论 `issuecomment-8024143209` 执行。只做 Layered PCS，**没有**启动新的 Marmousi 搜索，也没有重复第三轮低频/迭代上限扫描；前三轮结果（`results/`、`results_round2/`、`results_round3/`）保持不变，本轮全部另存于 `results_round4/`。

## 0. 运行条件、基准复核与复跑命令

- 设备：单张 NVIDIA A10，OpenCL `0:1`（driver 580.178.04，23,684,841,472 B），单进程 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`，未使用 `0:0`。运行期间同卡另有任务，**墙钟耗时（elapsed_s）受共享竞争影响**；实际迭代次数、评估次数、目标值与数值结果不受影响。
- 运行时代码 HEAD：`a9412010dce10ec3802503757e4541d4cce7175e`（`src/PyFWI` 与前几轮一致；本轮新增 `checks/round4_*.py` 并随后与本目录一起提交）。
- 版本：Python 3.10.22，numpy 1.26.4，scipy 1.11.4，matplotlib 3.10.9，pyopencl 2026.1.3。
- 固定条件：精确离散伴随、`chpr=100`、7 炮、地表加双井、30 Hz Ricker、0.8 s、A 序列 `10/20/25/35/40/55 Hz`、`xi=0.1, beta=1, tikhonov_x=0.01`。三个 PCS 参数初值 `M0=(phi=0.30, cc=0.05, sw=0.20)`（全区域均匀），物理边界 `phi∈[0.06,0.65]`、`cc∈[0,0.5]`、`sw∈[0,1]`。
- **统一目标与正则**：阶段终点和各对照均使用统一完整目标 `J = J_data + 0.5 * (tikhonov_x / N_full) * Σ_k ||Δ_x(p_k/scale_k)||²`，其中 `N_full = 3 × nz × (nx-1) = 29700`（与三参数 A 组一致），不随活动参数个数变化。阶段终点的独立复算与运行记录差为 **0.0**（162 个阶段全部一致，`tables/stage_summary.csv` 的 `check_minus_saved` 最大 0.0）。
- **基准复核（A/10）**：`p4_baseline_A`（统一目标连续联合 10 次/段）与第二轮 P1、第三轮 part1_A 对比：6 段目标函数差 **0.0**；最终模型最大差：φ `2.3e-14`、C `7.6e-16`、Sw `6.2e-15`；逐段迭代/评估 `[10,10,10,10,10,10]` / `[11,12,11,12,11,11]`，总 60 次迭代/68 次评估，6 段均 `status=1`（达到上限），耗时 129.0 s（共享卡）。完整对比见 `reproduction_check.json`。

### 复跑命令

```bash
cd /polaris/home/hexc/code/PyFWIC
export PYTHONPATH="$PWD/src:$PWD/reproduction/monitoring_2023:$PWD/reproduction/monitoring_2023/checks"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYOPENCL_CTX=0:1
PY=/home1/hexc/miniforge3/envs/pyfwi/bin/python
D=reproduction/monitoring_2023/checks

run() { name=$1; shift; "$PY" "$D/round4_run.py" --out "runs/round4/$name" \
  --label "$name" --device 0:1 "$@"; }

# 0) 基准复核
run p4_baseline_A --stages "phi,cc,sw:10" --initial m0 --preconditioner original
# 1) 同初模分阶段反演与 only-Sw 对照
run p4_S1 --stages "phi:3;phi,cc:3;phi,cc,sw:4" --initial m0 --preconditioner original
run p4_S2 --stages "sw:3;phi,sw:3;phi,cc,sw:4" --initial m0 --preconditioner original
run p4_S3 --stages "phi,cc:3;sw:3;phi,cc,sw:4" --initial m0 --preconditioner original
run p4_S4 --stages "phi:3;cc:3;sw:4" --initial m0 --preconditioner original
run p4_S5 --stages "phi,cc,sw:3;phi,cc,sw:3;phi,cc,sw:4" --initial m0 --preconditioner original
run p4_only_sw_uniform --stages "sw:10" --initial m0 --preconditioner original
run p4_only_sw_truth --stages "sw:10" --initial truth_phi_cc_uniform_sw --preconditioner original
# 2) 初始模型敏感性（alpha>0 与 BG 均为真值辅助诊断）
run p4_alpha_010 --stages "phi,cc,sw:10" --initial alpha:0.1 --preconditioner original
run p4_alpha_025 --stages "phi,cc,sw:10" --initial alpha:0.25 --preconditioner original
run p4_alpha_050 --stages "phi,cc,sw:10" --initial alpha:0.5 --preconditioner original
run p4_alpha_075 --stages "phi,cc,sw:10" --initial alpha:0.75 --preconditioner original
run p4_bg_050 --stages "phi,cc,sw:10" --initial bg_alpha:0.5 --preconditioner original
run p4_bg_100 --stages "phi,cc,sw:10" --initial bg_alpha:1.0 --preconditioner original
# 3) 深部照明/参数尺度/近似 Hessian 对角预条件
run p4_precond_illum --stages "phi,cc,sw:10" --initial m0 --preconditioner illum
run p4_precond_paramscale --stages "phi,cc,sw:10" --initial m0 --preconditioner paramscale
run p4_precond_hessian --stages "phi,cc,sw:10" --initial m0 --preconditioner hessian

# 梯度一致性/方向导数检查
"$PY" "$D/round4_checks.py" --out reproduction/monitoring_2023/results_round4/checks.json --device 0:1
# 指标与分层梯度/更新/边界
"$PY" "$D/round4_metrics.py" --manifest reproduction/monitoring_2023/results_round4/manifest.json \
  --out reproduction/monitoring_2023/results_round4/tables --device 0:1
# alpha 敏感性与井中走时偏差
"$PY" "$D/round4_alpha_report.py" --manifest reproduction/monitoring_2023/results_round4/manifest.json \
  --out reproduction/monitoring_2023/results_round4 --device 0:1
# 图件与色标审计
"$PY" "$D/round4_figures.py" --manifest reproduction/monitoring_2023/results_round4/manifest.json \
  --tables reproduction/monitoring_2023/results_round4/tables --out reproduction/monitoring_2023/results_round4
```

大型观测/模型/阶段检查点保存在服务器 `runs/round4/`（未提交）；本目录提交表格、图件、审计、小 JSON 和报告。`manifest.json` 说明 17 个运行与诊断标记。

---

## 1. 同初模分阶段反演与 only-Sw 对照

### 1.1 分阶段 S1–S5 与重启对照

每个频段内按 3、3、4 次上限依次执行子阶段；子阶段间继承当前模型，冻结参数保持当时估计值（不填真值）；每段总迭代仍为 10 次。各组均 6 频段×3 阶段=18 个阶段，**全部 18 阶段 `status=1`（达到上限），无收敛/线搜索异常**；总迭代 60 次，实际评估与耗时如下（完整 18 阶段逐项见 `tables/stage_summary.csv`）。

| 组 | 阶段顺序 | 总评估 | 耗时 s | Sw 顶/中/深均值 | Sw 顶/中/深 RMSE | 全域 RMSE | 中心 RMSE | 六参数 NRMSE φ/C/Sw/Vp/Vs/ρ |
|---|---|---:|---:|---|---|---:|---:|---|
| A/10 基准 | φ,C,Sw 连续 10 | 68 | 129.0 | 0.2010/0.2045/0.1982 | 0.0080/0.2959/0.6019 | 0.3890 | 0.3896 | .661/.650/.648/.625/.621/.668 |
| S1 | φ → φ,C → φ,C,Sw | 86 | 173.4 | 0.2005/0.2012/0.1996 | 0.0039/0.2988/0.6005 | 0.3888 | 0.3890 | .655/.649/.648/.625/.619/.663 |
| S2 | Sw → φ,Sw → φ,C,Sw | 81 | 161.9 | 0.2041/0.2079/0.1970 | 0.0249/0.2942/0.6032 | 0.3896 | 0.3900 | .651/.649/.649/.627/.615/.663 |
| S3 | φ,C → Sw → φ,C,Sw | 79 | 154.5 | 0.1983/0.2058/0.1978 | 0.0298/0.2968/0.6024 | 0.3899 | 0.3899 | .651/.649/.650/.627/.615/.663 |
| S4 | φ → C → Sw | 82 | 164.3 | 0.2071/0.2112/0.1967 | 0.0364/0.2935/0.6036 | 0.3900 | 0.3903 | .648/.721/.650/.628/.615/.661 |
| S5 重启对照 | φ,C,Sw → 同 → 同 | 84 | 166.2 | 0.2007/0.2024/0.1991 | 0.0065/0.2977/0.6009 | 0.3889 | 0.3891 | .654/.649/.648/.626/.619/.663 |

10 Hz 段各阶段终点统一完整目标与 Sw 分层指标（全部阶段终点见 `tables/stage_summary.csv`、`tables/sw_layers_by_stage.csv`）：

| 组 | 10 Hz 阶段终点 统一目标 J | Sw 中层均值/RMSE | Sw 深层均值/RMSE | 阶段评估累计 |
|---|---|---:|---:|---:|
| A/10 | 0.031540 | 0.2007 / 0.2993 | 0.1995 / 0.6005 | 11 |
| S1 | 0.036608 → 0.033255 → 0.032477 | 0.2000→0.2000→0.2001 / ~0.300 | 0.2000 / ~0.600 | 4,7,12 |
| S2 | 0.036960 → 0.033708 → 0.033151 | 0.2005→0.2008→0.2008 / 0.2992 | 0.1996→0.1994→0.1993 / 0.6007 | 4,11,16 |
| S3 | 0.036591 → 0.036249 → 0.034643 | 0.2000→0.2000→0.2002 / 0.2998 | 0.2000→0.2000→0.1999 / 0.6001 | 4,8,13 |
| S4 | 0.036608 → 0.036150 → 0.035809 | 0.2000→0.2000→0.2011 / 0.2989 | 0.2000→0.2000→0.1992 / 0.6008 | 4,8,13 |
| S5 | 0.036444 → 0.032589 → 0.032003 | 0.2000→0.2004→0.2005 / 0.2996 | 0.2000→0.1997→0.1997 / 0.6003 | 4,11,16 |

- 所有分阶段组的 Sw 中层/深层均值仍停留在 0.20/0.20 附近（真值 0.50/0.80）；中层 RMSE 均 0.2935–0.2988（基准 0.2959），深层 RMSE 0.6005–0.6036（基准 0.6019）。**改变更新顺序或拆成 3+3+4 子阶段均未恢复深层/中层 Sw**。
- 与连续 A/10 相比，S5（每段同一全参数集重启 3/3/4 次）总评估 84 vs 68，Sw 顶层 RMSE 0.0065 vs 0.0080、中层 0.2977 vs 0.2959、深层 0.6009 vs 0.6019，差异很小；说明重启本身造成约 20 次额外线搜索评估和小幅数值变化，但没有改变深层失败的结论。S4 的 C-only 子阶段把 C 推到下界 0（全域 C 触界比例 **10.19%**，顶层 10.8%、中层 17.6%、深层 3.6%），显示短阶段单参数更新也会出现边界/串扰问题。
- 图：`figures/compare_Fig04_staged.png/pdf`、`compare_Fig05_staged.png/pdf`、`staged_10Hz_progress.png/pdf`、`convergence_staged.png/pdf`。

### 1.2 only-Sw 对照与梯度一致性

| 实验 | 初始 φ/C | 初始 Sw | 更新参数 | Sw 顶/中/深均值 | Sw 顶/中/深 RMSE | 全域 RMSE | 说明 |
|---|---|---|---:|---:|---:|---:|---|
| 正式三参数 A/10 | 均匀 M0 | 0.20 均匀 | φ,C,Sw | 0.2010/0.2045/0.1982 | 0.0080/0.2959/0.6019 | 0.3890 | 无真值辅助 |
| 第三轮 only-Sw（旧 active 正则） | 固定真值 | 0.20 均匀 | Sw | 0.2367/0.4460/0.3163 | 0.1204/0.1043/0.5073 | 0.3138 | 诊断；旧正则分母随 active 数变化 |
| 本轮 only-Sw（统一正则） | **固定真值** | 0.20 均匀 | Sw | 0.2372/0.4421/0.3121 | 0.1208/0.1049/0.5101 | 0.3155 | 诊断；与第三轮接近 |
| 本轮 only-Sw（均匀初值） | **固定均匀 M0** | 0.20 均匀 | Sw | 0.2525/0.3502/0.1847 | 0.1531/0.3693/0.6202 | 0.4260 | 无真值；Sw 触界 8.87%，图像出现 0/1 极值 |

- 对照表明：仅当 **φ/C 固定真值** 时 Sw-only 才能把中层 Sw 提升到 0.442（RMSE 0.105）、深层提升到 0.312（RMSE 0.510）；一旦 φ/C 固定在**均匀初值**（即使无真值辅助），Sw 更新被错误背景放大成饱和/噪声（中层均值 0.350 但 RMSE 0.369、深层 RMSE 0.620、8.87% 网格触及 Sw 边界，全域 RMSE 0.426 比三参数基准 0.389 更差）。因此“固定真值”和“正确背景”两者都对第三轮 only-Sw 的改善有贡献，不能单独归因于串扰。
- **初始 Sw 物理梯度一致性核对**（`checks.json`）：
  - 均匀 M0、10 Hz、同一统一目标/尺度下，联合反演与 only-Sw 的 Sw 物理梯度完全相同：最大绝对差 **0.0**、相对 L2 **0.0**、范数均为 0.008099303223370434（均匀 Sw 的水平正则梯度为 0）。
  - 为避免正则项在均匀 Sw 上退化，另在横向扰动状态 `0.7M0+0.3truth+` 正弦扰动上复核：统一正则 only-Sw 与联合反演 Sw 梯度最大绝对差 **2.7e-20**、相对 L2 **4.2e-18**；而第三轮旧 `active` 正则（分母随活动参数个数缩小 3 倍）与统一目标相差最大 6.4e-9、相对 L2 **5.5e-6**。确认 Round 3 only-Sw 的正则归一化与联合反演不完全一致，本轮统一目标已修正（数据梯度部分两者一致，差异仅来自正则项）。

---

## 2. 初始模型敏感性（truth-assisted 诊断单独列出）

`m_alpha = (1-alpha) M0 + alpha * m_true`（φ、C、Sw 三参数同时插值）；α=0 为正式基准（无真值），α>0 为真值辅助诊断，全部连续联合 A/10。下表同时给出初始/最终分层 RMSE、相对初模误差降幅、井中道走时偏差（中央第 4 炮、全部左/右井道；`xcorr_lag = t_obs - t_init`；30 Hz 半周期 16.7 ms）与初始深层负梯度对真实修正方向的余弦：

| α | Sw 中层 RMSE 初→末（降幅） | Sw 深层 RMSE 初→末（降幅） | 井中道 \|lag\| 中位/P95/超半周期（初始→最终） | 初始深层余弦 φ / C / Sw / 组合 |
|---:|---|---|---|---|
| 0（基准） | 0.3000→0.2959 (+1.37%) | 0.6000→0.6019 (-0.32%) | 19.0/92.0 ms/51.9% → 0.0/95.0 ms/32.8% | -0.212 / +0.144 / -0.290 / -0.166 |
| 0.10* | 0.2700→0.2655 (+1.68%) | 0.5400→0.5417 (-0.32%) | 17.0/83.0 ms/50.5% → 0.0/83.0 ms/30.4% | -0.220 / +0.138 / -0.295 / -0.167 |
| 0.25* | 0.2250→0.2200 (+2.23%) | 0.4500→0.4515 (-0.34%) | 14.0/69.0 ms/47.2% → 0.0/57.8 ms/25.3% | -0.172 / +0.056 / -0.257 / -0.134 |
| 0.50* | 0.1500→0.1442 (+3.87%) | 0.3000→0.2992 (+0.26%) | 10.0/47.0 ms/38.4% → 0.0/6.0 ms/2.2% | +0.134 / -0.257 / -0.026 / +0.045 |
| 0.75* | 0.0750→0.0718 (+4.21%) | 0.1500→0.1488 (+0.79%) | 5.0/24.0 ms/19.1% → 0.0/0.0 ms/0.0% | +0.516 / -0.553 / +0.348 / +0.251 |

`*` 为真值构造初模的诊断组。完整初始/最终 φ、C、Sw 三层 RMSE、六参数 NRMSE、井中道峰值差见 `tables/alpha_sensitivity.csv`、`tables/alpha_layer_rmse.csv`，图 `figures/alpha_sensitivity.png/pdf`。

- **不能只按最终 RMSE 排名**：最终 Sw 中层/深层 RMSE 随 α 从 0.296/0.602 降到 0.072/0.149，但主要因为初模本身已更接近真值；相对初模的降幅始终很小（中层 ≤4.21%，深层 ≤0.79%，且 α≤0.25 时深层 RMSE 略增）。α 越大，初始模型本身就满足更多数据（最终层均值也只是从初模 0.2+α·0.6/0.2+α·0.3 附近微移）；初模与真值的修正方向余弦在 α=0–0.25 仍为负/近零（深层 Sw -0.29→-0.26，φ -0.21→-0.17），α=0.5–0.75 才转正（φ/Sw 正、C 负）。井中道初模走时偏差随 α 明显下降（中位 19→5 ms，超半周期 52%→19%），但这同样来自初模更接近真值，并非反演对深层 Sw 的恢复。
- **BG 诊断（仅改善 φ、C 背景，Sw 始终从 0.20 起步，三参数均更新，真值辅助）**：

| 组 | 初始 φ/C 背景 | Sw 顶/中/深均值 | Sw 顶/中/深 RMSE | φ 深层 RMSE | C 深层 RMSE | 六参数 NRMSE φ/C/Sw/Vp/Vs/ρ | 末带统一目标比值（末/初） |
|---|---|---|---:|---:|---:|---:|---|---:|
| A/10 基准 | 均匀 M0 | 0.2010/0.2045/0.1982 | 0.0080/0.2959/0.6019 | 0.2060 | 0.1000 | .661/.650/.648/.625/.621/.668 | 0.371 |
| BG α=0.5* | φ/C 0.5 插值真值 | 0.2008/0.2058/0.1992 | 0.0059/0.2943/0.6009 | 0.1088 | 0.0500 | .344/.326/.647/.453/.435/.372 | 0.196 |
| BG α=1.0* | φ/C = 真值 | 0.1999/0.2033/0.2008 | 0.0023/0.2967/0.5992 | 0.0175 | 0.0002 | .090/.004/.646/.084/.190/.046 | 0.0032 |
| only-Sw 诊断（统一正则） | φ/C 固定真值 | 0.2372/0.4421/0.3121 | 0.1208/0.1049/0.5101 | 0.0000 | 0.0000 | 0/0/.526/.112/.021/.068 | 0.031 |

`*` 为真值辅助诊断。BG 结果表明：**仅改善 φ/C 背景但允许三参数共同更新时，Sw 仍停在 0.20 附近**（即使完成 99.7% 的末段目标下降，Sw 中层/深层 RMSE 仍 0.2967/0.5992，深层均值 0.2008）；同时 φ/C 会吸收残差（BG α=1 时 φ 深层偏离真值 0.0175、C 0.0002）。对比 only-Sw 固定 φ/C 真值可恢复 Sw，说明**背景改善和参数冻结两者缺一不可**；仅有正确背景而放开 φ/C 更新仍不足以恢复 Sw。

图：`figures/bg_diagnostics.png/pdf`、`figures/compare_Fig04_bg.png/pdf`、`compare_Fig05_bg.png/pdf`。

---

## 3. 深部照明、参数尺度与近似 Hessian 预条件

统一设置：均匀 M0、连续联合 A/10，各频段开始固定正对角尺度；变量变换 `p_k = coeff_k * D_k(z,x) * y`（`coeff_k=1`），边界同步变换 `y∈[lo/(coeff D), hi/(coeff D)]`，目标/梯度始终按变换后变量 `y` 返回；原始物理梯度另存于诊断表。方向导数抽查（`checks.json`）验证变换后目标梯度正确，没有把预条件方向当作原始梯度传给线搜索：

| 预条件 | 最佳 h | FD 与 g_y·v 相对误差 | 符号 | 稳定 h 区间 | 若误用 u 空间梯度相对误差 |
|---|---:|---:|---|---|---:|
| original | 0.03 | 8.0e-3 | 一致 | [3e-4, 3e-2] | 8.4e-4 |
| illum | 0.003 | 5.5e-3 | 一致 | [3e-4, 3e-2] | **5.78e-1** |
| paramscale | 0.01 | 8.4e-3 | 一致 | [3e-4, 3e-2] | 5.4e-2 |
| hessian | 0.01 | 1.0e-2 | 一致 | [3e-4, 3e-2] | 7.5e-2 |

预条件定义与权重记录：
- **illum（仅震源照明）**：`I(z,x)=Σ_s ∫_T (vx²+vz²) dt`（7 炮、内区 100×100、`chpr=100` 全时步）；令 `Î=I/mean(I)`，固定 `eps=0.01`，`w=1/sqrt(Î+eps)`，再除以中位数使 `median(w)=1`；`D_k = sqrt(weight_k) * w`（`weight=(1,0.1,1)`）。band1 的 `I_norm` 范围 0.366–23.9，`w` 范围 0.170–1.358；全频段 `D_sw` 范围 0.164–6.31（band1 顶/中/深层均值 0.688/1.004/1.228；逐频段见 `tables/precond_stats.csv`）。
- **paramscale（仅参数尺度归一化）**：按 PCS 边界全宽 `range=(0.59,0.5,1.0)` 归一化到几何均值 `0.6657`，标量因子 `s=(0.8863, 0.7511, 1.5022)`；`D_k=sqrt(weight_k)*s_k`，无空间变化。
- **hessian（近似 Hessian 对角）**：在频段起点用带 `ENERGY_BALANCING` 内核的 PyFWI 伪 Hessian 缓冲 `Glam/Gmu/Grho_precond`（前向波场时间积分项，零残差伴随读取；仅编译预条件项，返回梯度仍用 `energy_balancing=False` 原始伴随），通过 PCS→(λ,μ,ρ) 链式灵敏度平方映射到 PCS：`H_k=(∂λ/∂p_k)²H_λ+(∂μ/∂p_k)²H_μ+(∂ρ/∂p_k)²H_ρ`；`eps_h=0.01*mean(H_k)`，`w_k=1/sqrt(H_k+eps_h)` 再中位数归 1，`D_k=sqrt(weight_k)*w_k`。band1 的 `H` 范围与 `eps_h`：φ 7.9e-5–35.6、3.21e-4；C 1.09e-5–4.53、4.08e-5；Sw 4.37e-6–2.79、2.54e-5；对应 `w` 范围约 0.0042–1.37；全频段 `D_sw` 范围 0.0042–1.42（band1 顶/中/深层均值 0.511/1.011/1.195）。

| 方案 | 评估 | 耗时 s | Sw 顶/中/深均值 | Sw 顶/中/深 RMSE | Sw 中/深 std | 全域 RMSE | 六参数 NRMSE φ/C/Sw/Vp/Vs/ρ | 边界触及（φ/cc/sw） | 末带统一目标比值（末/初） |
|---|---:|---:|---|---|---|---:|---|---|---|---:|
| 原配置 A/10 | 68 | 129.0 | 0.2010/0.2045/0.1982 | 0.0080/0.2959/0.6019 | 0.0140/0.0088 | 0.3890 | .661/.650/.648/.625/.621/.668 | 0/0/0 | 0.371 |
| 仅照明 illum | 68 | 139.7 | 0.2000/0.2103/0.2018 | 0.0076/0.2913/0.6006 | 0.0304/0.0538 | 0.3874 | .705/.654/.646/.625/.653/.704 | 1.35%/.11%/.20% | 0.191 |
| 仅参数尺度 paramscale | 72 | 134.0 | 0.2025/0.2116/0.1954 | 0.0195/0.2907/0.6050 | 0.0368/0.0217 | 0.3898 | .658/.649/.650/.626/.619/.669 | 0/0/.14% | 0.376 |
| 仅近似 Hessian hessian | 68 | 77.9 | 0.1994/0.2107/0.2002 | 0.0094/0.2920/0.6014 | 0.0403/0.0447 | 0.3880 | .729/.654/.647/.625/.669/.722 | 2.05%/0/.02% | 0.136 |

逐层梯度/更新（统一目标物理梯度/变换后的优化器梯度，10 Hz 起始与最终 55 Hz 结束；完整见 `tables/gradient_layers_by_stage.csv`）：

| 方案/状态 | 参数 deep | g_phys | g_opt | cos | 更新 L2 | 深层边界比例 |
|---|---|---:|---:|---:|---:|---:|
| 基准 起始 10 Hz | φ / C / Sw | 4.85e-3 / 1.18e-3 / 1.04e-3 | 4.85e-3 / 3.73e-4 / 1.04e-3 | -0.21 / +0.14 / -0.29 | 0 / 0 / 0 | 0 |
| 基准 结束 55 Hz | φ / C / Sw | 2.03e-3 / 5.10e-4 / 6.52e-4 | 2.03e-3 / 1.61e-4 / 6.52e-4 | -0.13 / -0.00 / -0.11 | .183 / .0047 / .0569 | 0 |
| illum 结束 55 Hz | φ / C / Sw | 4.07e-3 / 7.51e-4 / 4.20e-4 | 9.09e-3 / 4.76e-4 / 7.32e-4 | -0.01 / -0.13 / +0.07 | 1.055 / .0652 / .384 | 3.57% / .31% / .57% |
| hessian 结束 55 Hz | φ / C / Sw | 4.21e-3 / 6.52e-4 / 2.20e-4 | 3.51e-3 / 2.58e-4 / 2.89e-4 | -0.04 / -0.15 / +0.00 | .705 / .0412 / .135 | 5.43% / 0 / .06% |

- 与验收阈值比较（均匀初模、三参数联合）：中层/深层 Sw RMSE 基准为 0.2959/0.6019。
  - **illum**：中层 0.2913、深层 0.6006 均略低于基准阈值，但顶层/其他参数和伪影明显恶化——深层 φ RMSE 0.2060→0.2234、Vs 0.5695→0.5942、ρ 0.5329→0.5750，六参数 NRMSE φ/C/Vs/ρ 全部变差；Sw 中层/深层标准差从 0.0140/0.0088 增至 0.0304/0.0538，φ 边界触及 1.35%、Sw 0.20%；末带目标降至 0.191（数据拟合改善）但模型恢复不成立。
  - **paramscale**：中层 0.2907 略降，深层 0.6050 变差，顶层 0.0195 明显变差；不满足同时改善。
  - **hessian**：中层 0.2920、深层 0.6014 略低于阈值，但顶层 0.0094 变差，深层 φ 0.2060→0.2288、Vs 0.5695→0.6060、ρ 0.5329→0.5846；六参数 NRMSE φ/Vs/ρ 变差；φ 边界触及 2.05%，Sw 标准差 0.0403/0.0447；末带目标降至 0.136，数据误差大幅下降但模型/伪影恶化。
- **判定**：三种单独方案都不满足“中层和深层 Sw RMSE 同时低于 0.2959/0.6019，且顶层、其他参数和弧形伪影没有明显恶化”的稳定收益标准；按计划“先单独测试，再组合有稳定收益的方案”，本轮**没有触发组合预条件实验**。数据拟合下降（尤其 hessian/illum）主要体现为噪声/其他参数恶化，不能当作真实模型恢复。
- 图：`figures/compare_Fig04_precond.png/pdf`、`compare_Fig05_precond.png/pdf`、`convergence_precond.png/pdf`、`precond_weights.png/pdf`、`precond_weight_maps_10Hz.png/pdf`。

---

## 4. 图件、色标审计与文件索引

- 逐组同色标 Fig.4/5：`figures/groups/<label>/Fig04.{png,pdf}`、`Fig05.{png,pdf}`、`audit.json`、`convergence.png`；分组并排：`compare_Fig04_{staged,only_sw,alpha,bg,precond}.{png,pdf}`、`compare_Fig05_*.{png,pdf}`；收敛：`convergence_{staged,only_sw,alpha,bg,precond}.{png,pdf}`、`staged_10Hz_progress.{png,pdf}`；初始敏感性：`alpha_sensitivity.{png,pdf}`、`bg_diagnostics.{png,pdf}`；预条件：`precond_weights.{png,pdf}`、`precond_weight_maps_10Hz.{png,pdf}`。
- 色标审计：`figure_panel_audit.csv`（17 组×6 面板=102 行，`actual_min, actual_max, limit_lo, limit_hi, clipped_fraction`，越界判定同 P1–P3 `arr<lo-1e-7|arr>hi+1e-7`）。示例：基准 A/10 φ [0.1006,0.6190] 越界 50.32%、Sw [0.1007,0.2911] 越界 50.38%、Vp [1.4743,3.2349] 越界 1.51%、Vs [0.8254,1.9354] 越界 13.99%、ρ [1.1269,2.4099] 越界 86.53%；illum φ [0.0600,0.6500] 越界 51.93%、Sw [0,0.7314] 越界 48.26%、Vp [1.3596,4.0131] 越界 7.65%；hessian φ [0.0600,0.6500] 越界 53.16%、Sw [0,0.6553] 越界 48.74%、Vp [1.3863,3.9219] 越界 15.41%；only-Sw uniform Sw [0,1.0] 越界 55.15%。完整值见 CSV 与各组 `audit.json`。
- 表格索引：`tables/final_overall.csv`（17 组最终指标/评估/耗时/边界）、`tables/stage_summary.csv`（162 阶段统一目标/迭代/评估/停止原因/耗时）、`tables/sw_layers_by_stage.csv`、`tables/parameter_metrics_by_stage.csv`、`tables/gradient_layers_by_stage.csv`（逐层梯度/更新/边界）、`tables/layer_rmse_init_final.csv`、`tables/profiles_sw_by_stage.csv`、`tables/final_profiles.csv`、`tables/alpha_sensitivity.csv`、`tables/alpha_layer_rmse.csv`、`tables/precond_stats.csv`、`checks.json`、`reproduction_check.json`、`manifest.json`。
- 服务器保留：`runs/round4/`（全部阶段/频段模型、观测、预条件权重图、日志；未加入 git）。前三轮结果目录未改动；未新增 Marmousi。

---

## 5. 结论（区分数据拟合、真实恢复与真值辅助诊断）

1. **基准可复核**：统一目标连续 A/10 与第二轮 P1/第三轮 A 组目标函数逐段差 0.0、最终模型最大误差 2.3e-14；所有阶段（共 162 个）均 `status=1` 达到迭代上限，无收敛/异常。
2. **同初模分阶段顺序本身不能恢复深层 Sw**：S1–S5 的中层/深层 Sw RMSE 仍为 0.2935–0.2988 / 0.6005–0.6036（基准 0.2959/0.6019）；S5 重启对照证明拆分优化器只增加约 16–18 次评估和很小数值变化，不改变结论。仅 S4 的 C-only 子阶段出现 10.19% C 边界饱和。
3. **参数串扰与背景/冻结作用分离**：固定真值 φ/C 的 only-Sw（统一正则）约复现第三轮结果（中层 0.442/0.105、深层 0.312/0.510）；但固定均匀初值 φ/C 的 only-Sw 反而恶化到中层 RMSE 0.369、深层 0.620、Sw 触界 8.87%；BG 诊断（φ/C 真值或 0.5 插值、Sw=0.2、三参数仍更新）中 Sw 仍停在 0.20（RMSE 0.294/0.601 与 0.297/0.599），同时 φ/C 轻微偏离真值并吸收残差。说明**正确背景与冻结 φ/C 两者皆必要**；真值辅助诊断只用于归因，不能替代正式复现结果。
4. **初始模型敏感性**：α=0–0.75 最终 RMSE 随 α 降低主要来自初模更接近真值；相对初模的误差降幅很小（Sw 中层 ≤4.2%、深层 ≤0.8%），α≤0.25 深层略变差；深层负梯度余弦在 α=0–0.25 对 Sw 仍为负（-0.29→-0.26）。井中道走时偏差随 α 下降（中位 19→5 ms）但同样主要是初模改善的结果。
5. **预条件**：照明/Hessian 对角预条件确实把数据目标压低（末带比值 0.371→0.191/0.136），并让中层/深层 Sw RMSE 略低于阈值（illum 0.2913/0.6006、hessian 0.2920/0.6014），但深层 φ/Vs/ρ、六参数 NRMSE、Sw 标准差与边界触及均明显恶化；paramscale 深层和顶层变差。**没有方案达到“稳定改善且其他参数/弧形伪影不明显恶化”的标准，故不组合同步预条件**。当前最可靠的结论是：仅增加迭代顺序/低通频段/预条件或只改善背景都不能让正式三参数联合反演恢复 Layered 深部 Sw；需先在诊断层面处理 φ–C–Sw 串扰与初始走时/深部照明，再考虑重新标定并扩展到 Marmousi。
