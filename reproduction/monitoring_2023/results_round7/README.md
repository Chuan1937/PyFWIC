# 第七轮：平滑初模、Vp 系数与真实反演增益（Layered, Mardan et al. 2023 复现）

- 对应 PR #2 评论 `issuecomment-8094944366`（基准提交 `4393a12`，分支 `reproduce/monitoring-2023`）；**保留前六轮，未合并 PR**。
- 本轮新增脚本：`reproduction/monitoring_2023/checks/round7_*.py`；结果目录：`results_round7/`（本轮结果未覆盖前六轮目录）。
- 数据快照：2026-12-27T15:28:39+08:00；调度清单 `jobs.json` 共 95 个 GPU 作业（matrix/migrate 92、monitor 3），另补 2 个简化算例（`simple_phi`/`simple_sw`，未列入 `jobs.json`）；实际完成 97 项（92+3+2），失败 0 个，未跑/待跑 0 个；详见第 5 节与 `tables/incomplete_or_failed.csv`、`tables/scheduler_status.csv`。
| 报告类别 | 已完成项（含相应时移/简化） |
|---|---|
| 论文均匀初模 | 14 |
| 真值辅助初模 | 76 |
| 手设趋势 | 4 |
| 额外低频 | 1 |
| 简化算例 | 2 |

- 分类说明：A/B 与均匀迁移/验证/ A 基线时移归入“论文均匀初模”；C–I 平滑真值辅助及 E/C 时移归入“真值辅助初模”；F 系列归“手设趋势”；5 Hz 额外低频迁移归“额外低频”；双层/浅层局部异常简化实验归“简化算例”。

## 0. 直接回答三个问题

### 问题 1：把 Sw 初模恢复为均匀 0.20 后，还能否恢复 0.5、0.8 两层？

**结论（不能）**：E（只给平滑 φ/C 背景、Sw 初值保持均匀 0.20，真值辅助初模）最终中层/深层 Sw 均值=0.204/0.201（目标 0.50/0.80），仍停留在 ~0.20，不能恢复 0.5、0.8 两层；其实际误差和迭代行为见以下数字。
- 分支补充：冻结 φ/C 仅更新 Sw 的结果：`E_s8_freeze_phicc` 的 Sw 中/深均值=0.440/0.326、RMSE=0.1205/0.5087; `T_phicc_freeze_sw0` 的 Sw 中/深均值=0.441/0.310、RMSE=0.1045/0.5116（`T_phicc_freeze_sw0` 是固定真实 φ/C 诊断上限；即便这样深层仍不能完全恢复）。

- `A_M0_c43`（论文均匀初模）：Sw 层均值(top/mid/deep)=0.201/0.204/0.198，Sw 层 RMSE=0.2959/0.6019，Sw NRMSE=0.6484，六参平均 NRMSE=0.6456。
- `E_s8_c43`（真值辅助初模）：Sw 层均值(top/mid/deep)=0.199/0.204/0.201，Sw 层 RMSE=0.2965/0.5988，Sw NRMSE=0.6457，六参平均 NRMSE=0.2033。
- `C_s8_c43`（真值辅助初模）：Sw 层均值(top/mid/deep)=0.224/0.501/0.773，Sw 层 RMSE=0.0735/0.0481，Sw NRMSE=0.0919，六参平均 NRMSE=0.0696。
- `G_s8_c43`（真值辅助初模）：Sw 层均值(top/mid/deep)=0.227/0.506/0.772，Sw 层 RMSE=0.0739/0.0497，Sw NRMSE=0.0948，六参平均 NRMSE=0.5016。
- `H_s8_c43`（真值辅助初模）：Sw 层均值(top/mid/deep)=0.199/0.203/0.201，Sw 层 RMSE=0.2975/0.5991，Sw NRMSE=0.6464，六参平均 NRMSE=0.2926。
- `I_s8_c43`（真值辅助初模）：Sw 层均值(top/mid/deep)=0.201/0.204/0.198，Sw 层 RMSE=0.2966/0.6020，Sw NRMSE=0.6487，六参平均 NRMSE=0.5807。
- 对照 E→C（补入 Sw 平滑层间趋势）：中层/深层 Sw 均值从 0.204/0.201 变为 0.501/0.773；这区分了“Sw 层间趋势初模信息”和“迭代从均匀 Sw 恢复”的贡献。

### 问题 2：4/3 修正与初模选择，哪个影响更大？

| 比较 | A | B | A 六参NRMSE | B 六参NRMSE | Δ(六参NRMSE) | A Sw中/深均值 | B Sw中/深均值 | A 30Hz统一J和 | B 30Hz统一J和 |
|---|---|---|---|---|---|---|---|---|---|
| 4/3 vs 0.75 (uniform M0, same 4/3 obs) | A_M0_c43 | B_M0_c075 | 0.6456 | 0.6608 | -0.0152 | 0.204/0.198 | 0.197/0.199 | 3.02e-01 | 2.27e+00 |
| 4/3 vs 0.75 (smooth sigma8, same 4/3 obs) | C_s8_c43 | D_s8_c075 | 0.0696 | 0.1967 | -0.1272 | 0.501/0.773 | 0.505/0.773 | 3.36e-03 | 2.75e+00 |
| 4/3 vs 0.75 self-consistent obs | A_M0_c43 | B_self075_obs075 | 0.6456 | 0.6473 | -0.0017 | 0.204/0.198 | 0.205/0.198 | 3.02e-01 | 3.55e-01 |
| 4/3 vs 0.75 self-consistent smooth | C_s8_c43 | D_s8_self075_obs075 | 0.0696 | 0.0733 | -0.0038 | 0.501/0.773 | 0.501/0.773 | 3.36e-03 | 9.89e-03 |
| 4/3 inv: 4/3 obs vs 0.75 obs (reverse mismatch, uniform M0) | A_M0_c43 | B_rev43_obs075 | 0.6456 | 0.6490 | -0.0034 | 0.204/0.198 | 0.204/0.199 | 3.02e-01 | 2.83e+00 |
| 4/3 inv: 4/3 obs vs 0.75 obs (reverse mismatch, smooth) | C_s8_c43 | D_s8_rev43_obs075 | 0.0696 | 0.1789 | -0.1093 | 0.501/0.773 | 0.499/0.772 | 3.36e-03 | 2.55e+00 |
| initial M0 vs smooth sigma8 (4/3) | A_M0_c43 | C_s8_c43 | 0.6456 | 0.0696 | 0.5760 | 0.204/0.198 | 0.501/0.773 | 3.02e-01 | 3.36e-03 |
| initial M0-smooth phi/C+uniform Sw vs smooth all | E_s8_c43 | C_s8_c43 | 0.2033 | 0.0696 | 0.1337 | 0.204/0.201 | 0.501/0.773 | 7.17e-03 | 3.36e-03 |
| uniform phi/C+smooth Sw vs smooth all | G_s8_c43 | C_s8_c43 | 0.5016 | 0.0696 | 0.4321 | 0.506/0.772 | 0.501/0.773 | 2.12e-01 | 3.36e-03 |
| uniform M0 vs smooth phi/C+uniform Sw | A_M0_c43 | E_s8_c43 | 0.6456 | 0.2033 | 0.4423 | 0.204/0.198 | 0.204/0.201 | 3.02e-01 | 7.17e-03 |
| hand trend vs uniform M0 | F_trend_c43 | A_M0_c43 | 0.3257 | 0.6456 | -0.3199 | 0.383/0.491 | 0.204/0.198 | 7.14e-02 | 3.02e-01 |

- 同一 4/3 观测下，均匀 M0 的 c=4/3 vs 0.75 六参平均 NRMSE 差约 0.0152；A→C（仅更换为平滑真值辅助初模）差约 0.5760。按六参 NRMSE 效应量比较，**初模选择更大**；同时注意平滑初模属于真值辅助，不能算均匀 M0 复现成功。
- 进一步在平滑 σ=8 初模上比较 c=4/3 vs 0.75（C vs D）：六参平均 NRMSE 0.0696 vs 0.1967，说明初模与 c 的效应需按同初模配对比较，不能混比不同观测的训练 J。
- 所有 c 对比均在统一 4/3、30 Hz 观测/统一目标上复评；自洽 0.75 观测+0.75 反演与反向失配组见第 2 节副表与 `tables/vp_and_initial_effect.csv`。

### 问题 3：扣掉第 0 步已有信息，迭代实际改善多少？

| run | Sw中RMSE 初→末 | Sw深RMSE 初→末 | 六参NRMSE 初→末 | 30Hz统一J和 初→末 | Sw更新-真值修正cos | φ cos | C cos |
|---|---|---|---|---|---|---|---|
| A_M0_c43 | 0.3000→0.2959 | 0.6000→0.6019 | 0.6407→0.6456 | 7.750e-01→3.024e-01 | -0.003 | 0.097 | -0.126 |
| B_M0_c075 | 0.3000→0.3032 | 0.6000→0.6015 | 0.6407→0.6608 | 7.750e-01→2.265e+00 | -0.074 | -0.027 | -0.036 |
| C_s8_c43 | 0.0764→0.0735 | 0.0490→0.0481 | 0.0991→0.0696 | 1.024e-01→3.362e-03 | 0.742 | 0.843 | -0.696 |
| D_s8_c075 | 0.0764→0.0723 | 0.0490→0.0480 | 0.0991→0.1967 | 1.024e-01→2.752e+00 | 0.086 | 0.150 | 0.030 |
| E_s8_c43 | 0.3000→0.2965 | 0.6000→0.5988 | 0.2109→0.2033 | 7.472e-01→7.165e-03 | 0.362 | 0.565 | -0.401 |
| G_s8_c43 | 0.0764→0.0739 | 0.0490→0.0497 | 0.5025→0.5016 | 8.452e-01→2.125e-01 | 0.155 | 0.177 | -0.199 |
| F_trend_c43 | 0.1248→0.1203 | 0.3121→0.3106 | 0.3493→0.3257 | 8.769e-01→7.138e-02 | 0.328 | 0.479 | -0.458 |
| H_s8_c43 | 0.3000→0.2975 | 0.6000→0.5991 | 0.3053→0.2926 | 4.142e-01→5.624e-03 | 0.276 | 0.724 | -0.471 |
| I_s8_c43 | 0.3000→0.2966 | 0.6000→0.6020 | 0.5748→0.5807 | 7.855e-01→3.217e-01 | -0.020 | 0.077 | -0.097 |
| F_half_c43 | 0.2112→0.2048 | 0.4554→0.4566 | 0.4944→0.4955 | 8.086e-01→1.882e-01 | 0.090 | 0.204 | -0.225 |
| F_1p5_c43 | 0.0536→0.0518 | 0.1736→0.1716 | 0.2194→0.1656 | 1.100e+00→1.168e-02 | 0.567 | 0.791 | -0.688 |
| F_phicc_c43 | 0.3000→0.2947 | 0.6000→0.6005 | 0.4215→0.4241 | 8.018e-01→1.624e-01 | 0.128 | 0.256 | -0.265 |

- 由上表可见，若初模本身已包含真值平滑信息（C/E/G 等），第 0 步误差已经很小（尤其 C），迭代主要降低数据目标（初始→最终统一 J 变化），对真值误差的边际改善需按绝对值而非相对比值看；完整逐参数初始/最终 RMSE、差值、更新-真值修正夹角见 `tables/step0_vs_final.csv`。
- 检测到“数据目标 J 下降但 Sw 中/深层 RMSE 相对上一频段变差”的频段记录（167 条，涉及 49 个 run），逐条列于 `tables/dataJ_down_sw_worse_bands.csv`；典型例子：A_M0_c43 @ 10 Hz（Δ中RMSE=-0.0007，Δ深RMSE=0.0005）; A_M0_c43 @ 20 Hz（Δ中RMSE=-0.0013，Δ深RMSE=0.0004）; A_M0_c43 @ 25 Hz（Δ中RMSE=-0.0009，Δ深RMSE=0.0004）; A_M0_c43 @ 35 Hz（Δ中RMSE=-0.0004，Δ深RMSE=0.0002）; A_M0_c43 @ 40 Hz（Δ中RMSE=-0.0007，Δ深RMSE=0.0003）; A_M0_c43 @ 55 Hz（Δ中RMSE=-0.0001，Δ深RMSE=0.0001）; B_M0_c075 @ 10 Hz（Δ中RMSE=0.0006，Δ深RMSE=0.0001）; B_M0_c075 @ 20 Hz（Δ中RMSE=0.0011，Δ深RMSE=0.0004）。
- 六参平均 NRMSE 相对第 0 步下降的组：C_s8_c43 0.0991→0.0696; E_s8_c43 0.2109→0.2033; G_s8_c43 0.5025→0.5016; F_trend_c43 0.3493→0.3257; H_s8_c43 0.3053→0.2926; F_1p5_c43 0.2194→0.1656（仍须同时看 Sw 层均值/RMSE 及初模是否真值辅助）。
- 六参平均 NRMSE 相对第 0 步**未下降或变差**的组：A_M0_c43 0.6407→0.6456; B_M0_c075 0.6407→0.6608; D_s8_c075 0.0991→0.1967; I_s8_c43 0.5748→0.5807; F_half_c43 0.4944→0.4955; F_phicc_c43 0.4215→0.4241；这些组数据目标虽下降，但参数真值误差并未改善，不能仅凭训练 J 下降判定反演增益。

## 1. 预检查、Vp 系数链与设备核验

- **设备与进程核验**：`nvidia-smi` 计算进程快照：预检查快照未列出其他计算进程（初始运行时两张卡曾被外部 jiangdx 进程占用，见事件表）。本轮未终止任何外部进程，仅按单卡约定使用单个 A10；最终预检查重跑于 OpenCL `0:1`（物理卡 1），所有作业以 `taskset -c 0-31` 限制 CPU 核，`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`。所选平台/设备记录：{'arg': '0:1', 'name': 'NVIDIA A10', 'platform': 'NVIDIA CUDA', 'memory_bytes': 23684841472}。
- **设备切换记录**：按用户指示“使用卡1吧，卡0现在负载很大”，停止卡0上正在运行的作业并保留检查点、将调度器 `--device` 改为 `0:1`（OpenCL 第二张 NVIDIA A10，即物理卡 1）后续跑；OpenCL `1:0` 实为 Intel CPU 平台，未用于后续作业。事件表：2026-12-26T22:10:00+08:00 `initial_device_audit` → `0:0`; 2026-12-26T22:30:38+08:00 `scheduler_start_on_card0` → `0:0`; 2026-12-26T22:38:00+08:00 `user_instruction_switch_card1` → `0:1`; 2026-12-27T12:01:37+08:00 `scheduler_restart_clean_on_card1` → `0:1`; 2026-12-27T12:02:55+08:00 `C_s8_rerun_complete_on_card1` → `0:1`。
- **PCS→DV 链式检查**（`round5_pcs_chain.py`）：
| 分支 c | vp_mu_coeff | 链式最大相对误差 |
|---|---|---|
| 0.75 | 0.750000 | 6.074e-11 |
| 4/3 | 1.333333 | 1.999e-10 |

- **完整统一目标方向导数检查**（含数据项+统一横向 Tikhonov，在平滑 σ=8 初模上分别用对应 c 生成的 30 Hz 观测）：
| c 分支 | 符号全部一致 | h≤3e-3 最大相对差 | 最佳相对差 | 最佳参数 | 最佳 h |
|---|---|---|---|---|---|
| 4/3 | True | 1.745e-02 | 4.015e-04 | sw | 1.0e-03 |
| 0.75 | True | 2.832e-02 | 7.847e-05 | cc | 3.0e-04 |

  注：h=1e-2 时随机 ±1 大方向扰动已进入明显非线性区，部分参数相对差增大（4/3 最大 6.4%，0.75 最大 31%）；小步长符号全部正确、最佳相对差约 1e-3–1e-4，符合 float32 正演精度。
- **第五轮 A 基准复核**：新观测与旧缓存 `runs/round5/cache/obs_f30_t0.8_c7e4...npz` 最大绝对差=0.0（bit_equal=True）；10 Hz 初始统一目标=0.03931875224515626，与参考 `0.0393187522451572` 差 9.368e-16。
  复用第五轮基准最终模型（SHA `d23b42ef0cc5fa81...`）复评：Sw 层均值=0.2010/0.2045/0.1982，Sw 层 RMSE=0.0080/0.2959/0.6019，六参数平均 NRMSE=0.6456；与已交付基准一致。
- **第六轮 1×10 可复用检查点**：`runs/round6-main/A30_1x10_lbfgs_eqcost/pcs_baseline/final.npz` SHA `0b3c4478740ca5d2...`，配置=1x10@10 / 100 次 L-BFGS-B，uniform M0、unknown interfaces，仅用于均匀初模迁移。

### 1.1 Marmousi Fig. 11 CPU 小检查

| c | Vp 最大变化 | Vs 最大变化 | ρ 最大变化 | 论文图注 |
|---|---|---|---|---|
| 4/3 | 3.7064% | 3.0462% | 5.8249% | 6.20% / 2.31% / 4.46% |
| 0.75 | 4.7511% | 3.0462% | 5.8249% | 6.20% / 2.31% / 4.46% |

- 默认 ρgas=100 kg/m³ 时 4/3 得 3.706/3.046/5.825%，0.75 得 4.751/3.046/5.825%，与评论参考一致；论文图注 6.20/2.31/4.46% 仍不能由 Table 1 默认参数对齐。
- 改变 c 仅改变 Vp（Vs、ρ 数组差值**严格为 0**）；ρgas=300 kg/m³ 仅作敏感性对照，未修改 Table 1 或宣称确定作者参数。
- 原始极值、位置、A1/A2 储层分区极值、论文固定色标上限与实际极值/裁切比例见 `tables/marmousi_fig11_audit.csv` 与图 `figures/marmousi_fig11_audit.png`（色标固定 0–6.2 / 0–2.31 / 0–4.46%，图中实际极值另列标题）。

## 2. 主矩阵：论文均匀初模、真值辅助平滑初模与手设趋势

固定条件：Layered 100×100、dh=10 m、t=0.8 s、7 炮、地表+双井 288 道、chpr=100、30 Hz Ricker、低通 10/20/25/35/40/55 Hz、每段每块最多 10 次 L-BFGS-B、xi=0.1、beta=1、统一横向 Tikhonov 0.01、全二维 30000 个 PCS 控制量。下表全部为反演最终模型在统一 4/3、30 Hz 观测上的事后指标；“30Hz J末/初”为六个截止频率统一目标和之比（非同一初值不可横向比较时看相对改善）。

### 2.1 A–I 与手设趋势
| run | 类别 | 初模/类别 | inv c | obs c | Sw RMSE 顶/中/深 | Sw 均值 顶/中/深 | Sw NRMSE | 六参NRMSE | 30Hz J末 | J末/初 | 迭代/前向+伴随 | 秒 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_M0_c43 | 论文均匀初模 | M0 | 1.333 | 1.333 | 0.008/0.296/0.602 | 0.20/0.20/0.20 | 0.6484 | 0.6456 | 3.024e-01 | 0.390 | 60/80+68 | 144.9 |
| B_M0_c075 | 论文均匀初模 | M0 | 0.75 | 1.333 | 0.025/0.303/0.601 | 0.21/0.20/0.20 | 0.6510 | 0.6608 | 2.265e+00 | 2.923 | 60/82+70 | 139.9 |
| C_s8_c43 | 真值辅助初模 | smooth | 1.333 | 1.333 | 0.044/0.073/0.048 | 0.22/0.50/0.77 | 0.0919 | 0.0696 | 3.362e-03 | 0.033 | 60/80+68 | 74.6 |
| D_s8_c075 | 真值辅助初模 | smooth | 0.75 | 1.333 | 0.054/0.072/0.048 | 0.24/0.51/0.77 | 0.0966 | 0.1967 | 2.752e+00 | 26.887 | 60/85+73 | 25.7 |
| E_s8_c43 | 真值辅助初模 | smooth_sw_uniform | 1.333 | 1.333 | 0.004/0.297/0.599 | 0.20/0.20/0.20 | 0.6457 | 0.2033 | 7.165e-03 | 0.010 | 60/82+70 | 76.6 |
| G_s8_c43 | 真值辅助初模 | uniform_phicc_smooth_sw | 1.333 | 1.333 | 0.048/0.074/0.050 | 0.23/0.51/0.77 | 0.0948 | 0.5016 | 2.125e-01 | 0.251 | 60/78+66 | 73.5 |
| F_trend_c43 | 手设趋势 | trend | 1.333 | 1.333 | 0.070/0.120/0.311 | 0.26/0.38/0.49 | 0.3318 | 0.3257 | 7.138e-02 | 0.081 | 60/79+67 | 74.4 |
| H_s8_c43 | 真值辅助初模 | smooth_phi_only | 1.333 | 1.333 | 0.004/0.298/0.599 | 0.20/0.20/0.20 | 0.6464 | 0.2926 | 5.624e-03 | 0.014 | 60/81+69 | 75.5 |
| I_s8_c43 | 真值辅助初模 | smooth_cc_only | 1.333 | 1.333 | 0.008/0.297/0.602 | 0.20/0.20/0.20 | 0.6487 | 0.5807 | 3.217e-01 | 0.410 | 60/78+66 | 73.6 |
| F_half_c43 | 手设趋势 | trend | 1.333 | 1.333 | 0.036/0.205/0.457 | 0.23/0.30/0.34 | 0.4865 | 0.4955 | 1.882e-01 | 0.233 | 60/81+69 | 78.3 |
| F_1p5_c43 | 手设趋势 | trend | 1.333 | 1.333 | 0.104/0.052/0.172 | 0.29/0.47/0.64 | 0.2047 | 0.1656 | 1.168e-02 | 0.011 | 60/86+74 | 80.6 |
| F_phicc_c43 | 手设趋势 | trend | 1.333 | 1.333 | 0.006/0.295/0.600 | 0.20/0.21/0.20 | 0.6466 | 0.4241 | 1.624e-01 | 0.203 | 60/78+66 | 73.0 |

### 2.2 C/D/E/G σ 全档（σ=2,4,6,8,10,15,20）
| run | 类别 | 初模/类别 | inv c | obs c | Sw RMSE 顶/中/深 | Sw 均值 顶/中/深 | Sw NRMSE | 六参NRMSE | 30Hz J末 | J末/初 | 迭代/前向+伴随 | 秒 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C_s2_c43 | 真值辅助初模 | smooth | 1.333 | 1.333 | 0.021/0.036/0.023 | 0.21/0.50/0.79 | 0.0448 | 0.0311 | 6.490e-04 | 0.032 | 60/83+71 | 77.2 |
| C_s4_c43 | 真值辅助初模 | smooth | 1.333 | 1.333 | 0.030/0.052/0.034 | 0.21/0.50/0.79 | 0.0644 | 0.0440 | 1.469e-03 | 0.033 | 60/81+69 | 75.4 |
| C_s6_c43 | 真值辅助初模 | smooth | 1.333 | 1.333 | 0.038/0.064/0.042 | 0.22/0.50/0.78 | 0.0796 | 0.0578 | 2.287e-03 | 0.032 | 60/82+70 | 76.8 |
| C_s8_c43 | 真值辅助初模 | smooth | 1.333 | 1.333 | 0.044/0.073/0.048 | 0.22/0.50/0.77 | 0.0919 | 0.0696 | 3.362e-03 | 0.033 | 60/80+68 | 74.6 |
| C_s10_c43 | 真值辅助初模 | smooth | 1.333 | 1.333 | 0.050/0.079/0.054 | 0.23/0.50/0.77 | 0.1012 | 0.0788 | 4.157e-03 | 0.029 | 60/79+67 | 73.8 |
| C_s15_c43 | 真值辅助初模 | smooth | 1.333 | 1.333 | 0.063/0.080/0.069 | 0.25/0.50/0.75 | 0.1168 | 0.0940 | 5.940e-03 | 0.017 | 60/79+67 | 75.0 |
| C_s20_c43 | 真值辅助初模 | smooth | 1.333 | 1.333 | 0.079/0.071/0.086 | 0.27/0.50/0.73 | 0.1324 | 0.1040 | 5.459e-03 | 0.007 | 60/85+73 | 79.5 |
| D_s2_c075 | 真值辅助初模 | smooth | 0.75 | 1.333 | 0.033/0.035/0.023 | 0.22/0.50/0.79 | 0.0511 | 0.1782 | 2.714e+00 | 134.752 | 60/82+70 | 78.1 |
| D_s4_c075 | 真值辅助初模 | smooth | 0.75 | 1.333 | 0.041/0.051/0.034 | 0.23/0.50/0.79 | 0.0697 | 0.1849 | 2.748e+00 | 61.318 | 60/84+72 | 78.7 |
| D_s6_c075 | 真值辅助初模 | smooth | 0.75 | 1.333 | 0.048/0.063/0.041 | 0.23/0.51/0.78 | 0.0841 | 0.1903 | 2.729e+00 | 38.714 | 60/84+72 | 78.9 |
| D_s8_c075 | 真值辅助初模 | smooth | 0.75 | 1.333 | 0.054/0.072/0.048 | 0.24/0.51/0.77 | 0.0966 | 0.1967 | 2.752e+00 | 26.887 | 60/85+73 | 25.7 |
| D_s10_c075 | 真值辅助初模 | smooth | 0.75 | 1.333 | 0.060/0.078/0.054 | 0.25/0.51/0.77 | 0.1060 | 0.2015 | 2.756e+00 | 18.918 | 60/85+73 | 79.5 |
| D_s15_c075 | 真值辅助初模 | smooth | 0.75 | 1.333 | 0.074/0.078/0.069 | 0.26/0.51/0.75 | 0.1222 | 0.2077 | 2.744e+00 | 7.999 | 60/86+74 | 80.4 |
| D_s20_c075 | 真值辅助初模 | smooth | 0.75 | 1.333 | 0.090/0.070/0.086 | 0.28/0.51/0.73 | 0.1387 | 0.2146 | 2.717e+00 | 3.658 | 60/81+69 | 75.8 |
| E_s2_c43 | 真值辅助初模 | smooth_sw_uniform | 1.333 | 1.333 | 0.003/0.297/0.599 | 0.20/0.20/0.20 | 0.6460 | 0.1855 | 4.174e-03 | 0.006 | 60/79+67 | 74.0 |
| E_s4_c43 | 真值辅助初模 | smooth_sw_uniform | 1.333 | 1.333 | 0.004/0.297/0.599 | 0.20/0.20/0.20 | 0.6459 | 0.1908 | 4.983e-03 | 0.007 | 60/78+66 | 72.5 |
| E_s6_c43 | 真值辅助初模 | smooth_sw_uniform | 1.333 | 1.333 | 0.004/0.297/0.599 | 0.20/0.20/0.20 | 0.6458 | 0.1970 | 5.953e-03 | 0.008 | 60/80+68 | 76.1 |
| E_s8_c43 | 真值辅助初模 | smooth_sw_uniform | 1.333 | 1.333 | 0.004/0.297/0.599 | 0.20/0.20/0.20 | 0.6457 | 0.2033 | 7.165e-03 | 0.010 | 60/82+70 | 76.6 |
| E_s10_c43 | 真值辅助初模 | smooth_sw_uniform | 1.333 | 1.333 | 0.004/0.296/0.599 | 0.20/0.20/0.20 | 0.6456 | 0.2084 | 7.690e-03 | 0.011 | 60/80+68 | 74.8 |
| E_s15_c43 | 真值辅助初模 | smooth_sw_uniform | 1.333 | 1.333 | 0.005/0.296/0.598 | 0.20/0.20/0.20 | 0.6455 | 0.2187 | 9.148e-03 | 0.013 | 60/79+67 | 73.6 |
| E_s20_c43 | 真值辅助初模 | smooth_sw_uniform | 1.333 | 1.333 | 0.005/0.297/0.598 | 0.20/0.20/0.20 | 0.6453 | 0.2298 | 1.029e-02 | 0.014 | 60/81+69 | 76.0 |
| G_s2_c43 | 真值辅助初模 | uniform_phicc_smooth_sw | 1.333 | 1.333 | 0.024/0.038/0.025 | 0.21/0.51/0.79 | 0.0479 | 0.4930 | 2.193e-01 | 0.258 | 60/79+67 | 74.1 |
| G_s4_c43 | 真值辅助初模 | uniform_phicc_smooth_sw | 1.333 | 1.333 | 0.033/0.053/0.035 | 0.21/0.51/0.79 | 0.0674 | 0.4965 | 2.173e-01 | 0.255 | 60/79+67 | 76.4 |
| G_s6_c43 | 真值辅助初模 | uniform_phicc_smooth_sw | 1.333 | 1.333 | 0.041/0.065/0.043 | 0.22/0.51/0.78 | 0.0826 | 0.4992 | 2.173e-01 | 0.256 | 60/83+71 | 78.4 |
| G_s8_c43 | 真值辅助初模 | uniform_phicc_smooth_sw | 1.333 | 1.333 | 0.048/0.074/0.050 | 0.23/0.51/0.77 | 0.0948 | 0.5016 | 2.125e-01 | 0.251 | 60/78+66 | 73.5 |
| G_s10_c43 | 真值辅助初模 | uniform_phicc_smooth_sw | 1.333 | 1.333 | 0.053/0.080/0.056 | 0.23/0.51/0.76 | 0.1043 | 0.5040 | 2.237e-01 | 0.266 | 60/81+69 | 76.0 |
| G_s15_c43 | 真值辅助初模 | uniform_phicc_smooth_sw | 1.333 | 1.333 | 0.067/0.080/0.071 | 0.25/0.51/0.75 | 0.1204 | 0.5079 | 2.410e-01 | 0.290 | 60/80+68 | 75.2 |
| G_s20_c43 | 真值辅助初模 | uniform_phicc_smooth_sw | 1.333 | 1.333 | 0.084/0.072/0.088 | 0.27/0.51/0.72 | 0.1369 | 0.5114 | 2.136e-01 | 0.254 | 60/79+67 | 74.5 |

### 2.3 0.75 / 4/3 Vp 系数副表：自洽 0.75 与反向失配组
| run | 类别 | 初模/类别 | inv c | obs c | Sw RMSE 顶/中/深 | Sw 均值 顶/中/深 | Sw NRMSE | 六参NRMSE | 30Hz J末 | J末/初 | 迭代/前向+伴随 | 秒 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B_self075_obs075 | 论文均匀初模 | M0 | 0.75 | 0.75 | 0.013/0.296/0.603 | 0.20/0.20/0.20 | 0.6491 | 0.6473 | 3.554e-01 | 0.459 | 60/78+66 | 77.1 |
| B_rev43_obs075 | 论文均匀初模 | M0 | 1.333 | 0.75 | 0.023/0.296/0.601 | 0.19/0.20/0.20 | 0.6480 | 0.6490 | 2.834e+00 | 3.657 | 60/79+67 | 75.2 |
| D_s8_self075_obs075 | 真值辅助初模 | smooth | 0.75 | 0.75 | 0.042/0.072/0.048 | 0.22/0.50/0.77 | 0.0898 | 0.0733 | 9.891e-03 | 0.097 | 60/81+69 | 77.4 |
| D_s8_rev43_obs075 | 真值辅助初模 | smooth | 1.333 | 0.75 | 0.057/0.076/0.049 | 0.22/0.50/0.77 | 0.1008 | 0.1789 | 2.551e+00 | 24.923 | 60/84+72 | 78.8 |

- **0.75 链 vs 4/3 链**：反演前向/伴随链均显式使用对应 c；主表所有训练观测统一为 4/3 生成的 30 Hz 数据；副表 `B/D_self075_obs075` 用 0.75 生成观测并由 0.75 反演，`B/D_rev43_obs075` 是 4/3 反演配 0.75 观测的反向失配组；全部最终模型另用统一 4/3、30 Hz 观测和统一目标复评（`tables/unified_30hz_eval.csv`），不直接比较不同观测下的训练 J。
- **真值辅助说明**：C–I、alpha/const、破坏试验和初始化方式对照的初模均由基线真值 PCS 做深度高斯平滑（或 DV 平滑后拟合）得到，属于真值辅助初模；只有 A/B/F、均匀迁移与验证组不使用真值初模（F 为手设线性趋势先验）。所有反演仍只使用未知层界 PCS 网格，三参数同时参与（冻结/分块实验依配置显式记录）。

### 2.4 第 0 步（零迭代对照）与逐步误差

| run | 第0步 Sw 中/深 RMSE | 第0步 六参NRMSE | 第0步 30Hz统一J和 | 最终 Sw 中/深 RMSE | 最终 六参NRMSE | 最终 30Hz统一J和 |
|---|---|---|---|---|---|---|
| A_M0_c43 | 0.3000/0.6000 | 0.6407 | 7.750e-01 | 0.2959/0.6019 | 0.6456 | 3.024e-01 |
| B_M0_c075 | 0.3000/0.6000 | 0.6407 | 7.750e-01 | 0.3032/0.6015 | 0.6608 | 2.265e+00 |
| C_s8_c43 | 0.0764/0.0490 | 0.0991 | 1.024e-01 | 0.0735/0.0481 | 0.0696 | 3.362e-03 |
| D_s8_c075 | 0.0764/0.0490 | 0.0991 | 1.024e-01 | 0.0723/0.0480 | 0.1967 | 2.752e+00 |
| E_s8_c43 | 0.3000/0.6000 | 0.2109 | 7.472e-01 | 0.2965/0.5988 | 0.2033 | 7.165e-03 |
| G_s8_c43 | 0.0764/0.0490 | 0.5025 | 8.452e-01 | 0.0739/0.0497 | 0.5016 | 2.125e-01 |
| F_trend_c43 | 0.1248/0.3121 | 0.3493 | 8.769e-01 | 0.1203/0.3106 | 0.3257 | 7.138e-02 |
| H_s8_c43 | 0.3000/0.6000 | 0.3053 | 4.142e-01 | 0.2975/0.5991 | 0.2926 | 5.624e-03 |
| I_s8_c43 | 0.3000/0.6000 | 0.5748 | 7.855e-01 | 0.2966/0.6020 | 0.5807 | 3.217e-01 |
| F_half_c43 | 0.2112/0.4554 | 0.4944 | 8.086e-01 | 0.2048/0.4566 | 0.4955 | 1.882e-01 |
| F_1p5_c43 | 0.0536/0.1736 | 0.2194 | 1.100e+00 | 0.0518/0.1716 | 0.1656 | 1.168e-02 |
| F_phicc_c43 | 0.3000/0.6000 | 0.4215 | 8.018e-01 | 0.2947/0.6005 | 0.4241 | 1.624e-01 |

完整各组（含所有 σ、分支）第 0 步指标和原始数值见 `tables/zero_iteration.csv`；每组初模与最终的逐参数 RMSE 差值、相对改善、更新与真值修正方向夹角见 `tables/step0_vs_final.csv`；初始模型中心剖面图见 `initial_profiles/<run>.png`（每配置独立纵剖面）。

## 3. 分支实验、迁移与验证

### 3.1 Sw 初值 alpha / 常数与固定平滑背景
| run | 类别 | Sw中初始均值 | Sw中最终均值 | Sw深最终均值 | Sw中RMSE | Sw深RMSE | 六参NRMSE |
|---|---|---|---|---|---|---|---|
| C_s8_c43 | truth_assisted | 0.500 | 0.501 | 0.773 | 0.0735 | 0.0481 | 0.0696 |
| E_s8_c43 | truth_assisted | 0.200 | 0.204 | 0.201 | 0.2965 | 0.5988 | 0.2033 |
| alpha_sw_0p1 | truth_assisted_branch | 0.230 | 0.233 | 0.258 | 0.2668 | 0.5416 | 0.1854 |
| alpha_sw_0p25 | truth_assisted_branch | 0.275 | 0.278 | 0.344 | 0.2228 | 0.4559 | 0.1599 |
| alpha_sw_0p5 | truth_assisted_branch | 0.350 | 0.352 | 0.487 | 0.1521 | 0.3135 | 0.1221 |
| alpha_sw_0p75 | truth_assisted_branch | 0.425 | 0.426 | 0.630 | 0.0915 | 0.1725 | 0.0893 |
| const_sw_0p35 | truth_assisted_branch | 0.350 | 0.352 | 0.351 | 0.1482 | 0.4490 | 0.1651 |
| const_sw_0p50 | truth_assisted_branch | 0.500 | 0.500 | 0.501 | 0.0035 | 0.2993 | 0.1653 |
| const_sw_0p65 | truth_assisted_branch | 0.650 | 0.649 | 0.651 | 0.1492 | 0.1495 | 0.1985 |
| const_sw_mean | truth_assisted_branch | 0.494 | 0.495 | 0.495 | 0.0065 | 0.3053 | 0.1641 |

### 3.2 冻结 φ/C、块交替与更新顺序（E/C）
| run | 类别 | 权重 | Sw中RMSE | Sw深RMSE | Sw中均值 | Sw深均值 | 六参NRMSE |
|---|---|---|---|---|---|---|---|
| E_s8_c43 | truth_assisted | raw | 0.2965 | 0.5988 | 0.204 | 0.201 | 0.2033 |
| E_s8_freeze_phicc | truth_assisted_branch | raw | 0.1205 | 0.5087 | 0.440 | 0.326 | 0.1847 |
| E_s8_sw_then_joint | truth_assisted_branch | raw | 0.2840 | 0.5948 | 0.217 | 0.205 | 0.2036 |
| E_s8_alternate | truth_assisted_branch | raw | 0.2968 | 0.5985 | 0.203 | 0.202 | 0.2108 |
| E_s8_phicc_then_sw | truth_assisted_branch | raw | 0.2969 | 0.5959 | 0.204 | 0.204 | 0.2068 |
| C_s8_c43 | truth_assisted | raw | 0.0735 | 0.0481 | 0.501 | 0.773 | 0.0696 |
| C_s8_freeze_phicc | truth_assisted_branch | raw | 0.1009 | 0.0455 | 0.536 | 0.801 | 0.0970 |
| C_s8_alternate | truth_assisted_branch | raw | 0.0728 | 0.0480 | 0.501 | 0.773 | 0.0838 |
| T_phicc_freeze_sw0 | truth_assisted_background_diagnostic | raw | 0.1045 | 0.5116 | 0.441 | 0.310 | 0.1215 |

- `T_phicc_freeze_sw0` 是“固定真实 φ/C 背景、仅更新 Sw”的诊断上限（真值辅助），Sw 均值=0.441/0.310，Sw RMSE=0.1045/0.5116；它与固定平滑 φ/C 的 E_s8_freeze_phicc 严格区分，不当作均匀初模结果。

### 3.3 强平滑破坏试验（σ=8/15 深度错移、幅值缩放、界面加宽、低频扰动）
| run | 类别 | 初模描述 | Sw顶RMSE | Sw中RMSE | Sw深RMSE | 六参NRMSE |
|---|---|---|---|---|---|---|
| C_s15_shift_m10 | truth_assisted_destruction | smooth baseline sigma=15 mode=reflect, depth shift=-10 cells (nearest edge fill, | 0.1208 | 0.1229 | 0.0292 | 0.1198 |
| C_s15_shift_m3 | truth_assisted_destruction | smooth baseline sigma=15 mode=reflect, depth shift=-3 cells (nearest edge fill,  | 0.0785 | 0.0849 | 0.0545 | 0.0960 |
| C_s15_shift_m6 | truth_assisted_destruction | smooth baseline sigma=15 mode=reflect, depth shift=-6 cells (nearest edge fill,  | 0.0956 | 0.0983 | 0.0423 | 0.1050 |
| C_s15_shift_p10 | truth_assisted_destruction | smooth baseline sigma=15 mode=reflect, depth shift=+10 cells (nearest edge fill, | 0.0273 | 0.1198 | 0.1302 | 0.1316 |
| C_s15_shift_p3 | truth_assisted_destruction | smooth baseline sigma=15 mode=reflect, depth shift=+3 cells (nearest edge fill,  | 0.0498 | 0.0833 | 0.0849 | 0.0936 |
| C_s15_shift_p6 | truth_assisted_destruction | smooth baseline sigma=15 mode=reflect, depth shift=+6 cells (nearest edge fill,  | 0.0390 | 0.0961 | 0.1032 | 0.1083 |
| C_s8_amp_0p5 | truth_assisted_destruction | smooth baseline sigma=8 scaled around M0 by 0.5 | 0.0234 | 0.1487 | 0.3134 | 0.3428 |
| C_s8_amp_1p5 | truth_assisted_destruction | smooth baseline sigma=8 scaled around M0 by 1.5 | 0.0672 | 0.1859 | 0.1909 | 0.1936 |
| C_s8_lofreq_0p05 | truth_assisted_destruction | smooth baseline sigma=8 + low-frequency perturbation amp=0.05*range ky=1 kx=2 | 0.0540 | 0.0741 | 0.0565 | 0.1042 |
| C_s8_lofreq_0p10 | truth_assisted_destruction | smooth baseline sigma=8 + low-frequency perturbation amp=0.1*range ky=1 kx=2 | 0.0764 | 0.0760 | 0.0761 | 0.1607 |
| C_s8_shift_m10 | truth_assisted_destruction | smooth baseline sigma=8 mode=reflect, depth shift=-10 cells (nearest edge fill,  | 0.1170 | 0.1393 | 0.0079 | 0.1232 |
| C_s8_shift_m3 | truth_assisted_destruction | smooth baseline sigma=8 mode=reflect, depth shift=-3 cells (nearest edge fill, n | 0.0637 | 0.0829 | 0.0309 | 0.0770 |
| C_s8_shift_m6 | truth_assisted_destruction | smooth baseline sigma=8 mode=reflect, depth shift=-6 cells (nearest edge fill, n | 0.0859 | 0.1043 | 0.0182 | 0.0937 |
| C_s8_shift_p10 | truth_assisted_destruction | smooth baseline sigma=8 mode=reflect, depth shift=+10 cells (nearest edge fill,  | 0.0085 | 0.1353 | 0.1256 | 0.1336 |
| C_s8_shift_p3 | truth_assisted_destruction | smooth baseline sigma=8 mode=reflect, depth shift=+3 cells (nearest edge fill, n | 0.0280 | 0.0812 | 0.0692 | 0.0778 |
| C_s8_shift_p6 | truth_assisted_destruction | smooth baseline sigma=8 mode=reflect, depth shift=+6 cells (nearest edge fill, n | 0.0166 | 0.1015 | 0.0928 | 0.0982 |
| C_s8_widen_4 | truth_assisted_destruction | smooth baseline sigma=8 then extra widen sigma=4 mode=reflect | 0.0466 | 0.0766 | 0.0510 | 0.0737 |
| C_s8_widen_8 | truth_assisted_destruction | smooth baseline sigma=8 then extra widen sigma=8 mode=reflect | 0.0532 | 0.0809 | 0.0578 | 0.0837 |

### 3.4 初始化方式对照（PCS 平滑 vs DV 平滑后拟合回 PCS；reflect/nearest；σ=6,10,15）
| run | 类别 | 初模描述 | 第0步 Sw中RMSE | 第0步 Sw深RMSE | 最终 Sw中RMSE | 最终 Sw深RMSE | 六参NRMSE |
|---|---|---|---|---|---|---|---|
| C_s10_near | truth_assisted_init_method | baseline PCS depth Gaussian smooth sigma=10 mode=nearest | 0.0821 | 0.0549 | 0.0791 | 0.0540 | 0.0783 |
| C_s15_near | truth_assisted_init_method | baseline PCS depth Gaussian smooth sigma=15 mode=nearest | 0.0822 | 0.0697 | 0.0793 | 0.0687 | 0.0909 |
| C_s6_near | truth_assisted_init_method | baseline PCS depth Gaussian smooth sigma=6 mode=nearest | 0.0669 | 0.0423 | 0.0640 | 0.0415 | 0.0578 |
| DVfit_s10_near | truth_assisted_init_method | smooth DV (4/3) sigma=10 mode=nearest then bounded pointwise nonlinear fit back to PCS | 0.1135 | 0.0182 | 0.1110 | 0.0182 | 0.1425 |
| DVfit_s10_ref | truth_assisted_init_method | smooth DV (4/3) sigma=10 mode=reflect then bounded pointwise nonlinear fit back to PCS | 0.1135 | 0.0182 | 0.1111 | 0.0182 | 0.1429 |
| DVfit_s15_near | truth_assisted_init_method | smooth DV (4/3) sigma=15 mode=nearest then bounded pointwise nonlinear fit back to PCS | 0.1337 | 0.0236 | 0.1315 | 0.0238 | 0.1870 |
| DVfit_s15_ref | truth_assisted_init_method | smooth DV (4/3) sigma=15 mode=reflect then bounded pointwise nonlinear fit back to PCS | 0.1337 | 0.0237 | 0.1314 | 0.0239 | 0.1863 |
| DVfit_s6_near | truth_assisted_init_method | smooth DV (4/3) sigma=6 mode=nearest then bounded pointwise nonlinear fit back to PCS | 0.0893 | 0.0140 | 0.0868 | 0.0142 | 0.1053 |
| DVfit_s6_ref | truth_assisted_init_method | smooth DV (4/3) sigma=6 mode=reflect then bounded pointwise nonlinear fit back to PCS | 0.0893 | 0.0140 | 0.0868 | 0.0142 | 0.1053 |

### 3.5 均匀初模迁移、分组归一与留炮验证
| run | 类别 | 子类 | 权重模式 | 留炮 | Sw顶RMSE | Sw中RMSE | Sw深RMSE | Sw中均值 | Sw深均值 | 六参NRMSE | 30Hz J末 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M_alt_blocks_uniform | 论文均匀初模 | paper_uniform_migration | raw |  | 0.0401 | 0.2980 | 0.6034 | 0.208 | 0.197 | 0.6418 | 4.602e-01 |
| M_extra_lowfreq_5hz_to_30hz | 额外低频 | extra_lowfreq | raw |  | 0.0383 | 0.0701 | 0.1798 | 0.514 | 0.641 | 0.1305 | 1.475e-03 |
| M_gn_lowdim_to_2d | 论文均匀初模 | paper_uniform_migration | raw |  | 0.0826 | 0.1830 | 0.7973 | 0.398 | 0.003 | 0.9478 | 2.339e-01 |
| M_group_equal3_uniform | 论文均匀初模 | paper_uniform_migration | equal3 |  | 0.0090 | 0.2955 | 0.6022 | 0.205 | 0.198 | 0.6479 | 2.930e-01 |
| M_group_surface_wells_uniform | 论文均匀初模 | paper_uniform_migration | surface_wells |  | 0.0080 | 0.2957 | 0.6020 | 0.205 | 0.198 | 0.6464 | 3.056e-01 |
| M_inherit_phicc_reset_sw | 论文均匀初模 | paper_uniform_migration | raw |  | 0.0053 | 0.2950 | 0.5992 | 0.205 | 0.201 | 0.2963 | 1.025e-02 |
| M_lowdim_release | 论文均匀初模 | paper_uniform_migration | raw |  | 0.0856 | 0.2358 | 0.3753 | 0.610 | 0.496 | 0.2310 | 3.054e-03 |
| M_smooth_bg_s2 | 论文均匀初模 | paper_uniform_migration | raw |  | 0.0777 | 0.2214 | 0.3614 | 0.602 | 0.498 | 0.2232 | 2.574e-03 |
| M_smooth_bg_s6 | 论文均匀初模 | paper_uniform_migration | raw |  | 0.0538 | 0.1322 | 0.3202 | 0.566 | 0.499 | 0.1978 | 2.058e-03 |
| VAL_holdout3_M0 | 论文均匀初模 | paper_uniform_validation | raw | 3 | 0.0079 | 0.2960 | 0.6017 | 0.204 | 0.198 | 0.6450 | 3.186e-01 |

- 迁移组仅从均匀 M0 或第六轮 uniform-M0 1×10 L-BFGS-B 检查点（及本轮 uniform M0 低维 GN/5 Hz 低维阶段）启动，provenance/哈希见 `configs/<label>.json` 与服务器 `runs/round7/migrations/`；未从 C–I 真值辅助结果热启动。
- 留炮验证 `VAL_holdout3_M0` 实际移除第 3 炮（0-based），训练归一化在剩余炮集重算；训练/留炮归一化残差：10Hz 训练=0.0184 留炮=0.1173; 20Hz 训练=0.0456 留炮=0.0899; 25Hz 训练=0.0523 留炮=0.0931; 35Hz 训练=0.0571 留炮=0.1009; 40Hz 训练=0.0580 留炮=0.1035; 55Hz 训练=0.0595 留炮=0.1075；详见 `configs/VAL_holdout3_M0.json` 与该 run summary 的 `leave_shot_evaluation`。

## 4. 时移监测 Fig. 6–8（A / C / E 基线）与简化算例

| 基线 | variant | 基线Sw中RMSE | 基线Sw深RMSE | ΔSw全域RMSE | ΔSw储层RMSE | ΔSw储层外RMSE | ΔSw全域相对L2 | ΔSw储层相对L2 | φ/C冻结不变 |
|---|---|---|---|---|---|---|---|---|---|
| A | frozen_phi_cc | 0.2959 | 0.6019 | 0.0817 | 0.1889 | 0.0798 | 6.4079 | 1.5114 | True |
| A | joint | 0.2959 | 0.6019 | 0.0141 | 0.1209 | 0.0070 | 1.1096 | 0.9673 | False |
| A | dd_frozen_phi_cc | 0.2959 | 0.6019 | 0.0124 | 0.1147 | 0.0041 | 0.9713 | 0.9173 | True |
| C_s8 | frozen_phi_cc | 0.0735 | 0.0481 | 0.0153 | 0.0374 | 0.0149 | 1.1975 | 0.2992 | True |
| C_s8 | joint | 0.0735 | 0.0481 | 0.0124 | 0.1214 | 0.0011 | 0.9750 | 0.9711 | False |
| C_s8 | dd_frozen_phi_cc | 0.0735 | 0.0481 | 0.0066 | 0.0557 | 0.0034 | 0.5206 | 0.4458 | True |
| E_s8 | frozen_phi_cc | 0.2965 | 0.5988 | 0.0217 | 0.0421 | 0.0214 | 1.7016 | 0.3368 | True |
| E_s8 | joint | 0.2965 | 0.5988 | 0.0124 | 0.1204 | 0.0018 | 0.9730 | 0.9630 | False |
| E_s8 | dd_frozen_phi_cc | 0.2965 | 0.5988 | 0.0072 | 0.0626 | 0.0033 | 0.5617 | 0.5009 | True |

监测期定义：保留固定 7 炮/30 Hz/六截止频段/10 次每段；从各基线最终估计模型出发，`frozen_phi_cc` 冻结 φ/C 仅 2D 更新 ΔSw，`joint` 三参数联合 2D 更新，`dd_frozen_phi_cc` 用观测差值（双差）目标更新 Sw；真实注入区掩膜**不参与反演/权重/正则**，仅事后评价和画图。Fig06/07/08、中心储层剖面和审计在 `monitor/<基线>/` 与 `tables/monitor_*.csv`。

- `A`: `monitor/A/Fig06.png`、`Fig07.png`、`Fig08.png`；`monitor/A/reservoir_profiles.csv`
- `C_s8`: `monitor/C_s8/Fig06.png`、`Fig07.png`、`Fig08.png`；`monitor/C_s8/reservoir_profiles.csv`
- `E_s8`: `monitor/E_s8/Fig06.png`、`Fig07.png`、`Fig08.png`；`monitor/E_s8/reservoir_profiles.csv`

### 4.1 简化双层背景/浅层局部异常单参数实验
| run | 参数 | 真实异常峰值 | 估计异常峰值 | 异常支撑内ΔRMSE | 支撑外ΔRMSE | 其他参数冻结 |
|---|---|---|---|---|---|---|
| simple_phi | phi | 0.060 | 0.051 | 0.0041 | 0.0010 | 1.0000 |
| simple_sw | sw | 0.250 | 0.205 | 0.0238 | 0.0042 | 1.0000 |
- 简化实验假设：双层真实基线直接作为监测期起点（真值辅助几何假设），仅更新单一参数；真实异常支撑只用于事后评分，不写为“未知几何下的完整反演成功”。

## 5. 失败与未完成项

- 调度清单 95 个 GPU 作业：完成 95 个（matrix/migrate 92、monitor 3）；另补简化算例 2 个；合计完成 97 项，未完成/失败 0 个。未删任何失败目录，日志保留在服务器 `runs/round7/logs/`。
- 无未完成/失败项（所有清单 GPU 作业均通过完成校验）。
- 调度器总结：`stopped_reason=all_done`，jobs_run=47，n_done=95，n_failed=0，n_pending=0。

## 6. 产物与复跑

- 表格：`tables/main_matrix.csv`、`zero_iteration.csv`、`step0_vs_final.csv`、`sw_layers.csv`、`bounds.csv`、`unified_30hz_eval.csv`、`band_records.csv`、`dataJ_down_sw_worse_bands.csv`、`vp_and_initial_effect.csv`、`alpha_const.csv`、`solver_branches.csv`、`destruction.csv`、`init_methods.csv`、`migrations.csv`、`monitor_summary.csv`、`monitor_anomaly.csv`、`simple_examples.csv`、`incomplete_or_failed.csv`、`scheduler_status.csv`、`marmousi_fig11_audit.csv`、`figure_panel_audit.csv`。
- 图件：`figures/runs/<run>/Fig04–05`、`figures/representative/{best,median,failure}/` 与 `figures/representative/{best,median,failure}_*_truth_initial_final_update.png/pdf`、`initial_profiles/<run>.png`、`figures/A_C_E_G_centerlines.png/pdf`、`figures/sigma_initial_final_curves.png/pdf`、`figures/alpha_const_sw.png/pdf`、`figures/solver_branches.png/pdf`、`figures/init_methods.png/pdf`、`figures/migrations.png/pdf`、`figures/marmousi_fig11_audit.png/pdf`、`monitor/<baseline>/Fig06–08.png/pdf`、`monitor/simple_*/simple_*.png/pdf`。
- 代表图说明：`best/median/failure` 在核心矩阵（paper_uniform、truth_assisted、hand_set_trend，排除迁移与分支）中按最终六参平均 NRMSE 排序选取；best/median 属真值辅助初模，failure 为均匀 M0 的 B_M0_c075，不能把 best/median 当作均匀 M0 结果。
- raw 数值与超色标比例：全部 Paper 图 panel 实际 min/max、固定色标上下限、裁切比例见 `tables/figure_panel_audit.csv`；中心剖面原始 CSV 在 `center_profiles/` 与 `tables/A_C_E_G_center_profiles.csv`，σ 曲线原始数值在 `tables/sigma_curves.csv`。
- 复跑环境与单卡命令见 `rerun_commands.sh` 与 `scripts/`；配置哈希与 provenance 在 `configs/<label>.json`；`manifest.json` 列出本目录文件哈希与运行统计。

```bash
source reproduction/monitoring_2023/results_round7/rerun_commands.sh  # 仅示意；实际执行按其中命令
```

