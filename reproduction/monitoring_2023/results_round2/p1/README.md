# Round 2 — P1 Layered PCS 基线诊断试跑（trial01 参数，修正后梯度）

按评论 `issuecomment-7990653895` 第 3 条，用已提交的精确伴随修复（代码提交
`3654364`）与 `chpr=100`，固定第一轮 trial01 参数
（ξ=0.1、β=1、tikhonov_x=0.01、7 炮、六频段 10/20/25/35/40/55 Hz、每段最多 10 次
L-BFGS-B 迭代、原始初模），**仅跑 PCS 基线**，用于判断 P0 修复对基线的图像影响；
本结果不作为标定，也不替代 P0 复核。

## 复跑命令

```bash
cd <repo>
export PYTHONPATH="$PWD/src:$PWD/reproduction/monitoring_2023"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/home1/hexc/miniforge3/envs/pyfwi/bin/python
$PY reproduction/monitoring_2023/checks/layered_pcs_baseline.py \
    --out runs/round2/p1_trial01 --device 0:1
$PY reproduction/monitoring_2023/checks/p1_figures.py \
    --run runs/round2/p1_trial01 --out reproduction/monitoring_2023/results_round2/p1
```

设备：单张 NVIDIA A10（OpenCL `0:1`，未使用 `0:0`）。本次运行总耗时 **66.8 s**，
六频段均跑满 10 次迭代（评估 11–12 次/段），全部正常收敛状态 1。

## 频段目标 / 梯度范数 / 迭代

完整逐次评估见 `pcs_baseline/band_*.csv`，汇总见 `summary.json`：

| 频段 (Hz) | 目标初 → 末 | \|g\| 初 → 末 | 迭代 | 评估 | 耗时 s | 更新范数 |
|---|---|---|---|---|---|---|
| 10 | 3.9319e-2 → 3.1540e-2 | 3.422e-2 → 1.630e-2 | 10 | 11 | 10.85 | 1.1766 |
| 20 | 9.6950e-2 → 6.7626e-2 | 5.037e-2 → 3.667e-2 | 10 | 12 | 11.72 | 2.0613 |
| 25 | 8.1638e-2 → 6.7021e-2 | 5.379e-2 → 7.170e-2 | 10 | 11 | 10.65 | 1.6728 |
| 35 | 7.8218e-2 → 6.5575e-2 | 8.882e-2 → 1.939e-2 | 10 | 12 | 11.65 | 1.0182 |
| 40 | 6.7548e-2 → 6.1966e-2 | 2.222e-2 → 1.949e-2 | 10 | 11 | 10.68 | 1.0272 |
| 55 | 6.4169e-2 → 6.0684e-2 | 2.391e-2 → 1.409e-2 | 10 | 11 | 10.86 | 0.5756 |

## 三层 Sw 均值与误差（与第一轮同公式）

真值基线的三层 Sw = 0.2 / 0.5 / 0.8（顶/中/深）；初模全为 0.2。

| 层（行范围） | 真值 | 初模 | Round1 均值 | Round1 层 RMSE | Round2 均值 | Round2 层 RMSE | Round2 层 std |
|---|---|---|---|---|---|---|---|
| 顶 0:37 | 0.200 | 0.200 | 0.2066 | 0.0207 | **0.2010** | **0.0080** | 0.0080 |
| 中 37:65 | 0.500 | 0.200 | 0.2188 | 0.2837 | 0.2045 | 0.2959 | 0.0140 |
| 深 65:100 | 0.800 | 0.200 | 0.1985 | 0.6023 | 0.1982 | 0.6019 | 0.0088 |
| 中心剖面 x=0.5 km | — | — | — | 0.3904 | — | 0.3896 | — |
| 全 Sw 域 RMSE | — | — | — | 0.3869 | — | 0.3890 | — |

基线归一化 RMSE（`RMS(est−truth)/ptp(truth)`，与第一轮 `audit.json` 同式）：

| 参数 | Round1 | Round2 |
|---|---|---|
| φ | 0.6877 | 0.6611 |
| cc | 0.6550 | 0.6497 |
| Sw | 0.6448 | 0.6484 |
| Vp | 0.6141 | 0.6249 |
| Vs | 0.6461 | 0.6214 |
| ρ | 0.6866 | 0.6683 |

时移真值规则最大相对变化（论文色标引用值）仍为 Sw 25.0%、Vp 2.081%、Vs 0.502%、
ρ 1.013%，见 `audit.json` 的 `truth_lapse_max_percent`。Fig4 各面板实际 min/max、
论文色标越界比例记录在 `audit.json["panels"]`（例如 4a φ: [0.101,0.619]，限
0.1–0.3 越界 43.6%；4c Sw: [0.101,0.291]，限 0.2–0.8 越界 46.0%）。

## 结论（供 P0 复核后决定是否扩迭代/重标定）

1. **中下层未恢复**：中层 Sw 均值 0.204（真值 0.5）、深层 0.198（真值 0.8），
   与第一轮（0.219/0.199）和初模 0.2 基本一致；10 次/段迭代下 PCS 基线仍无法把
   深部 Sw 从 0.2 推向 0.5/0.8。顶层 Sw 由第一轮 0.2066 改善到 0.2010（RMSE
   0.0207→0.0080）。
2. **图像形态**：修正后 Fig4/5 明显更平滑、近地表高频噪声大幅降低，但深部大尺度
   弧形/穹状异常仍显著（φ 深部拱形高值、Vs/Vp 底部弧形界面仍在），深部 Sw RMSE
   0.6019 与第一轮 0.6023 几乎不变——**深部弧形伪影未实质减弱**。
3. 与第一轮同色标（论文 BASE 色标）并排图：
   `Fig04_round1_vs_round2.png/pdf`、`Fig05_round1_vs_round2.png/pdf`；
   单独 Fig4/5 在 `figures/Fig04.{png,pdf}`、`figures/Fig05.{png,pdf}`；
   中心剖面 `center_sw_profile.{png,pdf,csv}`。发布版 PDF 本地不可用，因此与论文
   原图的并排需用户提供 PDF 后用 `compare.py` 生成（同 `results/README.md` 说明）。
4. 结果另存于本目录；第一轮（`results/`）与上一轮 P0 快照均保持不动。

## 文件

- `run.json` / `summary.json` / `pcs_baseline/band_*.csv` / `pcs_baseline/final.npz`
- `audit.json`（实际色标范围、越界比例、BNRMSE、分层统计、逐频段汇总）
- `figures/Fig04.*`、`figures/Fig05.*`、`Fig0{4,5}_round1_vs_round2.*`
- `center_sw_profile.*`、`layer_sw_means.csv`
- `p1_figures.py`（制图与审计脚本）
