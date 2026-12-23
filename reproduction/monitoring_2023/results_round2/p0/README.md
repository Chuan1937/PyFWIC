# Round 2 — P0 结果（梯度检验 + 弧形伪影定位线索）

按 PR #2 评论 `issuecomment-7983974505` 的顺序，先做 P0（完整梯度检验、弧形伪影定位）。
**结果异常，先提交最小复现与修复前后证据，未继续 P1/P2 长算。**

## 环境 / 设备 / 提交

- 分支 `reproduce/monitoring-2023`；本轮基线提交 `720a07f`（第一轮结果提交），
  修复提交见本目录所属提交之后的最新 commit（改动：`src/PyFWI/elastic.cl`、
  `src/PyFWI/wave_propagation.py`）
- 单张 NVIDIA A10（OpenCL `0:1`，22.1 GB），仅用这一张卡
- Python 3.10.22 · numpy 1.26.4 · scipy 1.11.4 · matplotlib 3.10.9 · pyopencl 2026.1.3
- 算例：Layered 100×100，dh=10 m，dt=0.001 s，t=0.8 s，npml=20，acq_type=2，
  单炮（或 7 炮）10 Hz Butterworth；权重 xi=0.1, beta=1, tikhonov_x=0.01, coupling=1e-3

## 可复跑命令

```bash
cd <repo>
export PYTHONPATH="$PWD/src:$PWD/reproduction/monitoring_2023"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/home1/hexc/miniforge3/envs/pyfwi/bin/python
D=reproduction/monitoring_2023
OUT="$D/results_round2/p0"

# P0-1 完整梯度中心差分检验（4 种设定 × data/total 两个目标 × 多步长）
$PY $D/checks/gradient_check.py --device 0:1 --out "$OUT"

# P0-1 辅助：λ/μ/ρ 参数化 + 分区（core/top/border），可用 PYFWI_SRC 指旧包做前后对照
PYFWI_SRC=<pre-fix-src> $PY $D/checks/lmd_probe.py --out "$OUT/lmd_probe_before_fix.csv"
$PY $D/checks/lmd_probe.py --out "$OUT/lmd_probe_after_fix.csv"

# P0-2 观测系统/几何/道序/多炮一致性/检波器分组
$PY $D/checks/acquisition_check.py --device 0:1 --out "$OUT"

# 优化前（1434a16）vs 当前 OpenCL 内核，同输入对比炮集/目标函数/梯度
$PY $D/checks/kernel_compare.py --device 0:1 --out "$OUT"
```

产物：`gradient_check.{csv,json}`、`gradient_check_before_fix.csv`、`gradient_error_*.png/pdf`（曲线）、
`lmd_probe_{before,after}_fix.csv`、`acquisition_table.csv`、`acquisition_check.json`、
`receiver_groups.csv`、`grad_vp_*.png`、`kernel_compare.json`。

## P0-1 完整梯度检验（Layered 单炮 10 Hz）

`gradient_check.py` 用 `invert.run_stage` 交给 L-BFGS-B 的**同一个目标闭包**
（同变量、同归一化：y 空间 + 对角预条件），以中心差分 `(J(y+hv)-J(y-hv))/2h`
对 `dJ/dy·v` 检验，h ∈ {1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5}。
设定：DV 基线（vp,vs,rho）、DV 同时式（两期+coupling）、PCS 基线（phi,cc,sw）、
PCS 仅 Sw 同时式；各分 data（无正则）与 total（+tikhonov 0.01 / coupling 1e-3）。

**结论：伴随梯度与中心差分系统性不一致，且在若干方向上偏差 O(50–100%)。**

### 1) 修复前的代码问题（3 处）

1. **`Grad` 核里 `DzpVx` 用了 `vz`**（`src/PyFWI/elastic.cl` Grad 核），
   与正演 `update_tau` 中同名量用 `vx` 不一致 → 影响 ∂L/∂μ（→ Vs）。
2. **`Grad` 核从 `npml+sdo` 开始写、到 `Nz-npml-sdo` 止**，内部域最外 sdo=2 圈没有梯度
   （数组里恒为 0），而差分对这些格点有 O(1e-5) 的灵敏度。
3. **`gradient_reading` 在 `energy_balancing=False` 时仍套 `denom2factor`**，
   该函数把 `factor` 的 sdo 边条及顶部若干行留成 0 → 梯度边条被整片清零。

三处均已修复（`elastic.cl`: `DzpVx`→`vx` 且去掉 `sdo` 边缩进；
`wave_propagation.py`: energy_balancing 关闭时 `factor=1`）。

### 2) λ/μ/ρ 分区 A/B（`lmd_probe.py`，同一方向种子，修复前 → 修复后 相对误差）

| 参数 | box | 修复前 | 修复后 |
|---|---|---|---|
| λ | core (30:60,30:60) | 1.4% | 1.8% |
| λ | top (2:20,30:70)（含源/检波点） | 108.8% | 39.2% |
| λ | border (0:2,20:80) | 100%（梯度被清零） | 55.2% |
| μ | core | 18.3%（另一方向 51.3%→1.9%） | 16.6% |
| μ | top | 93.9% | 43.2% |
| μ | border | 100%（清零） | 5.3% |
| ρ | core | 106% | 106% |
| ρ | top | 90.7% | 24.2% |
| ρ | border | 100%（清零） | 115% |

- **λ（Vp）**：内部核心/左/右区 1–9% 基本正确；但**近地表含源/检波点的 top 区 109%**，
  修掉边界问题后仍有 ~39%。
- **μ（Vs）**：修复 `DzpVx` 后核心区 51%→2%（A/B 方向）；另一方向 18%→17%；top 区仍 ~43%。
- **ρ**：核心区 ~70–106% 始终没修好，是遗留的主要问题。

### 3) 修复后整域 `gradient_check` 最小相对误差（h 扫描取最小）

修复前→后（部分，完整见 `gradient_check_before_fix.csv` 与 `gradient_check.csv`）：

| setting/variant | direction | before | after |
|---|---|---|---|
| dv_baseline/data | random_all | 0.084 | 0.377 |
| dv_baseline/data | vp | 0.172 | 0.415 |
| dv_baseline/data | vs | 0.152 | 0.078 |
| dv_baseline/data | rho | 0.933 | 0.727 |
| dv_simultaneous/data | vp | 0.078 | 1.296 |
| pcs_baseline/data | phi | 0.144 | 1.347 |
| pcs_sw_simultaneous/data | random_all | 0.670 | 0.040 |

（`after` 中部分方向误差变大，是边条/近地表被重新纳入后其本身不准所致——见 2）。
梯度范数也从 0.0559 变为 0.2278（μ 修正后 Gmu/Gvs 不再部分抵消）。

### 4) 多炮梯度 vs 逐炮累加（`acquisition_check.py`）

- 7 炮**正演**数据 == 逐炮拼接：相对 L2 = **0.0**（完全一致）
- 7 炮**梯度** vs 逐炮梯度之和：**vp 7.9%, vs 14.5%, rho 16.0%**
- 即使 7 炮波场里只放**单炮**残差，与该炮单独跑的结果也差 **~5.3–6.2%**
  （surface-only acq_type=1 同样 ~10–11%）→ 与 `Ns` 相关的共伴路径问题

## P0-2 观测系统 / 弧形伪影定位

### 几何与道序（`acquisition_table.csv`、`acquisition_check.json`）

- tnz=tnx=140；nr=288 = 左井 96 + 地表 96 + 右井 96；dxr=1
- 源点网格 (z,x)：7 炮 x=[24,38,53,68,82,96,111]，z=24
- 宏常量：n_main_rec=96, n_extera_rec=96；rec_top_left(const=24,var=22)、
  rec_surface(22,22)、rec_top_right(116,22)
- 接收块坐标：左井 x=40 m, z=20..970；地表 x=20..970, z=20；右井 x=960 m, z=20..970
- **道序核对**（均匀模型单炮，峰值走时 vs 距离线性回归）：
  slope→1/vp：left 2448、surface 2317、right 2514 m/s；R² =
  左井 0.9964 / 地表 0.9962 / 右井 0.9960；
  左井翻转后 R²=0.8627（斜率变负）→ **左井未翻转（新代码）与 rec_loc 顺序一致，正确**

### 检波器分组能量（7 炮总残差分解，`receiver_groups.csv`）

- adjoint 能量占比：surface 30.2%、left 33.8%、right 36.0%
- 梯度范数（vp）：all 1.67e-6；surface 1.77e-6；left 1.79e-6；right 1.79e-6
  （三组分之和 > 全体，说明相互抵消——本身不是能量泄漏）
- 图 `grad_vp_{single,seven}_shot_{all,surface,left_well,right_well}.png`

### 优化前（1434a16）vs 当前内核（同输入，`kernel_compare.json`）

| case | data rel L2（直接） | 撤销旧左井翻转后 | obj rel | grad vp/vs/rho rel L2 |
|---|---|---|---|---|
| layered acq2 | 0.768 | 0.0072 | 8.1e-5 | 0.549 / 0.846 / 0.770 |
| marmousi acq2 | 0.645 | 0.0016 | 7.5e-7 | 0.257 / 0.339 / 0.282 |
| surface acq1 | 0.0011 | — | 1.1e-7 | 0.0009 / 0.0012 / 0.0015 |

- 旧(1434a16)与新的**唯一差异**是旧代码把左井道序翻转（forward 与 data_guide），
  撤销该翻转后炮集一致到 0.2–0.7%（float32 级别）；surface-only 0.1%。
- 梯度差 26–85% 来自旧代码 forward 翻转而 adjoint 未翻转造成的不一致；新代码去掉了翻转，道序才是对的。
- 说明：矩形网格（Marmousi 136×267）与旧内核逐值一致（已单独用矩形同输入 probe 验证，
  0.2 s 窗口下远处道为零是物理传播距离所致，非 bug）。

## 追加（第二轮）：检查点回推缺陷与 chpr=100 复测

**根因之二：伴随反演中检查点之间的正向场重建不精确。**
`__kernel_gradient` 在检查点之间用 `update_tau(-1)/update_vel(-1)` 逆推正向波场，
但逆推时**没有扣除该步注入的源项**（正向 `injSrc` 加的源留在场里），且 PML 阻尼项
的“逆”是近似（1−dt·a 用 1+dt·a）→ 重建的正向场在震源附近误差最大。

- 修复：新增 `__subSrc`（逆更新后按 `t // dt_scale` 用 injSrc 负值扣除源项），见 `wave_propagation.py`
- 同时把复现驱动/检查脚本的 `chpr` 调为 100（每步保存检查点、完全不走逆推；Layered ns=7 约 4.4 GB、
  Marmousi 约 5.6 GB 显存，可承受）

**修复前后（同一 lmd_probe 方向）**

| 检查 | 修复前 | +`__subSrc`（chpr=10） | chpr=100（无逆推） |
|---|---|---|---|
| λ core | 1.4% | 5.3% | 1.4% |
| λ top | 108.8% | 39.0% | **4.8%** |
| λ border | 100%（清零） | 9.8% | 10.5% |
| μ top | 93.9% | — | **8.3%** |
| μ core（另向） | 51.3% | — | 1.9%（+DzpVx 修复） |

**全量 `gradient_check`（`gradient_check_chpr100.csv/json`，相对误差最小值）**
对 `gradient_check.csv`（chpr=10）→ `gradient_check_chpr100.csv`（+subSrc & chpr=100）：

| setting/variant | 方向 | chpr=10 | chpr=100 |
|---|---|---|---|
| dv_baseline/data | rho | 0.727 | **0.010** |
| dv_baseline/data | vs | 0.078 | **0.020** |
| dv_baseline/data | vp | 0.415 | 0.148 |
| dv_simultaneous/data | rho | 0.665 | **0.007** |
| dv_simultaneous/data | vp | 1.296 | 0.070 |
| pcs_baseline/data | cc | 0.381 | **0.011** |
| pcs_baseline/data | sw | 0.953 | 0.075 |
| pcs_baseline/data | phi | 1.347 | **0.356** |
| pcs_sw_simultaneous/data | sw | 1.205 | **0.013** |
| pcs_sw_simultaneous/data | random_all | 0.040 | 0.007 |

- 梯度范数从 0.0559(chpr10 3 修复) → 0.374(dv_baseline)，接近 FD 量级；ρ/sw/cc/vs 已基本与 FD 一致
- 仍偏大者：**phi ~34–36%**（PCS 基线的 φ 方向）、**vp 7–15%**（含边条/整域的 vp 方向）、
  antiphase（g·v ~1e-7 量级的小信号，相对误差无意义）——待继续
- 小盒（6×6）逐格 FD（chpr=100）：vp 2.9–6.8%、vs 1.3–25%、rho 40–160%（该盒样本与整域方向结果不一致，待核）
- 试验性把 `Grad` 调用挪到 `Adj_update_tau` 与 `Adj_update_v` 之间：rho 40%→12.5%、vp 2.9→1.1%、
  vs 仍 25%（未提交，仅候选）
- 多炮 vs 逐炮梯度（chpr=100）：vp 11.7%、vs 20.3%、rho 19.8%（与 chpr=10 的 8/14.5/16% 接近，仍待查）

## 结论与下一步建议

1. P0-1 仍未通过但已大幅推进：修复 6 处（3 处上一轮 + `__subSrc` + chpr=100 + 检查脚本 chpr 化），
   ρ / sw / cc / vs 已与有限差分一致至 ~1%；剩余 **phi ~35%、vp 7–15%（整域/边条）** 与
   **多炮伴随差 12–20%** 待解决。建议继续修到所有参数/方向 ≤ 几 % 再进入 P1/P2。
2. 第一轮结果（`../results/`）保留不动；本轮产物全部在 `results_round2/p0/`（chpr=100 复测见
   `gradient_check_chpr100.*`、`chpr100_gradient_error_*.png/pdf`、`acquisition_check_chpr100.json`）。
3. 本轮代码改动：`elastic.cl`（DzpVx、Grad 边缩进）、`wave_propagation.py`（`__subSrc`、
   gradient_reading factor）、`run.py`（chpr=100）、`checks/*.py`（chpr 可由 `MONITOR_CHPR` 切换）。
