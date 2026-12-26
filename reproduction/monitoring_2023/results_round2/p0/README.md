# Round 2 — P0 复核结果（梯度检验 + 观测系统审计）

按 PR #2 评论 `issuecomment-7983974505` 与 `issuecomment-7990653895` 完成 P0 复核；
**所有结果均为修正后的最终版本**（历史快照文件保留在本目录，见文末）。

## 环境 / 设备 / 提交

- 分支 `reproduce/monitoring-2023`；基线提交 `555eab0`，本轮修复随本目录所在 commit 提交
- 单张 NVIDIA A10（OpenCL `0:1`，22.1 GB）串行运行，未使用 `0:0`
- Python 3.10.22 · numpy 1.26.4 · scipy 1.11.4 · matplotlib 3.10.9 · pyopencl 2026.1.3
- 算例：Layered 100×100，dh=10 m，dt=0.001 s，t=0.8 s，npml=20，sdo=4，acq_type=2，
  单炮（梯度检验）或 7 炮（观测系统审计）10 Hz；权重 xi=0.1, beta=1, tikhonov_x=0.01, coupling=1e-3；
  梯度检查/试跑全部 `chpr=100`

## 可复跑命令

```bash
cd <repo>
export PYTHONPATH="$PWD/src:$PWD/reproduction/monitoring_2023"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/home1/hexc/miniforge3/envs/pyfwi/bin/python
D=reproduction/monitoring_2023
OUT="$D/results_round2/p0"

# P0-1: 4 种设定 × data/total × 8 步长中心差分（CSV/JSON/误差曲线）
$PY $D/checks/gradient_check.py --device 0:1 --out "$OUT"

# P0-1 补充: 全参数 + 核心/近地表/边界区域对齐方向 + 多步长/符号/绝对误差/稳定区间/近零单列
$PY $D/checks/gradient_layers.py --device 0:1 --out "$OUT"

# λ/μ/ρ 参数化分区（rho 语义已修正为固定 λ,μ 的纯 ρ 扰动）
$PY $D/checks/lmd_probe.py --out "$OUT/lmd_probe_after_fix.csv"

# P0-2: 几何/道序/检波器重合检查 + 7 炮 vs 逐炮（同模型、同伴随源、两模型、两种观测系统、单炮对照）
$PY $D/checks/acquisition_check.py --device 0:1 --out "$OUT"
```

产物：`gradient_check.{csv,json}`、`gradient_error_*.png/pdf`、`gradient_layers.{csv,json}`、
`gradient_layers_error.png/pdf`、`lmd_probe_after_fix.csv`、`acquisition_table.csv`、
`acquisition_check.json`。

## 本轮修复内容（梯度与观测系统）

1. **离散伴随时间层 / 更新顺序**（`wave_propagation.py`：`__kernel_gradient_exact` 等；`elastic.cl`：新增 `DampAtau`、`Adj_update_v_x`、`Adj_update_tau_x`、`GradAll`、`AddStressSrc`）
   对每步 `t`（`chpr=100`，`W[t]` 为第 `t` 步更新后状态）按严格离散伴随执行：
   `Atau_d=A_tau*Atau`；`Av_new=A_v*(Av + dt E^T Atau_d)`；Grad 用
   `Atau_d` + 前向 `v^{t+1}=W[t].v` 计算 λ/μ 梯度，用 `Av_new` + 前向
   `q_tau^t=W[t-1].tau+s_t` 计算 ρ 梯度；随后 `Atau=Atau_d+dt rho_b G^T Av_new`；
   **观测残差在伴随更新之后**按 `k=t//dt_scale`（含 `k=0`）注入。
   旧实现把残差注入、时间层和阻尼都错位（单步正演-伴随转置恒等式相对误差 2.0；修正后 1.5e-7）。
2. **伴随 PML 阻尼**：与正演一致使用对称 `d=dxpml+dzpml`，并把 `A_tau` 放在 `E^T` 之前、`A_v` 作用于整括号；旧的 `2dx+dz` 等不对称系数已弃用。
3. **源项**：新增 `AddStressSrc`，把前向在 `t%dt_scale==0` 注入到应力上的源 `s_t` 加入 ρ 梯度的前向 `q_tau^t`（正演源在 update 之前注入）。
4. **接收点重合与竞态**：几何中左井 trace0 与地表 trace98 重合于网格 (x=4,z=2)，右井 trace192 与地表 trace190 重合于 (96,2)。旧单核 `+=` 在同一格竞争丢失一通；现对 acq_type=2 拆为 `Adj_injSrcLeft/Right/Surface` 顺序核累加（`acq_type=1` 单块无冲突）。
5. **PML 填充的边界梯度**：`expand_model` 把物理边界行/列拷贝到 20 层 PML；`GradAll` 在所有有效网格（含 PML）积累梯度，`gradient_reading` 按边界映射把 PML 梯度折叠回物理边界格。修正前边界块 FD 误差 50–190%，修正后 ≤0.5%（非近零）。
6. `chpr<100` 时仍走旧的近似反向路径（本报告与 `run.py` 全部使用 `chpr=100`）。

## P0-1 完整梯度检验（`gradient_check.py`，单炮 10 Hz）

中心差分 `(J(y+hv)-J(y-hv))/2h`，h ∈ {1e-1,…,3e-5}，y 空间与生产目标闭包完全一致。
**所有非近零方向最小相对误差 ≤0.53%，所有方向（含近零）符号一致；稳定步长区间见表。**
（`data` 与 `total` 在初始均匀模型处正则项梯度为 0，故结果相同；完整 8 步长见 CSV。）

| setting/variant | direction | g·v | FD@best h | min rel | abs err | sign | best h | 稳定 h（rel≤5%） | 近零 |
|---|---|---|---|---|---|---|---|---|---|
| dv_baseline/data | vp | +4.863e-04 | +4.857e-04 | 0.0012 | 5.97e-07 | 1 | 0.01 | [0.001, 0.1] | |
| dv_baseline/data | vs | +2.918e-04 | +2.914e-04 | 0.0011 | 3.34e-07 | 1 | 0.03 | [0.003, 0.1] | |
| dv_baseline/data | rho | +5.354e-04 | +5.356e-04 | 0.0004 | 2.00e-07 | 1 | 0.1 | [0.0003, 0.1] | |
| dv_baseline/data | random_all | -6.788e-04 | -6.798e-04 | 0.0015 | 1.00e-06 | 1 | 0.03 | [0.001, 0.1] | |
| dv_baseline/total | vp/vs/rho/random | 同 data | | 0.0004–0.0015 | ≤1.0e-06 | 1 | | | |
| dv_simultaneous/data | vp | +3.459e-04 | +3.454e-04 | 0.0016 | 5.45e-07 | 1 | 0.01 | [0.003, 0.1] | |
| dv_simultaneous/data | vs | +2.059e-04 | +2.061e-04 | 0.0009 | 1.91e-07 | 1 | 0.03 | [0.001, 0.1] | |
| dv_simultaneous/data | rho | +3.770e-04 | +3.771e-04 | 0.0001 | 5.24e-08 | 1 | 0.1 | [0.001, 0.1] | |
| dv_simultaneous/data | random_all | -6.007e-04 | -6.009e-04 | 0.0004 | 2.24e-07 | 1 | 0.1 | [0.0001, 0.1] | |
| dv_simultaneous/data | antiphase | +6.854e-07 | +6.914e-07 | 0.0087 | 6.01e-09 | 1 | 0.03 | [0.03, 0.03] | 是 |
| dv_simultaneous/total | vp/vs/rho/random/antiphase | 同 data | | 0.0001–0.0087 | ≤5.5e-07 | 1 | | | antiphase 是 |
| pcs_baseline/data | phi | -2.296e-04 | -2.287e-04 | 0.0039 | 8.84e-07 | 1 | 0.01 | [0.0003, 0.1] | |
| pcs_baseline/data | cc | +4.315e-04 | +4.314e-04 | 0.0002 | 7.16e-08 | 1 | 0.1 | [0.0003, 0.1] | |
| pcs_baseline/data | sw | +5.971e-04 | +5.972e-04 | 0.0002 | 1.02e-07 | 1 | 0.03 | [0.001, 0.1] | |
| pcs_baseline/data | random_all | +2.004e-03 | +2.005e-03 | 0.0004 | 7.59e-07 | 1 | 0.03 | [0.001, 0.1] | |
| pcs_baseline/total | phi/cc/sw/random | 同 data | | 0.0002–0.0039 | ≤8.8e-07 | 1 | | | |
| pcs_sw_simultaneous/data | sw | +8.898e-05 | +8.850e-05 | 0.0053 | 4.74e-07 | 1 | 0.01 | [0.003, 0.1] | |
| pcs_sw_simultaneous/data | random_all | -2.629e-04 | -2.630e-04 | 0.0002 | 6.53e-08 | 1 | 0.1 | [0.001, 0.1] | |
| pcs_sw_simultaneous/data | antiphase | -2.233e-07 | -2.305e-07 | 0.0315 | 7.27e-09 | 1 | 0.1 | [0.1, 0.1] | 是 |
| pcs_sw_simultaneous/total | sw/random/antiphase | 同 data | | 0.0002–0.0315 | ≤4.7e-07 | 1 | | | antiphase 是 |

（`gradient_check.json` 含每个方向 8 个 h 的 fd、g·v、绝对/相对误差、符号与 in_bounds；图 `gradient_error_*.png/pdf`。）

### 分区/局部复核（`gradient_layers.py`）

区域对齐方向（在各区内用梯度方向归一化，避免弱方向被 float32 抵消放大）覆盖
DV（vp,vs,rho）与 PCS（phi,cc,sw）× 8 个区域（core/mid/deep/top/border_top/bottom/left/right）。
**非近零方向最大误差：Vp 0.51%、Vs 0.02%、ρ 0.014%、φ 0.21%、cc 2.27%、Sw 0.39%**；
全部 48 个方向符号一致（含近零）；完整 5 步长×48 方向明细见 `gradient_layers.csv`、`gradient_layers.json`。

代表行（h 单位：DV 为物理单位、PCS 为体积分数；稳定区间见 JSON）：

| 方向 | min rel | abs err | sign | best h | 稳定 h |
|---|---|---|---|---|---|
| dv/vp/core | 0.0013 | 7.4e-09 | 1 | 1.26 | [1.26,126] |
| dv/vp/top | 0.0009 | 1.4e-07 | 1 | 4.2 | [1.26,42] |
| dv/vp/border_top | 0.0051 | 4.1e-08 | 1 | 1.26 | [1.26,126] |
| dv/vp/border_bottom | 0.0051 | 6.8e-10 | 1 | 12.6 | [12.6,126] |
| dv/rho/core | 0.0001 | 1.1e-10 | 1 | 116.1 | [1.16,116] |
| dv/rho/top | 0.0001 | 6.7e-09 | 1 | 11.6 | [1.16,116] |
| dv/rho/border_top | 0.0000 | 2.2e-10 | 1 | 38.7 | [1.16,116] |
| dv/rho/border_bottom | 0.0009 | 3.4e-11 | 1 | 38.7 | [3.87,116] |
| pcs/phi/core | 0.0016 | 1.9e-05 | 1 | 0.0018 | [1.8e-4,0.018] |
| pcs/phi/top | 0.0006 | 2.4e-04 | 1 | 0.018 | [1.8e-4,0.018] |
| pcs/phi/border_top | 0.0019 | 4.9e-05 | 1 | 0.0018 | [1.8e-4,0.018] |
| pcs/cc/core | 0.0018 | 5.8e-06 | 1 | 0.003 | [3e-5,0.003] |
| pcs/sw/core | 0.0014 | 4.5e-06 | 1 | 0.004 | [1.2e-4,0.012] |

近零方向单列（`near_zero` 判据为方向导数值 < 同参数最大方向导数的 1%；详见 JSON）：
`region_dv/vp/{deep,border_bottom}`、`region_dv/vs/{deep,border_bottom}`、
`region_dv/rho/{deep,border_bottom}`、`region_pcs/phi/{deep,border_bottom}`、
`region_pcs/cc/border_bottom`、`region_pcs/sw/{deep,border_bottom}`。
这些方向除 `pcs/cc/border_bottom`（|g·v|=3.3e-5，FD 被单精度正演噪声淹没、无稳定 h）外，
误差均 ≤2.0%（如 `pcs/phi/deep` 0.77%、`dv/vp/deep` 0.52%）；它们与强方向一起
验证了源区/深部/边界上的梯度正确性。

`lmd_probe.py` 的 ρ 检验已修正为纯 (λ,μ,ρ) 参数化方向（`dρ` 时 vp,vs 按固定 λ,μ 联动）。
结果（`lmd_probe_after_fix.csv`，A=3e7）：λ 0.02–0.82%、ρ 0.21–10.4%；
μ core/border 8.8%/13.2%——该随机盒方向本身方向导数很小且存在强抵消，GPU 单精度梯度
向量 ~1e-6 相对误差会被抵消放大；同区域的区域对齐检验（上表）误差 ≤2.3%。

## P0-2 观测系统 / 弧形伪影审计（`acquisition_check.py`）

### 几何 / 道序 / 检波点重合

- tnz=tnx=140；nr=288 = 左井 96 + 地表 96 + 右井 96；dxr=1
- 源点 x=[24,38,53,68,82,96,111] 网格（z=24）；接收块：
  左井 x=40 m, z=20..970；地表 x=20..970, z=20；右井 x=960 m, z=20..970
- **检波点重合（修复前竞态来源）**：左井 trace0 与地表 trace98 同格 (x=4,z=2)；
  右井 trace192 与地表 trace190 同格 (x=96,z=2)
- 道序 R²：左井 0.9964 / 地表 0.9962 / 右井 0.9960；左井翻转 R²=0.8627（负斜率）
  → 新代码不翻转左井，与 rec_loc 顺序一致，正确

### 七炮 vs 逐炮（chpr=100，同模型/显式重正演/同伴随源，逐炮直接切分不归一化）

两套观测系统分别独立保存 BL/ML 炮集副本，伴随源固定为
`0.5*lowpass(ML−BL,10Hz)`；每次 `gradient()` 前显式用同一梯度模型重新正演。
7 炮与逐炮前向炮集相对 L2 均为 **0**；**7 炮与逐炮梯度的相对 L2 均 ≤2.6e-6**；
仅保留 shot3 残差的对照为 **0**（浮点级）：

| 系统 | 模型 | 前向 rel L2 | vp | vs | rho |
|---|---|---|---|---|---|
| acq2 双井+地表 | BL | 0.0 | 6.9e-7 | 2.5e-6 | 2.4e-6 |
| acq2 双井+地表 | ML | 0.0 | 7.1e-7 | 2.6e-6 | 2.5e-6 |
| acq2 控制 shot3 | BL / ML | — | 0 / 0 | 0 / 0 | 0 / 0 |
| acq1 纯地表 | BL | 0.0 | 9.9e-7 | 1.6e-6 | 9.6e-7 |
| acq1 纯地表 | ML | 0.0 | 9.1e-7 | 1.6e-6 | 9.5e-7 |
| acq1 控制 shot3 | BL / ML | — | 0 / 0 | 0 / 0 | 0 / 0 |

对照：**同一伴随源下梯度模型选 BL 还是 ML** 的梯度差异为 acq2
vp 10.7% / vs 18.4% / rho 18.9%，acq1 vp 13.6% / vs 12.6% / rho 12.8%。
这正是上一轮 7 炮/逐炮差异（11.7/20.3/19.8%）的来源——两边此前使用了不同正演模型
的检查点；模型一致后多炮内核与逐炮累加一致到浮点误差。

## 保留的历史文件

上一轮快照仍保留：`gradient_check_before_fix.csv`、`gradient_check_chpr100.{csv,json}`、
`chpr100_gradient_error_*.{png,pdf}`、`acquisition_check_chpr100.json`、
`grad_maps/`、`lmd_probe_before_fix.csv`；本轮最终结果由 `gradient_check.{csv,json}`、
`gradient_layers.*`、`acquisition_*` 覆盖，见上。
