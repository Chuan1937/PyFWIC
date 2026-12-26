# Mardan 等（2023）储层饱和度时移反演

[Monitoring fluid saturation in reservoirs using time-lapse full-waveform inversion](https://doi.org/10.1111/1365-2478.13363)，Fig. 2–14。Fig. 1 是流程示意。求解器及数据来自本仓库 fbc5dc4 的 reproduction/marmousi_a10，沿用 src/PyFWI 的 OpenCL 内核。旧反演结果不参与搜索。

## 双 A10 运行

在已分配两张 A10 的计算节点、仓库根目录运行。使用已有 PyFWI 环境或 Python 3.10–3.12 虚拟环境，需 NVIDIA OpenCL ICD。

```bash
set -e
D=reproduction/monitoring_2023
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export MPLBACKEND=Agg
OUT="${SCRATCH:-$PWD/runs}/monitor-$(git rev-parse --short HEAD)"
mkdir -p "$OUT"
python -m pip install -r "$D/requirements.txt"
python "$D/check_data.py"
python "$D/test_monitor.py"
python "$D/sensitivity.py" "$OUT/cs.csv"
python "$D/figures.py" "$OUT/layer_models"
python "$D/figures.py" "$OUT/marm_models" --marm
python "$D/campaign.py" "$OUT" --devices 0:0 0:1 --mode smoke
python "$D/campaign.py" "$OUT" --devices 0:0 0:1 --mode search
```

两个设备编号是 OpenCL 平台:设备。若编号不符，程序列出可用索引。不要把两进程都绑定到同一卡。可在 campaign 命令末加 `--pdf "/path/to/publisher.pdf"`，从用户持有的英文出版版生成左右并排的 compare.pdf。原文与比较文件留在本地。无需 PDF 即可生成独立 PNG/PDF。单套全频试跑用 `--mode reference`。重复同一命令复用相同提交和配置的频段检查点，不能在同一目录同时启动两次。

## 试验与判据

- smoke 只用单炮、10 Hz、最多两次迭代，用于验证路径。正式实验用七炮、30 Hz Ricker、10/20/25/35/40/55 Hz Butterworth，每段最多十次 L-BFGS-B 迭代。十次来自 PyFWI 软件论文。网格、炮检位置、PML、时长、边界、优化容差与权重属于复现配置，见 run.json 和 invert.py。
- Layered 使用地表加两井压力观测。Marmousi 仅地表。两期共享 PCS 转换真值。PCS 同时式只更新两期 Sw。DV 更新三种弹性参数，式 (17) 分别计算全参数和固定孔隙度、黏土含量的间接结果。
- 以归一化坐标 x = diag(1, √ξ, √β)y 表达式 (6) 的对角预条件。目标、横向一阶差分和两期差惩罚在 x 上计算，梯度按链式法则返回。该方式保证导数一致，未假设作者的 L-BFGS 内部缩放与此完全相同。式 (16) 归一化耦合权重默认 0.001。
- search 并行运行 48 组 Layered 全频标定（ξ 取 0.1/1/10/100，β 取 1/10/100/1000，横向正则化取 0.01/1/100）加一组无正则对照。ranking.json 列出全部成功和失败，单项日志在 trialNN.log。仅从正则化成功项选择。综合分取六项 PCS 基线输出的极差归一化 RMSE 均值与时移误差的等权平均。时移误差取 DV 和 PCS 两方法在储层内外的 ΔSw RMSE 均值除以 0.125。分数越小越好，属于合成模型标定标准。未按 PCS 胜出幅度选参。
- 固定 selected.json 的权重后，两张卡分别计算 Marmousi 的 DV 和 PCS。预定主结果为 marm_sigma11/combined/paper，5、9、14 网格点作为敏感性对照。11 是根据 Fig. 9 初始孔隙度图估计的高斯平滑尺度。请同时报告全部结果。Layered 对应 selected.json 指向的 trialNN/paper。
- 只重画既有结果时用 `python "$D/figures.py" "$OUT/plots" --run "$RUN"`，Marmousi 加 --marm。RUN 必须有 models.npz、dv_sim、pcs_sim 和 pcs_baseline。compare.py 接受原文、两个 paper 目录和目标 PDF 四个位置参数。

## 图件和已知偏差

Fig. 2/3、9/10 为 BL、ML、初始、ML−BL，Fig. 11 为绝对相对变化。Fig. 4/12 为基线，Fig. 6/7/13 为时移，Fig. 5/8/14 为剖面。使用 jet、原图固定色标范围、图幅比例、面板顺序和单位。Fig. 2/3 上侧百分比条只作原文标尺，实际像素由绝对差值映射。Fig. 12 沿用原图 0.48 km 标签，其余 Marmousi 图标 0.47 km。剖面横轴随真实结果自动扩展，避免截掉伪影。A1、A2 用负、正异常的中位列近似，Layered 用 0.5 km。audit.json 保存实际列、色标截断比例、原始范围、RMSE 和梯度检查。速度用 km/s、密度用 g/cm³。图例 RMSE 从实际曲线计算，原文未完整说明汇总权重。

按表 1、式 (9)–(15) 和假设 cs=20，Layered 的 Sw/Vp/Vs/ρ 最大绝对相对变化为 25/2.081/0.502/1.013%，论文约 25/3/0.4/0.8%。Marmousi 为 40/3.706/3.046/5.825%，Fig. 11 为 40/6.2/2.31/4.46%。sensitivity.py 对两个模型各扫描 81 个 cs（5 至 45，步长 0.5）。仅改变 cs 不能消除 Vs 和密度相对变化偏差。保留真实计算值。CPU 测试覆盖岩石物理方向导数、替代二次数据项下的优化梯度、参数冻结与续算，完整波场和双卡数值表现需在服务器核验。

第二轮 P2 复核（精确伴随 + `chpr=100` 重跑 Marmousi σ=11/5/9/14，以及表 1、式 (9)–(15)、单位、储层掩膜的独立审计与 A1/A2/储层外/全域 ΔSw RMSE、峰值、剖面）另存于 `results_round2/p2/`，详见该目录 `README.md`。

第三轮 Layered PCS 诊断（低频/周波跳跃、每段迭代上限 10–100、参数串扰五组、分层梯度/更新/边界与同色标 Fig. 4–5 审计）另存于 `results_round3/`，运行脚本为 `checks/round3_run.py`、`checks/round3_lowfreq.py`、`checks/round3_metrics.py`、`checks/round3_figures.py`，详见 `results_round3/README.md`。

第四轮 Layered 分阶段更新顺序、均匀初模 only-Sw 对照、初始模型 α 敏感性、BG 诊断及深部照明/参数尺度/近似 Hessian 对角预条件另存于 `results_round4/`，运行脚本为 `checks/round4_run.py`、`round4_common.py`、`round4_checks.py`、`round4_metrics.py`、`round4_alpha_report.py`、`round4_figures.py`，详见 `results_round4/README.md`。
