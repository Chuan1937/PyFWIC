# Round 8 exploratory follow-up: 30 Hz source-spectrum-weighted (deconvolution-like) PCS inversion

This directory is an exploratory follow-up to Round 7, created after asking why
Round 7 still did not recover middle/deep Sw from uniform M0.  It keeps all
previous rounds/results unchanged and is intentionally labelled exploratory.

## Motivation

Round 7 showed that starting from uniform M0=(0.30, 0.05, 0.20), plain 30 Hz
waveform L2 + horizontal Tikhonov inversion does not move Sw to the true layers
(0.2/0.5/0.8).  The 30 Hz Ricker wavelet has a weak but non-zero low-frequency
tail (amplitude at 5 Hz is ~7.4% of its peak, at 10 Hz ~27%), while the plain
L2 objective is dominated by the 20-40 Hz band and falls into a cycle-skipped /
PCS-crosstalk local minimum.  No extra source frequency or extra observation is
introduced here: the same 30 Hz observations are used, but the residual is
weighted by an inverse-Ricker spectrum gain (zero-phase symmetric filter) so
that the existing low-frequency content of the 30 Hz data is used.

The filter is symmetric and applied to the residual before L2; its adjoint is
the same filter applied to the weighted residual, so the objective and gradient
remain internally consistent.  A finite-difference directional check passed
(signs agree; max relative discrepancy at h=3e-4 was 1.3e-3 for phi, 3.8e-3
for cc and 1.1e-3 for sw on the 1x10 test).

## Main result (30 Hz actual source, uniform M0, unknown interfaces, one A10)

| run | setup | Sw top/mid/deep mean | Sw mid/deep RMSE | Sw NRMSE | six-param NRMSE | DV NRMSE Vp/Vs/rho |
|---|---|---|---|---|---|---|
| `A_M0_c43` (round7) | plain L2 full 2D from M0 | 0.201 / 0.204 / 0.198 | 0.296 / 0.602 | 0.648 | 0.646 | 0.625 / 0.621 / 0.668 |
| `M_lowdim_release` (round7) | plain L2 1x10 L-BFGS 100 it + 2D release | 0.148 / 0.610 / 0.496 | 0.236 / 0.375 | 0.433 | 0.231 | 0.044 / 0.202 / 0.053 |
| `d1_deconv_1x10_c10` (round8) | inverse-Ricker weighted 1x10, cutoff 10 Hz, 100 it | 0.180 / 0.582 / 0.618 | 0.154 / 0.244 | 0.283 | 0.194 | 0.070 / 0.127 / 0.089 |
| `rel_raw_d1_2d` (round8, final 2D) | d1 → plain-L2 full-2D release (10/20/25/35/40/55 Hz, 10 it each) | 0.180 / 0.583 / 0.618 | 0.154 / 0.243 | **0.2826** | **0.1792** | **0.037 / 0.127 / 0.056** |
| `C_s8_c43` (round7 reference) | truth-assisted smoothed initial model | 0.224 / 0.501 / 0.773 | 0.073 / 0.048 | 0.092 | 0.070 | 0.055 / 0.069 / 0.050 |

The `rel_raw_d1_2d` result is the first configuration in these rounds that
starts from uniform M0, uses only the 30 Hz observations, has unknown
interfaces and is released to 100x100 full 2D, while meeting the Round 6
screening line: middle Sw mean ≥ 0.40, deep Sw mean ≥ 0.60, Sw NRMSE < 0.30.
It improves Sw NRMSE from 0.433 (`M_lowdim_release`) to 0.283 and six-parameter
NRMSE from 0.231 to 0.179.

Sensitivity screens:
- stronger low-frequency gain (`d4`: cap≈64, Sw means 0.531/0.551, Sw NRMSE 0.300) and
  weaker gain (`d5`: cap=25, Sw means 0.654/0.567, Sw NRMSE 0.322) are worse
  than the `d1` setting (gain cap 100, floor 0.01, fmin 2 Hz, actual max gain≈36).
- continuing 100 more weighted iterations from d1 (`d3`) moves Sw means to
  0.637/0.664 but raises Sw NRMSE to 0.319 and six-parameter NRMSE to 0.269,
  so d1 was retained.
- a separate 3-layer movable-interface PCS parameterization with plain L2
  (`runs/round8/l1_layers3_c43`, exploratory, not committed) collapsed the
  second interface to the model bottom and did not improve; it is kept in
  `runs/round8/` for audit.

## Honest limitations

- Deep Sw mean 0.618 is still below the true 0.8 (and middle 0.583 is above 0.5);
  Sw profile remains smooth/oscillatory rather than exact piecewise-constant
  layers.  This is substantial progress, not a claim of exact truth recovery.
- Clay content NRMSE (0.466) remains high because of the PCS→DV trade-off null
  direction; DV Vp/rho are accurate (NRMSE 0.037/0.056) but Vs NRMSE is 0.127.
- No holdout/noise robustness or time-lapse monitoring validation has been run
  for this new weighting yet; it is an exploratory Round 8 result.

## Files and reproducibility

- Code: `reproduction/monitoring_2023/checks/round8_deconv.py`
- Full 2D final model: `configs/final_2d_model.npz`
- Per-run summaries: `configs/*_summary.json`
- Summary CSV: `tables/round8_summary.csv`
- Figures: `figures/Fig04.png/pdf`, `figures/Fig05.png/pdf` (fixed paper scales)
- Exact commands: `rerun_commands.sh`

Resource compliance: all experiments used only the idle physical A10 GPU 1
(OpenCL `0:1`), `taskset -c 0-31`, `OMP_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1`, one process at a time; heavy jobs were launched
detached (`setsid --fork`, PPID 1, opencode environment variables cleared) and
logged under `runs/round8/logs/`.
