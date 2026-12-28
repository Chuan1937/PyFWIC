#!/bin/bash
# Round 9 full reproduction commands (serial single A10 GPU 1 via OpenCL 0:1,
# CPU affinity 0-31, one thread per BLAS, detached via setsid --fork or run
# interactively).  Truth is only used to synthesize observations and score
# post-hoc metrics.  All output paths are under runs/round9 and results_round9.
set -euo pipefail
cd "$(dirname "$0")/../.."   # repository root
export PYTHONPATH="$PWD/src:$PWD/reproduction/monitoring_2023:$PWD/reproduction/monitoring_2023/checks"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export LD_LIBRARY_PATH=/opt/intel/oneapi/tbb/2022.3/lib:/opt/intel/oneapi/compiler/latest/lib
export OCL_ICD_VENDORS=/etc/OpenCL/vendors
PY=/home1/hexc/miniforge3/envs/pyfwi/bin/python
run() { taskset -c 0-31 "$PY" -u "$@"; }

# 0. New metrics on pre-existing references R0-R3
run reproduction/monitoring_2023/checks/round9_metrics.py \
  --out reproduction/monitoring_2023/results_round9/tables

# 1. P0-A spectral/injection audit + pipeline adjoint and directional checks
run reproduction/monitoring_2023/checks/round9_spectral_audit.py \
  --out runs/round9/spectral_audit --device 0:1 --fd-check

# 2. P0-A 30-step gain/window/pad screen with fixed 5-train/2-val split [1,5]
for spec in \
  "scr_raw --variant raw" \
  "scr_sqrt --variant sqrt --floor 0.01" \
  "scr_wiener_e001 --variant wiener --eps 0.01" \
  "scr_wiener_e003 --variant wiener --eps 0.03" \
  "scr_wiener_e010 --variant wiener --eps 0.10" \
  "scr_invsqrt_e001 --variant invsqrt --eps 0.01" \
  "scr_invsqrt_e003 --variant invsqrt --eps 0.03" \
  "scr_invsqrt_e010 --variant invsqrt --eps 0.10" \
  "scr_deconv --variant deconv --floor 0.01" \
  "scr_deconv_fmin3 --variant deconv --floor 0.01 --fmin 3" \
  "scr_deconv_fmin4 --variant deconv --floor 0.01 --fmin 4" \
  "scr_deconv_c8 --variant deconv --floor 0.01 --schedule 8:30" \
  "scr_deconv_c12 --variant deconv --floor 0.01 --schedule 12:30" \
  "scr_deconv_taper05 --variant deconv --floor 0.01 --taper-frac 0.05" \
  "scr_deconv_taper10 --variant deconv --floor 0.01 --taper-frac 0.10" \
  "scr_deconv_demean --variant deconv --floor 0.01 --demean" \
  "scr_deconv_nfft2048 --variant deconv --floor 0.01 --nfft 2048" \
  "scr_deconv_nfft801 --variant deconv --floor 0.01 --nfft 801"; do
  set -- $spec; label=$1; shift
  run reproduction/monitoring_2023/checks/round9_invert.py \
    --out runs/round9/screen/$label --label $label --grid 1x10 \
    --holdout-shots 1,5 --variant deconv --schedule 10:30 --device 0:1 "$@"
done

# 3. d1 same-trajectory checkpoints 10/20/40/60/80/100 + directional check
run reproduction/monitoring_2023/checks/round9_invert.py \
  --out runs/round9/d1_traj --label d1_traj --grid 1x10 \
  --variant deconv --eps 0.01 --floor 0.01 --cap 100 --fmin 2 --fmax-extra 2 \
  --schedule 10:100 --save-steps 10,20,40,60,80,100 --fd-check --device 0:1

# 4. 100-step candidate comparisons (mixed mechanisms)
run reproduction/monitoring_2023/checks/round9_invert.py \
  --out runs/round9/candidates/cand_invsqrt_e001 --label cand_invsqrt_e001 \
  --grid 1x10 --holdout-shots 1,5 --variant invsqrt --eps 0.01 --schedule 10:100 --device 0:1
run reproduction/monitoring_2023/checks/round9_invert.py \
  --out runs/round9/candidates/cand_wiener_e001 --label cand_wiener_e001 \
  --grid 1x10 --holdout-shots 1,5 --variant wiener --eps 0.01 --schedule 10:100 --device 0:1
run reproduction/monitoring_2023/checks/round9_invert.py \
  --out runs/round9/candidates/cand_sqrt --label cand_sqrt \
  --grid 1x10 --holdout-shots 1,5 --variant sqrt --floor 0.01 --schedule 10:100 --device 0:1
run reproduction/monitoring_2023/checks/round9_invert.py \
  --out runs/round9/candidates/cand_deconv_fmin3 --label cand_deconv_fmin3 \
  --grid 1x10 --holdout-shots 1,5 --variant deconv --floor 0.01 --fmin 3 --schedule 10:100 --device 0:1
run reproduction/monitoring_2023/checks/round9_invert.py \
  --out runs/round9/candidates/cand_deconv --label cand_deconv \
  --grid 1x10 --holdout-shots 1,5 --variant deconv --floor 0.01 --schedule 10:100 --device 0:1
run reproduction/monitoring_2023/checks/round9_invert.py \
  --out runs/round9/candidates/cand_deconv_taper10 --label cand_deconv_taper10 \
  --grid 1x10 --holdout-shots 1,5 --variant deconv --floor 0.01 --taper-frac 0.10 --schedule 10:100 --device 0:1

# 5. Alternate-start stability runs for validation top-set and selection
for spec in \
  "cand_wiener_e001 --variant wiener --eps 0.01 --floor 0.01" \
  "cand_invsqrt_e001 --variant invsqrt --eps 0.01 --floor 0.01" \
  "cand_deconv --variant deconv --floor 0.01 --fmin 2 --fmax-extra 2"; do
  set -- $spec; label=$1; shift
  run reproduction/monitoring_2023/checks/round9_invert.py \
    --out runs/round9/altstarts/alt_$label --label alt_$label --grid 1x10 \
    --init-spec perturb --holdout-shots 1,5 --schedule 10:100 --device 0:1 "$@"
done
run reproduction/monitoring_2023/checks/round9_select.py \
  --out reproduction/monitoring_2023/results_round9/selection

# 6. Locked selected filter -> all-7-shot rerun and raw full-2D release
# (commands are the same as run_select_final.py; selected = cand_invsqrt_e001)
run reproduction/monitoring_2023/checks/round9_invert.py \
  --out runs/round9/final_selected_7shot --label selected7_cand_invsqrt_e001 \
  --grid 1x10 --variant invsqrt --eps 0.01 --floor 0.01 --cap 100 \
  --fmin 2 --fmax-extra 2 --schedule 10:100 --device 0:1
run reproduction/monitoring_2023/checks/round9_invert.py \
  --out runs/round9/final_selected_release --label selected_release_cand_invsqrt_e001 \
  --grid 100x100 --variant raw --schedule 10:10,20:10,25:10,35:10,40:10,55:10 \
  --init-model runs/round9/final_selected_7shot/final_model.npz --device 0:1

# 7. P0-A continuation: direct off, hard switch after 20, mixed lambda 1->0
for spec in \
  "raw100_h15 --variant raw --schedule 10:100" \
  "switch_after20 --variant deconv --floor 0.01 --schedule 10:20:1,10:80:0" \
  "mix_lambda --variant deconv --floor 0.01 --schedule 10:20:1,10:20:0.75,10:20:0.5,10:20:0.25,10:20:0"; do
  set -- $spec; label=$1; shift
  run reproduction/monitoring_2023/checks/round9_invert.py \
    --out runs/round9/a_extra/$label --label $label --grid 1x10 \
    --holdout-shots 1,5 --device 0:1 "$@"
done

# 8. P0-C curvature methods early/mid/late + Schur 12-iteration extension
run reproduction/monitoring_2023/checks/round9_curvature.py \
  --out runs/round9/curvature --device 0:1 --iterations 4 \
  --svd-threshold 0.001 --alternate
run reproduction/monitoring_2023/checks/round9_curvature.py \
  --out runs/round9/curvature_ext --device 0:1 \
  --states early=runs/round9/d1_traj/stage_01/iter_020_model.npz \
  --methods schur --iterations 12
run reproduction/monitoring_2023/checks/round9_invert.py \
  --out runs/round9/schur_ext_release --label schur_ext_release --grid 100x100 \
  --variant raw --schedule 10:10,20:10,25:10,35:10,40:10,55:10 \
  --init-model runs/round9/curvature_ext/early/schur_model.npz --device 0:1
run reproduction/monitoring_2023/checks/round9_invert.py \
  --out runs/round9/early_schur4_release --label early_schur4_release --grid 100x100 \
  --variant raw --schedule 10:10,20:10,25:10,35:10,40:10,55:10 \
  --init-model runs/round9/curvature/early/schur_model.npz --device 0:1

# 9. P0-B physical PCS Jacobian diagnostics (M0, d1 20/60/100; 3 h; offline filters)
run reproduction/monitoring_2023/checks/round9_jacobian.py \
  --out runs/round9/jacobian --device 0:1 \
  --state M0=M0 \
  --state d1_020=runs/round9/d1_traj/stage_01/iter_020_model.npz \
  --state d1_060=runs/round9/d1_traj/stage_01/iter_060_model.npz \
  --state d1_100=runs/round9/d1_traj/stage_01/iter_100_model.npz

# 10. P1 adaptive model-space release sequences
run reproduction/monitoring_2023/checks/round9_release.py \
  --out runs/round9/release --device 0:1 \
  --init-model runs/round9/d1_traj/stage_01/iter_100_model.npz \
  --sequences "seq_uniform=1x20:30,1x40:30;seq_lateral=3x20:30,9x40:30;bg_res=bg10_r10_x3:30;perparam=per_10_20_40:30;adaptive40=adaptive40:30"

# 11. P1 compressed ensemble-subspace ETKF with pure/observable priors
run reproduction/monitoring_2023/checks/round9_eki.py \
  --out runs/round9/eki --device 0:1 \
  --background-model runs/round9/d1_traj/stage_01/iter_100_model.npz \
  --holdout-shots 1,5 --ensemble-size 16 --iterations 3 \
  --seeds 101,202 --modes pure,observable --corr-lengths 2,5,10 \
  --amp-fraction 0.04 --pca-max-modes 12 --reg-alpha 0.05 --obs-r-dirs 10 \
  --refine-iters 30

# 12. Noise trials (30/20 dB white and low-frequency coloured, 5/2 split)
for spec in \
  "white30 white 30 5001" "white20 white 20 5001" \
  "colored30 colored 30 5001" "colored20 colored 20 5001"; do
  set -- $spec; label=$1; mode=$2; snr=$3; seed=$4
  run reproduction/monitoring_2023/checks/round9_invert.py \
    --out runs/round9/noise/$label --label $label --grid 1x10 \
    --holdout-shots 1,5 --variant invsqrt --eps 0.01 --floor 0.01 --cap 100 \
    --fmin 2 --fmax-extra 2 --schedule 10:100 --noise-mode $mode --snr-db $snr --noise-seed $seed --device 0:1
done
run reproduction/monitoring_2023/checks/round9_noise_audit.py \
  --out runs/round9/noise_audit \
  --runs "white30=runs/round9/noise/white30;white20=runs/round9/noise/white20;colored30=runs/round9/noise/colored30;colored20=runs/round9/noise/colored20"

# 13. Blind geometry + new noise seed test and full-2D release
run reproduction/monitoring_2023/checks/round9_invert.py \
  --out runs/round9/blind/blind_geometry_noise30 --label blind_geometry_1x10 \
  --grid 1x10 --truth-model blind_geometry --noise-mode white --snr-db 30 --noise-seed 314159 \
  --variant invsqrt --eps 0.01 --floor 0.01 --cap 100 --fmin 2 --fmax-extra 2 \
  --schedule 10:100 --device 0:1
run reproduction/monitoring_2023/checks/round9_invert.py \
  --out runs/round9/blind/blind_geometry_release --label blind_geometry_release \
  --grid 100x100 --truth-model blind_geometry --noise-mode white --snr-db 30 --noise-seed 314159 \
  --variant raw --schedule 10:10,20:10,25:10,35:10,40:10,55:10 \
  --init-model runs/round9/blind/blind_geometry_noise30/final_model.npz --device 0:1

# 14. Time-lapse monitoring: R2 paper-workflow Fig 6-8 and new candidate rerun
run reproduction/monitoring_2023/checks/round7_monitor.py \
  --out runs/round9/monitor_r2_r7style --baseline-label R2 \
  --baseline-checkpoint runs/round8/rel_raw_d1_2d/final_model.npz \
  --variants frozen_phi_cc,dd_frozen_phi_cc,joint --iterations 10 --device 0:1
run reproduction/monitoring_2023/checks/round7_monitor.py \
  --out runs/round9/monitor_selected_r7style --baseline-label selected \
  --baseline-checkpoint runs/round9/final_selected_release/final_model.npz \
  --variants frozen_phi_cc,dd_frozen_phi_cc --iterations 10 --device 0:1

# Round-9 enhanced monitor: regularization, dd weights, shared background,
# support re-evaluation, negative controls and three independent synthetic tests
BASE=/polaris/home/hexc/code/PyFWIC/runs/round8/rel_raw_d1_2d/final_model.npz
MON="reproduction/monitoring_2023/checks/round9_monitor.py"
SCHED="10:10,20:10,25:10,35:10,40:10,55:10"
for args in \
  "r2_fixed_noreg --fixed-background --dd-weight 0" \
  "r2_fixed_l1 --fixed-background --dd-weight 0 --reg-l1 0.001" \
  "r2_fixed_tv --fixed-background --dd-weight 0 --reg-tv 0.001" \
  "r2_fixed_l1tv --fixed-background --dd-weight 0 --reg-l1 0.001 --reg-tv 0.001" \
  "r2_fixed_dd01_l1tv --fixed-background --dd-weight 0.1 --reg-l1 0.001 --reg-tv 0.001" \
  "r2_fixed_dd1_l1tv --fixed-background --dd-weight 1 --reg-l1 0.001 --reg-tv 0.001" \
  "r2_fixed_puredd_l1tv --fixed-background --pure-dd --reg-l1 0.001 --reg-tv 0.001" \
  "r2_shared_dd01_l1tv --dd-weight 0.1 --reg-l1 0.001 --reg-tv 0.001 --fd-check"; do
  set -- $args; label=$1; shift
  run $MON --out runs/round9/monitor9/$label --label $label \
    --baseline-checkpoint $BASE --baseline-label R2 --scenario default \
    --schedule "$SCHED" --device 0:1 "$@"
done
run $MON --out runs/round9/monitor9/r2_fixed_dd01_l1tv_support \
  --label r2_fixed_dd01_l1tv_support --baseline-checkpoint $BASE --baseline-label R2 \
  --scenario default --fixed-background --dd-weight 0.1 --reg-l1 0.001 --reg-tv 0.001 \
  --support-reeval --schedule "$SCHED" --device 0:1
for args in \
  "neg_clean --scenario negative" \
  "neg_noise --scenario negative --noise-mode white --snr-db 30 --noise-seed-base 9100" \
  "neg_wavelet --scenario negative --wavelet-mismatch-hz 0.5" \
  "test_interface --scenario interface" \
  "test_undulating --scenario undulating" \
  "test_two_anomalies --scenario two_anomalies"; do
  set -- $args; label=$1; shift
  run $MON --out runs/round9/monitor9/$label --label $label \
    --baseline-checkpoint $BASE --baseline-label R2 --scenario default \
    --fixed-background --dd-weight 0.1 --reg-l1 0.001 --reg-tv 0.001 \
    --schedule "$SCHED" --device 0:1 "$@"
done
run $MON --out runs/round9/monitor9/selected_dd01_l1tv \
  --label selected_dd01_l1tv --baseline-checkpoint runs/round9/final_selected_release/final_model.npz \
  --baseline-label selected --scenario default --fixed-background --dd-weight 0.1 \
  --reg-l1 0.001 --reg-tv 0.001 --schedule "$SCHED" --device 0:1
run reproduction/monitoring_2023/checks/round9_monitor_gradcheck.py --device 0:1

# 15. Residual gathers / band spectra and aggregation
for spec in \
  "runs/round9/final_selected_release/final_model.npz runs/round9/residuals_selected selected_release" \
  "runs/round9/early_schur4_release/final_model.npz runs/round9/residuals_early_schur4 early_schur4_release" \
  "runs/round8/rel_raw_d1_2d/final_model.npz runs/round9/residuals_R2 R2_rel_raw_d1_2d"; do
  set -- $spec
  if [ -f "$1" ]; then
    run reproduction/monitoring_2023/checks/round9_residuals.py \
      --model "$1" --out "$2" --label "$3" --device 0:1
  fi
done
run reproduction/monitoring_2023/checks/round9_report.py \
  --primary-model runs/round9/early_schur4_release/final_model.npz
