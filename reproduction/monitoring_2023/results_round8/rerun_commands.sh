#!/bin/bash
# Round 8 exploratory follow-up (30 Hz actual source, single A10 OpenCL 0:1, CPU 0-31)
set -u
export PYTHONPATH="$PWD/src:$PWD/reproduction/monitoring_2023:$PWD/reproduction/monitoring_2023/checks"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export LD_LIBRARY_PATH=/opt/intel/oneapi/tbb/2022.3/lib:/opt/intel/oneapi/compiler/latest/lib
export OCL_ICD_VENDORS=/etc/OpenCL/vendors
PY=/home1/hexc/miniforge3/envs/pyfwi/bin/python

# 1. Inverse-Ricker source-spectrum weighting, 1x10 low-dimensional stage, cutoff 10 Hz, 100 L-BFGS iters
taskset -c 0-31 "$PY" -u reproduction/monitoring_2023/checks/round8_deconv.py \
  --out runs/round8/d1_deconv_1x10_c10 --label d1_deconv_1x10_c10 \
  --grid 1x10 --variant deconv --schedule 10:100 \
  --floor 0.01 --cap 100 --fmin 2 --fmax-extra 2 --device 0:1

# 2. Plain-L2 full 2-D release refinement on the same 30 Hz observations
taskset -c 0-31 "$PY" -u reproduction/monitoring_2023/checks/round8_deconv.py \
  --out runs/round8/rel_raw_d1_2d --label rel_raw_d1_2d \
  --grid 100x100 --variant raw --schedule 10:10,20:10,25:10,35:10,40:10,55:10 \
  --init-model runs/round8/d1_deconv_1x10_c10/final_model.npz --device 0:1
