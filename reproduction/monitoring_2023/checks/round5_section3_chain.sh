#!/usr/bin/env bash
# Round 5 Section 3 calibration grid: 5 xi x 6 beta full six-band baselines.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export LD_LIBRARY_PATH="/opt/intel/oneapi/tbb/2022.3/lib:/opt/intel/oneapi/compiler/latest/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OCL_ICD_VENDORS=/etc/OpenCL/vendors MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/reproduction/monitoring_2023:$PWD/reproduction/monitoring_2023/checks"
PY=/home1/hexc/miniforge3/envs/pyfwi/bin/python
D=reproduction/monitoring_2023/checks
OUT=runs/round5
mkdir -p "$OUT/logs"
for xi in 0.01 0.1 1 10 100; do
  for beta in 0.1 1 10 100 1000 10000; do
    label="p5_cal_xi${xi}_beta${beta}"
    if [ -f "$OUT/$label/summary.json" ] && [ -f "$OUT/$label/pcs_staged/final.npz" ]; then
      echo "SKIP $label"; continue
    fi
    echo "START $label $(date -Is)"
    taskset -c 0-31 "$PY" "$D/round5_run.py" --out "$OUT/$label" --label "$label" --device 1:0 \
      --frequencies A --fdom 30 --duration 0.8 --iterations 10 \
      --xi "$xi" --beta "$beta" --tikhonov-x 0.01 > "$OUT/logs/$label.log" 2>&1
    echo "DONE $label $(date -Is)"
  done
done
echo "SECTION3_GRID_DONE $(date -Is)"
