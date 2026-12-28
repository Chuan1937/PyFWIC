#!/usr/bin/env bash
# Run regularization refinement (0,0.001,0.1,1) for the stable top-3 calibration settings.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export LD_LIBRARY_PATH="/opt/intel/oneapi/tbb/2022.3/lib:/opt/intel/oneapi/compiler/latest/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OCL_ICD_VENDORS=/etc/OpenCL/vendors MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/reproduction/monitoring_2023:$PWD/reproduction/monitoring_2023/checks"
PY=/home1/hexc/miniforge3/envs/pyfwi/bin/python
D=reproduction/monitoring_2023/checks
OUT=runs/round5
mkdir -p "$OUT/logs"
readarray -t specs < <("$PY" - <<'PY'
import json
from pathlib import Path
d=json.load(open('reproduction/monitoring_2023/results_round5/top3.json'))
for r in d['selected_top3']:
    print(f"{r['xi']:g} {r['beta']:g}")
PY
)
for spec in "${specs[@]}"; do
  read -r xi beta <<< "$spec"
  for reg in 0 0.001 0.1 1; do
    label="p5_reg_xi${xi}_beta${beta}_reg${reg}"
    if [ -f "$OUT/$label/summary.json" ] && [ -f "$OUT/$label/pcs_staged/final.npz" ]; then
      echo "SKIP $label"; continue
    fi
    echo "START $label $(date -Is)"
    taskset -c 0-31 "$PY" "$D/round5_run.py" --out "$OUT/$label" --label "$label" --device 1:0 \
      --frequencies A --fdom 30 --duration 0.8 --iterations 10 \
      --xi "$xi" --beta "$beta" --tikhonov-x "$reg" > "$OUT/logs/$label.log" 2>&1
    echo "DONE $label $(date -Is)"
  done
done
echo "SECTION3_REG_DONE $(date -Is)"
