#!/usr/bin/env bash
# Wait for Section 3 grid, then run gas-density pair, summaries, selection and top-3 reg.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export LD_LIBRARY_PATH="/opt/intel/oneapi/tbb/2022.3/lib:/opt/intel/oneapi/compiler/latest/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OCL_ICD_VENDORS=/etc/OpenCL/vendors MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/reproduction/monitoring_2023:$PWD/reproduction/monitoring_2023/checks"
PY=/home1/hexc/miniforge3/envs/pyfwi/bin/python
D=reproduction/monitoring_2023/checks
OUT=runs/round5
mkdir -p "$OUT/logs"
while pgrep -f 'reproduction/monitoring_2023/checks/round5_run.py.*--out runs/round5/p5_cal' >/dev/null; do
  sleep 20
done
echo "GRID_OBSERVED_DONE $(date -Is)"
# gas density 0.30 diagnostic paired complete inversion
if [ ! -f "$OUT/p5_gas300_A/pcs_staged/final.npz" ]; then
  echo "START p5_gas300_A $(date -Is)"
  taskset -c 0-31 "$PY" "$D/round5_rho_gas_run.py" --out "$OUT/p5_gas300_A" \
    --label p5_gas300_A --rho-gas 300 --device 1:0 \
    > "$OUT/logs/p5_gas300_A.log" 2>&1
  echo "DONE p5_gas300_A $(date -Is)"
fi
taskset -c 0-31 "$PY" "$D/round5_posteval.py" --run "$OUT/p5_gas300_A" --device 1:0 > "$OUT/logs/posteval_gas300.log" 2>&1
"$PY" "$D/round5_make_manifest.py"
"$PY" "$D/round5_metrics.py" --manifest reproduction/monitoring_2023/results_round5/manifest.json \
  --out reproduction/monitoring_2023/results_round5/tables > "$OUT/logs/metrics_after_grid.log" 2>&1
"$PY" "$D/round5_select_reg.py" > "$OUT/logs/select_reg.log" 2>&1
"$PY" "$D/round5_gradient_analysis.py" > "$OUT/logs/grad_analysis_after_grid.log" 2>&1
bash "$D/round5_section3_reg_chain.sh" > "$OUT/logs/section3_reg_chain.log" 2>&1
echo "AFTER_GRID_PIPELINE_DONE $(date -Is)"
