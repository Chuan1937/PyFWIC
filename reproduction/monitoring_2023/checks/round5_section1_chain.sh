#!/usr/bin/env bash
# Round 5 Section 1 CPU serial chain (single CPU OpenCL device; <=32 cores).
set -euo pipefail
cd "$(dirname "$0")/../../.."
export LD_LIBRARY_PATH="/opt/intel/oneapi/tbb/2022.3/lib:/opt/intel/oneapi/compiler/latest/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OCL_ICD_VENDORS=/etc/OpenCL/vendors
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/reproduction/monitoring_2023:$PWD/reproduction/monitoring_2023/checks"
PY=/home1/hexc/miniforge3/envs/pyfwi/bin/python
D=reproduction/monitoring_2023/checks
OUT=runs/round5
mkdir -p "$OUT/logs"

run_one() {
  local label=$1; shift
  if [ -f "$OUT/$label/summary.json" ] && [ -f "$OUT/$label/pcs_staged/final.npz" ] \
     && grep -q '"reference_30hz"' "$OUT/$label/summary.json"; then
    echo "SKIP completed $label"
    return
  fi
  echo "START $label $(date -Is)"
  "$PY" "$D/round5_run.py" --out "$OUT/$label" --label "$label" --device 1:0 "$@" \
      > "$OUT/logs/$label.log" 2>&1
  echo "DONE $label $(date -Is)"
}

# Single-band 10 Hz low-pass, 10 L-BFGS-B iterations, one Ricker dominant frequency
for spec in "005:5" "0075:7.5" "010:10" "015:15" "020:20" "030:30"; do
  tag=${spec%%:*}; f=${spec##*:}
  run_one "p5_single_f${tag}" --frequencies 10 --fdom "$f" --duration 0.8 \
      --iterations 10 --xi 0.1 --beta 1 --tikhonov-x 0.01
done

# Equal-budget six-band source-frequency sequences
run_one p5_seq_b --frequencies A --fdom "5,10,15,20,30,30" --duration 0.8 \
    --iterations 10 --xi 0.1 --beta 1 --tikhonov-x 0.01
run_one p5_seq_c --frequencies A --fdom "5,5,10,15,20,30" --duration 0.8 \
    --iterations 10 --xi 0.1 --beta 1 --tikhonov-x 0.01
run_one p5_seq_d --frequencies A --fdom "10,10,15,20,30,30" --duration 0.8 \
    --iterations 10 --xi 0.1 --beta 1 --tikhonov-x 0.01

# Window-change paired trials after 5 Hz delay/truncation check
for dur in 1.2 1.6; do
  for f in 5 30; do
    run_one "p5_window_t${dur}_f${f}" --frequencies 10 --fdom "$f" --duration "$dur" \
        --iterations 10 --xi 0.1 --beta 1 --tikhonov-x 0.01
  done
done
echo "SECTION1_CHAIN_DONE $(date -Is)"
