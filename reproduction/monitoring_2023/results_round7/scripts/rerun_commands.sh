#!/bin/bash
# Round 7 rerun commands (Layered, one A10 OpenCL 0:1, CPU cores 0-31)
set -u
export PYTHONPATH="$PWD/src:$PWD/reproduction/monitoring_2023:$PWD/reproduction/monitoring_2023/checks"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export LD_LIBRARY_PATH=/opt/intel/oneapi/tbb/2022.3/lib:/opt/intel/oneapi/compiler/latest/lib
export OCL_ICD_VENDORS=/etc/OpenCL/vendors
PY=/home1/hexc/miniforge3/envs/pyfwi/bin/python
# 1. Prechecks (GPU directional/chain + observations) and Marmousi CPU audit
taskset -c 0-31 "$PY" -u reproduction/monitoring_2023/checks/round7_checks.py --out runs/round7/checks --device 0:1
"$PY" reproduction/monitoring_2023/checks/round7_marmousi.py --out runs/round7/cpu
# 2. Manifest + single-GPU resumable scheduler
"$PY" reproduction/monitoring_2023/checks/round7_plan.py --out runs/round7/jobs.json --phase all
taskset -c 0-31 "$PY" -u reproduction/monitoring_2023/checks/round7_scheduler.py \
  --manifest runs/round7/jobs.json --root runs/round7 --device 0:1 --max-hours 7.5
# 2b. Extra simplified single-parameter monitor examples (not in jobs.json; report scans runs/round7/simple)
mkdir -p runs/round7/simple runs/round7/logs
for p in phi sw; do
  taskset -c 0-31 "$PY" -u reproduction/monitoring_2023/checks/round7_monitor_simple.py \
    --out runs/round7/simple/$p --label simple_$p --param $p --device 0:1 --plot \
    --cutoffs 10,20,25,35,40,55 --iterations 10 > runs/round7/logs/simple_$p.log 2>&1
done
# 3. Regenerate tables/figures/README from completed run directories
"$PY" -u reproduction/monitoring_2023/checks/round7_report.py \
  --root runs/round7 --out reproduction/monitoring_2023/results_round7 --clean
