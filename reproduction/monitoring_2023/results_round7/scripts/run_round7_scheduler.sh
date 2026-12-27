#!/bin/bash
set -u
export PYTHONPATH="$PWD/src:$PWD/reproduction/monitoring_2023:$PWD/reproduction/monitoring_2023/checks"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export LD_LIBRARY_PATH=/opt/intel/oneapi/tbb/2022.3/lib:/opt/intel/oneapi/compiler/latest/lib
export OCL_ICD_VENDORS=/etc/OpenCL/vendors
PY=/home1/hexc/miniforge3/envs/pyfwi/bin/python
"$PY" reproduction/monitoring_2023/checks/round7_scheduler.py --manifest runs/round7/jobs.json --root runs/round7 --device 0:1 --max-hours 7.5
