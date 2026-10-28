#!/bin/bash
# Residual floors of the SX trial for the three slabs (2 numba threads).
#   MCDC_LIB=<hdf5lib-electrons> bash run_floors.sh
cd "$(dirname "$0")"
PY=${PY:-/opt/homebrew/Caskroom/miniforge/base/envs/arm64-mcdc-env/bin/python}
export NUMBA_NUM_THREADS=2
for T in 0.6 12 60; do
  "$PY" floor.py results/smc_T$T --cells 5 10 20 40 --orders 0 1 3 7 --G 20 --N-power 10 --R 4 > results/floor_T${T}_G20.log 2>&1
  "$PY" floor.py results/smc_T$T --cells 10 40 --orders 1 7 --G 60 --N-power 10 --R 4 > results/floor_T${T}_G60.log 2>&1
done
cat results/floor_T*_G*.log
