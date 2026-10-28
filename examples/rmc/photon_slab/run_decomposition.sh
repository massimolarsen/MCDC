#!/bin/bash
# Separate the angular, spatial and energy shares of the SX floor (2 numba threads):
# vary one of (L, K, G) with the other two at their finest values, for each slab; and
# check SMC noise in the projected Q~ with two independent 12 cm references.
#   MCDC_LIB=<hdf5lib-electrons> bash run_decomposition.sh
cd "$(dirname "$0")"
PY=${PY:-/opt/homebrew/Caskroom/miniforge/base/envs/arm64-mcdc-env/bin/python}
export NUMBA_NUM_THREADS=2
A="--N-power 9 --R 4"
for T in 0.6 12 60; do
  "$PY" floor.py results/smc_T$T --cells 40 --orders 0 3 15 --G 60 $A --tag _angle > results/dec_T${T}_angle.log 2>&1
  "$PY" floor.py results/smc_T$T --cells 5 20 --orders 7 --G 60 $A --tag _space > results/dec_T${T}_space.log 2>&1
  "$PY" floor.py results/smc_T$T --cells 40 --orders 7 --G 30 $A --tag _energy > results/dec_T${T}_energy.log 2>&1
done
# SMC-noise check at the finest trial: reference seed 2 alone and the average of both
"$PY" floor.py results/smc_T12_s2 --cells 40 --orders 7 --G 60 $A --tag _seed2 > results/dec_T12_seed2.log 2>&1
"$PY" floor.py results/smc_T12 results/smc_T12_s2 --cells 40 --orders 7 --G 60 $A --tag _avg > results/dec_T12_avg.log 2>&1
grep -H "eps" results/dec_*.log
