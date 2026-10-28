#!/bin/bash
# SMC references for the three slab thicknesses (2 ranks, one job at a time).
#   MCDC_LIB=<hdf5lib-electrons> bash run_smc_all.sh
cd "$(dirname "$0")"
PY=${PY:-/opt/homebrew/Caskroom/miniforge/base/envs/arm64-mcdc-env/bin/python}
MPI=${MPI:-/opt/homebrew/Caskroom/miniforge/base/envs/arm64-mcdc-env/bin/mpiexec}
mkdir -p results
"$MPI" -n 2 "$PY" run_smc.py --thickness 0.6 --histories 2e6 --mode=numba --no-progress_bar > results/smc_T0.6.log 2>&1
"$MPI" -n 2 "$PY" run_smc.py --thickness 12 --histories 1e6 --mode=numba --no-progress_bar > results/smc_T12.log 2>&1
"$MPI" -n 2 "$PY" run_smc.py --thickness 60 --histories 5e5 --mode=numba --no-progress_bar > results/smc_T60.log 2>&1
grep -H "Total  " results/smc_T*.log
