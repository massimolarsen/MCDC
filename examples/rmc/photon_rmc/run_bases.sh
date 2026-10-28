#!/bin/bash
# Energy-basis runs of photon_energy_bases.tex: bash run_bases.sh <case> ...
# Each case is "name:args"; one MC/DC job at a time, one rank.
cd "$(dirname "$0")"
PY=/opt/homebrew/Caskroom/miniforge/base/envs/arm64-mcdc-env/bin/python
export MCDC_LIB=/Users/massimolarsen/Documents/Repos/MCDC/hdf5lib-electrons
for case in "$@"; do
    name=${case%%:*}
    args=${case#*:}
    $PY -u rmc_basis.py $args --name results/$name --mode=numba --no-progress_bar \
        > results/$name.log 2>&1
    echo "== $name"
    grep "iter 1:\|iter 3:\|iter 7\|^M =\|A1:\|vs SMC\|rms rel\|Traceback\|Error" results/$name.log
done
