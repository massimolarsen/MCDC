# Proton CubeSat gate (100 MeV, mono, isotropic incident flux)

Derivations and discussion: `mcdc/rmc/writeups/proton/proton_gate.tex`.

    python prepare_lib.py <hdf5libProton>                  # lib/: TENDL links + Bragg stopping tables
    MCDC_LIB=$PWD/lib mpiexec -n 2 python smc.py --histories 1e6 --void 1e-12 --fel 0.01 \
        --name results/g2_1e6 --mode=numba --no-progress_bar
    MCDC_LIB=$PWD/lib python analyze.py trial results/g2_1e6 14
    MCDC_LIB=$PWD/lib python analyze.py compare results/g2_1e6 results/g4_fel005_1e6

Secondary neutrons off. Void = Si-28 at 1e-12 atoms/b-cm (a zero density divides by zero
in `mcdc/object_/material.py:428`). Every material uses a Bragg-additive stopping table
(`Material.add_stopping_power`) because MC/DC's nuclide sum omits the mass fractions.

| gate | result |
|---|---|
| G1 | 200 histories (python mode): data and stopping tables load, SV tallies of size 4V/A |
| G2 | 1e6 histories, 2 ranks: 6.76 min (1e5: 1.74 min incl. compile), ~0.67 ms core time per history; nuclear collisions per source proton M = 0.097 |
| G3 | straight-ahead CSDA trial with non-elastic removal: delta = -0.001, +0.010, +0.006, -0.008 (obc, eps, adcs, comms; SMC rel. errors 0.9, 0.7, 0.5, 2.6%); total-nuclear removal: +0.05 to +0.09; no removal: -0.04 to -0.06. Spectral half-L1 1.6-2.2% (comms 4.1%) vs noise floor 0.3-0.7%. 1.6 s per SV on one core |
| G4 | fel 0.02 / 0.01 / 0.005: SV totals unchanged (abs z <= 0.52); mean energy shifts linearly with fel (~0.2 MeV per 0.005), from start-of-step scoring; trial L1 vs fel 0.005 falls to 1.3-1.7% |

Verdict: the trial is already within ~1% on SV totals at ~1e-3 of SMC's cost, so an RMC
correction would only matter below that level. The blocker is the operator: MC/DC's
condensed-history step has no step-independent limit, and the delta-in-energy trial's
residual against a Boltzmann-Fokker-Planck operator has delta' and delta'' terms that cannot
be sampled. Next experiment: a standalone slab prototype with a Markov (exponential-length)
condensed step and a trial smooth in energy, measuring ||r||/||q|| and the RMC/SMC FOM.
