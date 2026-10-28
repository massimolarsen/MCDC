# Iterative RMC on MC/DC's proton condensed-history chain (0D)

- `chain.py`: the step chain on step-start energy (step length, mean loss f E, Bohr
  straggling, clamps, 0.25 MeV cutoff, as `condensed_interactions.py` codes them), the
  flat and CSDA trial bases, the exact residual, its sampler, and a deterministic
  downward sweep used to check the operator.
- `run.py`: one compiled MC/DC program (Si-28 without nuclear data, point source in a
  2 m box) transporting banked SMC and RMC residual protons; replicas, z-scores, FOM.
- `floor.py`: residual floor of a basis from the projected sweep (no Monte Carlo).
- `check_signs.py`: MC/DC transports and tallies negative-weight protons linearly.

Results: `results.md`. Theory and verdict: `mcdc/rmc/writeups/proton/proton_rmc_0d.tex`.
