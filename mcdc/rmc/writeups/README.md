# RMC write-ups

LaTeX notes for `mcdc/rmc`, grouped by topic. Each `.tex` builds on its own
(`\input{../preamble}`); run `pdflatex` inside its folder.

- `method/`: the RMC method itself.
  - `rmc_math.tex`: residual, iterations, correction passes (slab).
  - `scattering_correction_samplers.tex`: pointwise vs integrated samplers of r_s.
  - `residual_allocation.tex`: allocating correction-pass histories between terms.
  - `basis_study.tex`: projection quadrature, residual-norm and reference-operator
    qualifications for the 3D trial-space screening experiments.
- `kernels/`: inverted emission kernels, one note per ENDF law, and the
  sampling-vs-inverted verification (`verification/verify_laws.py` writes
  `figures/<case>/`).
- `bases/`: trial spaces beyond piecewise constant (linear in space, energy and
  angle; the self-shielded energy basis).
- `cartesian_3d/`: the 3D Cartesian solver.
  - `cartesian_3d.tex`: angular patches, the patch transfer and the face residual.
  - `tabulated_correction.tex`: correction passes with the tabulated in-scatter kernel.
  - `spatial_bases.tex`: linear and quadratic spatial bases (discontinuous and
    continuous) and the `flux-xyz` tally moments.
  - `streaming_source.tex`: experimental characteristic source trials, unbiased
    randomized inner and baseline integration, error accounting and scope.
- `proton/proton_gate.tex`: CE proton RMC gate for the CubeSat: MC/DC's
  condensed-history operator, its step-size limit, the straight-ahead CSDA trial and
  its residual, measurements (`examples/rmc/space/proton`).
- `proton/proton_rmc_0d.tex`: iterative RMC on MC/DC's proton condensed-history step,
  written as a Markov chain on step-start energy (so RMC is exact for MC/DC at a given
  step size; this replaces the Fokker-Planck framing of `proton_gate.tex`); flat vs CSDA
  energy bases, residual floors vs bins, FOM vs SMC, nuclear-reaction (P1) requirements and
  the slab/3D outlook (`examples/rmc/proton_rmc`).
