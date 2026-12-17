# CE-RMC investigation notes

Running log of findings and deferred fixes for the continuous-energy Residual Monte
Carlo implementation in `mcdc/rmc`.

## 1. Why the scattering residual r_s stalls convergence (2026-10-02)

**Observation.** If every iteration includes the scattering correction r_s
(T_bar − s_bar, with T_bar the true in-scatter of psi~ and s_bar its flat per-block
estimate), RMC stalls after 1–2 iterations near plain-SMC accuracy. If r_s is left out
(collision residual only), RMC converges exponentially, about 10–20x per iteration in
||eps~||. The error then settles on a flat floor that shrinks with G.

A = 1, c = 1/2, collision residual only, analytic reference:

| G  | ||eps~|| per iteration      | error floor (L∞, relative) |
|----|-----------------------------|----------------------------|
| 20 | 3.5 → 1e-2 → ... → 1e-14    | 1.3e-3                     |
| 50 | 3.5 → 2e-2 → ... → 6e-10    | 4.2e-4                     |

**Cause 1: the floor does not shrink.** RMC noise is proportional to the residual
norm. The collision residual can reach zero (at the fixed point of the binned
in-scatter operator). r_s cannot: even at the exact bin averages it holds the in-bin
shape of the in-scatter source. Measured exactly for A = 1:

| G   | ||r_s||_1 / in-scatter |
|-----|------------------------|
| 20  | 2.9%                   |
| 50  | 1.2%                   |
| 100 | 0.59%                  |

**Cause 2: pointwise E_in sampling inflates the variance about 485x.** The sampler
draws (E_in, E_out, mu_out). In diagonal (g' = g) blocks, T_bar is a kinematic triangle
(E_out < E_in for A = 1) while s_bar is flat, so the weights scale with the full
in-scatter norm instead of ||r_s||. At G = 100: E[w^2] = 1.36e-2 per history, against
2.8e-5 for an ideal sampler with weights of ±||r_s||_1.

**Fewer r_s particles does not help.** Weights carry the factor N / N_s, so r_s noise
grows like 1/sqrt(N_s). Scaling the weights down instead biases the answer.

## 2. Current scheme: two-phase schedule (implemented)

1. Iterate with the collision (+ edge) residual only. This converges exponentially to
   the fixed point of the binned in-scatter operator. That fixed point carries a small,
   G-dependent bias.
2. Optionally run `N_correction` final passes with the full residual (collision, edge,
   r_s, r_f) at the fixed point psi~*. Each pass estimates psi − psi~* without bias.
   The passes are averaged, not accumulated, so the correction's noise falls as
   1/sqrt(passes).

With the current r_s sampler, removing a bias of ~1e-3 needs many passes, because a
single pass has ~0.4x SMC noise at a 10% r_s budget.

### 2a. Bin-averaged Sigma_t in the collision-only phase (2026-10-02)

**Observation.** With the pointwise Sigma_t(E) in r_c = Q + S_bar - Sigma_t(E) psi~,
the collision-only phase still stalled for energy-dependent cross sections: O-16
(1-10 MeV, G = 50) had ||eps~|| flat after the first iteration and an error at the
noise level of one iteration (~8% rms against SMC). The A = 1, sigma ~ E^-1/2 case
stalled at a lower level (||eps~|| ~ 1e-4 of ||psi~||).

**Cause.** Same mechanism as r_s: for a piecewise-constant psi~, Sigma_t(E) psi~ keeps
the in-bin shape of Sigma_t(E). Its bin integral equals Sigma_bar_t psi~ dE exactly,
so that part of r_c has zero bin integral and never vanishes.

**Fix (implemented, `collision_xs="binned"`, the default).** The collision-only phase
uses the bin average Sigma_bar_t (the dissertation's assumption of constant flux and
cross sections within a bin, as in MC^2-3; [D] Secs. 3.4.3 and 4.4.1). The phase-1 residual then vanishes at the flat-flux-weighted
multigroup solution, reached exponentially. The in-bin part, (Sigma_bar_t -
Sigma_t(E)) psi~, is sampled with r_s in the correction passes, which always use the
pointwise Sigma_t(E). For constant cross sections nothing changes.

### 2b. 1D: face residuals stall the same way

In a slab, the edge residual -mu (psi~_R - psi~_L) delta(z - z_f) sits on the faces
while the collision residual is spread over the cell. The in-cell shape never vanishes,
so 1D iterations plateau at the noise of one iteration. Averaging the iterates after the plateau, or a
linear-in-z trial space, would reduce it. Not implemented.

### 2c. Tally energy tolerance and narrow source bins

MC/DC scores particles within 1e-5 eV (absolute) above a bin edge in the bin below. A
narrow source bin [E0 - delta, E0] has a large uncollided flux, so with delta = 0.01
about 1e-3 of it lands in the top collided bin (a ~6% error there for SMC). RMC is
unaffected in 0D: its fixed point is set by the binned equations, not by the tally.
The examples start the SMC source 3e-5 eV above the edge. For smooth collided flux
the net effect per bin is ~1e-5 / E (relative).

### 2d. Quadrature tolerance floor (2026-10-03)

The lowest-decade tolerance tol_low = 1e-10 applied to every row when the whole window
lies within one decade (Al-27 low, fuel rods). For tabulated data that target is below
the integrand's noise (inner angular integrals at TAU_TOLERANCE = 1e-10, table-lookup
round-off), so every piece refined to MAX_DEPTH = 30 and single rows ran for hours
(O-16, 1-10 eV scaled: 6 ms at 1e-8, 0.14 s at 1e-9, unfinished after hours at 1e-10).
At 1e-9 it is still ~1e4x slower than 1e-8 (O-16 row 90: 134 s vs 6 ms, same 7
digits): the angular transfer table is linear in theta between 8193 nodes, and each
node is an unlisted kink at that accuracy. Fixes: tol is clamped at TOLERANCE_FLOOR =
1e-8, tol_low defaults to 1e-8 (so the low-decade setting has no effect until the
angular table is made smoother, e.g. cubic in theta or kinks as breakpoints),
MAX_DEPTH is 20, and a piece is also accepted within its width share of tol times the
row magnitude. Remaining cost: continuum laws (U-235 MT-5, MT-91) take ~1e2 s per row
regardless of tolerance (many breakpoint panels); worth optimizing.

## 3. Deferred fix: low-variance r_s (deterministic E_in integration)

Evaluate r_s(E_out, mu_out) = sum_g',j' psi~_g'j' int_g' dE_in sum_r N sigma_r
tau_bar_r,j' − s_bar pointwise, with the E_in integral done deterministically. The
kinematic support limits it, e.g. E_in in [E_out, E_out / alpha] for elastic. Then sample
(E_out, mu_out) per bin with weights of about ±||r_s||_1. Expected variance reduction:
~485x at G = 100 for A = 1. Even then, the per-iteration r_s noise (about 1e-3 at 20k
histories, G = 100) is above the bias it removes (about 2e-4), so use it in the
final-correction phase rather than every iteration.

## 4. Other open items

- Higher-order (e.g. linear-discontinuous) trial space in energy: reduces both the bias
  and ||r_s||.
- Adaptive energy refinement near resonances and kinematic edges.
- Tally edge tolerance: MC/DC's absolute 1e-5 eV energy coincidence tolerance assigns
  particles near a bin edge to the lower bin. Narrow bins (e.g. a smeared monoenergetic
  source bin) must be much wider than 1e-5 eV.
- Upstream MC/DC bugs found along the way: Kalbach/Law 61 table bounds (fix branch
  `fix/inelastic-scattering-distribution-bounds`); energy-dependent inelastic yields
  stored as an integer 101 (fix branch `fix/energy-dependent-multiplicity`); delayed
  fission neutrons keep the parent energy (RMC runs use all-prompt fission).

## 5. Kernel coverage and verification (2026-10-03)

Every law MC/DC samples is now inverted (write-ups with the math and the
sampling-vs-inverted verification in `writeups/kernels/`, generated by
`writeups/kernels/verification/verify_laws.py`): elastic (target at rest, anisotropic COM
data), free gas (E <= 400 kT, isotropic COM only; the driver stops otherwise), level
scattering, tabulated/multi-table spectra and angles, fission (all prompt),
Kalbach-Mann, Law 61, evaporation, Maxwellian, N-body, and reactions with several
spectra and a tabulated yield. All 22 verification points pass (chi-square p from 0.16
to 0.96, yields to 4e-4 or better).

MC/DC bugs found while inverting, fixed on separate branches merged into feature/RMC:
- `fix/free-gas-temperature-nbody-scaling`: the free-gas target Maxwellian used a
  hard-coded 293.6 K, and its relative-speed rejection was inverted (it sampled an
  unweighted Maxwellian); N-body (Law 66) outgoing energies were the reduced variable
  times 1 MeV, independent of E (generator dropped NPSX and Ap). H-2 regenerated.
- `fix/evaporation-maxwellian-loading`: evaporation/Maxwellian temperature tables
  with no interpolation regions (ACE NR = 0) failed to load (C-12 could not be loaded
  at all); the Maxwellian interpolation dataset name differed between generator and
  loader.

Not inverted: anisotropic free gas (no closed form) and S(alpha, beta) (MC/DC does
not sample it yet).

## 6. External audit of feature/RMC at 22d1e6ae (2026-10-03)

Triage by how likely each finding is to affect real runs:

| # | Finding | Likelihood / impact | Status |
|---|---------|---------------------|--------|
| 1 | Integrated correction (`in_scatter_density`) splits E_in only at trial edges and support crossings, not at the cross-section grid; a narrow resonance missed by all 15 G-K nodes returns 0 (deterministic bias) | Likely in resonant materials; affects the correction passes only | Deferred (see below) |
| 2 | Pilot mass floor `0.1 abs(S_bar)` gives no or tiny support when signed psi~ makes S_bar ~ 0 while T != 0 | Exact zero is measure-zero; near-zero raises variance with negative/noisy psi~ | Deferred: build the floor from sum abs(psi~) M |
| 3 | Moment cache keyed without data contents, version, or effective quadrature; non-atomic writes | Real: data were regenerated three times this session | **Fixed**: key/provenance include the data SHA-256, `MOMENT_FORMAT_VERSION`, effective tolerances, N_theta, depth; validated on load; atomic rename |
| 4 | Rounded scatter/fission budget can give a small active term zero histories | Only when a term's mass < ~1/(2N); bias bounded by that term | Deferred: probabilistic term selection with 1/P weights, or one history minimum |
| 5 | `_neutron_inelastic_scattering_production_xs` reads the integer multiplicity (-1 for tabulated yields) | nu-production tally scores only, MT-5-type reactions | Deferred (MC/DC fix branch) |
| 6 | `m (gamma - 1)` speed-to-energy conversion cancels catastrophically (MC/DC and RMC kinematics) | Relative error ~1e-16 / (E / 470 MeV): 1e-6 at thermal, 1% at 1e-5 eV | Deferred (MC/DC fix branch; use beta^2 / (sqrt(1-beta^2)(1+sqrt(1-beta^2)))) |
| - | Phase-1 results shown as "RMC" without noting the binned bias | Communication | Deferred: record scheme/N_correction in output and labels |
| - | Dense G^2 J^2 storage, pilot repeated per rank, round-robin rows, unreported depth-limit acceptance, numba_only marker at import, CI data skips | Performance / diagnostics / test infrastructure | Deferred |

### Deferred fix for #1, and why it is not a convergence fix

Convergence (rate and floor) is limited by the piecewise-constant trial space, not by
quadrature: the moments are accurate to ~1e-8, the trial-space errors are 1e-3 to
1e-1. Finding 1 only affects whether the *correction passes* are unbiased in
resonance bins. It becomes essential with better trial spaces (a self-shielded basis
f_g ~ 1/(E Sigma_t) carries the full resonance structure; adaptive refinement makes
bins resonance-dominated), so do it as part of that work:

- Split the E_in integral at every non-smooth point: cross-section grid points in the
  kinematic window, reaction thresholds, the distributions' incident-energy grids,
  support crossings, trial-space edges, the 400 kT free-gas threshold; few Gauss points
  per smooth piece; drop the `K == 0` early acceptance at shallow depth.
- Cost is set by kinematic pruning: U-238 elastic needs E_in in [E', E'/alpha]
  (~1.7%), a few hundred of its ~2e5 points per evaluation.
- Wide-range reactions (fission: every E_in reaches every E'): product integration --
  per reaction, prefix sums of int sigma E^n dE (n = 0..3, exact for lin-lin data);
  approximate the smooth kernel by a low-order polynomial between its own breakpoints;
  each segment integral is then a few lookups, independent of the data density. For
  fission spectra the E_in dependence is only table interpolation, so the bin integral
  factorizes exactly: sum_k (int nu sigma_f w_k) chi_k(E').
- Precompute T at fixed nodes per outgoing bin in the cached moment library, so this
  cost is paid once per nuclide and grid.

## 7. Linear discontinuous energy basis (2026-10-03)

`energy_basis="linear"`: psi~(E) = psi~_0 + psi~_1 x_g(E) on each energy bin (Legendre
P_0, P_1 with x_g in [-1, 1]); z and mu stay piecewise constant for now.

Choice of continuity, from the literature: the Texas A&M ECMC work (Peterson, Morel,
Ragusa, M&C 2013 and thesis; Franke, Bruss, Morel 2013; Bolding, Morel 2017) used linear
discontinuous trial spaces in space and angle. Vermaak and Morel (JCP 2022) then showed
that spatial discontinuities are a pitfall: mu d/dz turns each jump into equal and
opposite face sources on the two sides of a face, which mostly cancel (piecewise-constant
RMC was 6.5x *less* efficient than SMC on a 1D slab, continuous linear 3x more). Only z
is differentiated by the transport operator (no d/dE without CSD, no d/dmu in slab
geometry), so: **continuous linear in z** (planned next), **discontinuous linear in E and
mu** (no residual cost, local projection, and real jumps at E0, alpha E0, mu = 0).

Pieces:
- Moments M[a', g', j', a, g, j] weight E_in by P_a' and E_out by P_a (same kernel
  evaluations; E_out is known at every inner node). Cache key includes `energy_order`
  (format version 3).
- Projected source S_bar_a = (2a+1)/(dE dmu) sum M psi~; collision-only iterations use
  the projected removal R[g, a, b] = (2a+1)/dE int Sigma_t P_a P_b (the Galerkin fixed
  point; for the constant basis this is the old bin-averaged Sigma_t).
- |r_c| masses are exact: c(E) - Sigma_t(E) psi~(E) is quadratic between xs grid points.
- Tally: new MC/DC track-length score `flux-energy-slope` (flux times x_g(E)); the
  coefficient is (2a+1) score / volume.

First results (A = 1 analytic, 20 bins, 500 histories/bin):
- Collision-only fixed point: bin averages within 2.5e-4 of exact (constant basis
  3e-3), P_1 coefficients within 0.09%; eps~ falls ~10x per iteration.
- Full-residual iterations (r_c + r_e + integrated r_s every iteration): constant
  basis converges 2 iterations then stalls at |eps~| ~1e-3, rms error 0.7-1%; linear
  converges 4 iterations (3.5, 0.19, 1.2e-2, 5.3e-4, 8.5e-5) and stalls at ~7e-5,
  rms error ~5e-4 (15-20x lower).

Linear basis, further findings (2026-10-03):
- RMC converges exactly to the deterministic Galerkin solution of the projected
  equations (A = 1 absorber: RMC vs direct solve of R psi = Q + S_bar[psi] with the same
  moments, 1e-16). O-16 1-10 MeV: that Galerkin solution is within 1.9% rms of SMC
  (constant-basis fixed point ~4.5%).
- Absorber at 100 P/B/I: the linear runs plateau at ~5e-10 for G = 50, 100, 200 alike.
  With exact (closed-form) moments the linear Galerkin error is 2.6e-10, 1.9e-11,
  3.6e-12 (about 4th order in h; constant: 8.1e-7, 2.1e-7, 5.2e-8, 2nd order, equal
  to the constant RMC plateaus). The common ~1e-7 relative floor is physics, not
  quadrature: MC/DC (and the inverted kernels) use relativistic elastic kinematics;
  the moment difference to the non-relativistic closed form is 1.4 E/mc^2 in every
  bin, and the analytic reference is non-relativistic. A relativistic reference is
  needed to see the linear basis' G-convergence below ~1e-7.
- Minimum histories: the P_1 coefficient is tallied as 3 x track length x x, so its
  noise per unit flux is ~sqrt(3) that of the average; the iteration's noise gain is
  ~sqrt(3) larger. Absorber: constant converges at 10 P/B/I (gain ~0.6), linear does
  not (~1.0) and needs ~3x the histories; O-16 1-10 MeV at 50 P/B/I diverges for the
  same reason. Antithetic mirrored-energy pairs with shared transport random numbers
  (now used for the linear basis' r_c + r_e) do not change this: most of a bin's flux
  in slowing down comes from in-scatter, not first flights.

## 8. 0D end-to-end kernel tests: C-12 and H-2 (2026-10-03)

`examples/rmc/c12`, `examples/rmc/h2` (phase 1 against SMC, 10^6 histories):
- H-2 1-20 MeV (N-body, A = 2 elastic): pass, rms z 0.98.
- C-12 1-30 MeV (elastic, levels, evaporation, KM with a tabulated yield): pass in
  flat-Sigma_t bins (rms z 1.25); the top bin 29-30 MeV is +4.4% (z = 6), unexplained.
- C-12 0.01-10 eV (free gas): not decisive at c = 0.9993 (phase 1 converges slowly
  and its bias is amplified by ~1/(1-c)). The free-gas moments match MC/DC's sampler
  directly (per-bin rms z ~1, upscatter fractions within 3e-4, conservation 2e-7).
- Fixes found by these runs: zero-width interpolation intervals at repeated grid
  energies (`grid_fraction` in evaluate.py; C-12 elastic angles repeat 20 MeV), and the
  free-gas isotropy guard now weights the next angular table by its interpolation
  fraction below the threshold (tolerance 1e-4; C-12's sampled anisotropy is 3e-6).
- z-scores of a scalar flux from SMC must treat the polar bins as correlated (in 0D
  every track scores both); assuming independence inflated z by up to sqrt(2).

## 9. Continuous linear spatial basis (2026-10-03)

`spatial_basis="linear"` (writeups/bases/continuous_linear_space.tex): nodal values on
z_edges, boundary conditions imposed on the trial space (vacuum incoming nodal values
zero, reflective tied to the mirror bin), so there is no face residual. New MC/DC
track-length scores `flux-z-slope` and `flux-z-energy-slope` give the cell P_1 moments
in z; the projection (`mcdc/rmc/space.py`) assembles hat-function moments and solves
the constrained mass system. The residual uses the linear interpolation of the nodal
in-scatter (no projection in z) and the streaming term -mu (Phi_{k+1} - Phi_k) / h_k.
Phase 2 supports the integrated sampler only.

- RMC converges to Pi psi, the L2 projection onto continuous linears. That projection
  is global and does **not** preserve cell averages; it preserves the hat moments of
  unconstrained nodes. Comparing Pi psi's cell averages with SMC cell tallies on the
  two-material vacuum slab (cells 2 mfp, source in cell 0) gave rms z = 16.6 although
  nothing was wrong; comparing interior hat moments (SMC from its flux and z-slope cell
  tallies) passes (`test_slab_against_smc_linear_z`).
- The phase-1 plateau of that slab did not drop (eps after the first iteration ~0.05,
  constant basis 0.02-0.09): with two polar bins, the in-bin mu shape of the streaming
  term (mu - mu_j) dPhi/dz is as large as the face residual it replaces. Linear
  discontinuous angle (writeups/bases/linear_discontinuous_angle.tex) or more polar bins
  should address this; the face-cancellation pitfall itself is gone.

## 10. Linear discontinuous angular basis (2026-10-04)

`angular_basis="linear"` (writeups/bases/linear_discontinuous_angle.tex), combinable with the
energy and spatial bases: coefficients c = b P + a per bin (energy a < P, angle b < 2).
Closed-form outgoing moment Pi^1 (`kinematics.azimuthal_bin_moments`, checked against
brute force to 2e-6); angular transfer tables A^{b'b}; the correction kernel returns
both incident moments from one adaptive integration; reflective boundaries flip the
slope's sign; MC/DC scores flux-mu-slope and its products with the energy and z slopes.

Slab tests (`examples/rmc/slab_bases`): all four spatial x angular combinations are
unbiased against SMC. At 200 histories per bin none lowers the phase-1 plateau; linear
angle plateaus slightly higher (eps ~0.08-0.13 vs 0.02-0.09). The plateau there is the
single-iteration noise, which the slope coefficients (~sqrt(3) noisier tallies) raise;
the trial-space gain needs more histories per bin to show.

## 11. 3D Cartesian solver, piecewise-constant trial space (2026-10-16)

Branch `feature/RMC-3D`. `mcdc.rmc.driver3d.run3d`, with the math in
`writeups/cartesian_3d/cartesian_3d.tex`:

- **Trial space:** constant on structured x-y-z cells x energy bins x angular patches
  (`patches.py`: polar-cosine x azimuthal edges, each patch inside one octant).
- **Residual** (`mesh3d.py`): the collision residual with binned in-scatter, plus the
  face residual -(Omega . e_a) D delta on all six faces of every cell, with vacuum or
  reflective boundaries per face (reflection maps patches; the layout must be
  symmetric).
- **Collision-only iterations only;** no correction passes yet.
- **Patch transfer table:** A_jj'(mu0) = int_{patch j'} (fraction of the scattering
  circle in patch j). The arc fractions are exact (circle-edge crossings); the
  incident-patch quadrature is 12-point Gauss panels split at every kink (cone and
  plane tangencies, corner passages, and the moving kinks meeting the patch's own phi
  edges). Without that last kink set, single entries were off by 1.5e-4; with it,
  4.5e-6 (transpose asymmetry). Row sums are exact, and the slab reduction holds to
  1e-8.
  - Rotation and mirror symmetry fill most columns; the table is MPI-parallel and
    cached on disk.
  - Cost: 8 octant patches, about 74 s on one process; 32 patches, about 10 min.
- **Shared energy machinery:** the kernel and cache code are shared with the slab
  solver. The kernel's isotropic shortcut now reads w_j w_j' / sum(w), bit-identical
  for polar bins. `nuclide_moments` takes the patch layout as its cache key.

Tests (`test_patches.py`, `test_mesh3d.py`, `test_driver3d.py`):
- **Pure-absorber box** against SMC per (cell, patch): rms z 0.97, max |z| 2.0. The
  residual is exact, so the iteration is unbiased. Bins no particle can reach stay
  exactly 0.
- **A = 1 infinite medium:** within 3e-3 of the analytic flux; ||eps|| falls about
  10x per iteration at 200 histories per bin.
- **The two-material slab built in 3D** against the slab solver's plateau mean: rms z
  1.13. Same fixed point.

The example `examples/rmc/verification_3d` plots RMC, SMC and the analytic references
together.

Unreachable-bin values (about 1e-4, absorber box), fixed 2026-10-16:
- Cause: MC/DC's tally filter puts directions within COINCIDENCE_TOLERANCE_DIRECTION
  (1e-5) of a polar or azimuthal bin edge into the lower bin. Residual particles drawn
  in an upward patch with mu < 1e-5 were scored in the downward one.
- Fix: `mesh3d` keeps sampled directions 2e-5 inside their patch, so the patch they are
  sampled in is the patch they are scored in.
- Not rerun.
- The 1D slab samplers have the same edge behavior at mu = 0, at a negligible level;
  not changed. The absorber's analytic reference is the exact ray integral, averaged by
scrambled Sobol quadrature, and agrees with SMC (rms z 1.13 on 4e5 histories).

Next:
- correction passes in 3D (the pointwise kernel f(E' -> E, Omega' . Omega) / 2 pi
  needs no azimuthal integral);
- linear bases;
- mixed-material cells;
- sparse M psi;
- Kobayashi and Ganapol-type benchmarks, with one group emulated by a synthetic
  nuclide of very large A.

The write-ups cite the M&C 2013 ECMC paper inconsistently: `continuous_linear_space.tex`
and `self_shielded_basis.tex` attribute it to Bolding and Morel, while their `peterson`
entries attribute the same title to Peterson, Morel and Ragusa. The new note uses
Peterson, Morel and Ragusa. Check and fix those two bibliographies.

## 12. Correction passes: histories by residual mass (2026-10-16)

`correction_allocation` (`writeups/method/residual_allocation.tex`):
- **"mass"** (the default with the integrated sampler): correction passes split
  their histories between r_c + r_e, r_s and r_f in proportion to their L1 masses.
  - This is the optimal stratified (Neyman) allocation when each term's weights have
    magnitude ~||r_i||_1.
  - r_c + r_e mass: exact.
  - r_s, r_f masses: the integrated sampler's pilot estimate of ||T - S_bar||_1,
    without its 0.1 |S_bar| proposal floor.
- **"fixed"**: the old `collision_fraction`. The pointwise sampler keeps it, because its
  weights are far from |r|-proportional.

A = 1, c = 1/2, G = 20, from the same fixed point (`examples/rmc/residual_allocation`):
- variance per pass is 10.8x lower (median per bin 9.8x);
- the means agree (max |z| 1.7).

The 0D prototype on `claude/rmc-residual-sampling-uyqnqi` had found the same ~10x
excess for the fixed split.

## 13. 3D correction passes with a tabulated in-scatter kernel (2026-10-16)

`run3d(..., N_correction=k, correction_nodes=(n_E, n_mu, n_phi))`
(`mcdc/rmc/correction3d.py`, `writeups/cartesian_3d/tabulated_correction.tex`). This is
option (c) of the handoff, chosen over the slab's integrated sampler because that one
is too slow. After the collision-only iterations, k passes sample the full residual
Q + T[psi~] - Sigma_t(E) psi~ (+ faces) from the last iterate; their corrections are
averaged and added (as in `run`).

- **T = sum psi~ U_m:** U_m is the bin-to-point scattering + fission kernel of each
  material.
  - It is tabulated once (and cached) at energy nodes per bin (uniform + the elastic
    kinks alpha E_edge) and at direction nodes per patch.
  - Only the fundamental patches are tabulated (rotation/mirror symmetry; 1 of 8
    for octants).
  - The patch integral is exact through the arc fractions F_j'(Omega, mu0).
- **Interpolation:** trilinear in (E, mu, phi), shifted per bin so that its average
  equals S_bar exactly.
- **Sampling:** the volume term is one term, ∝ a corner bound on |r| per sub-cell,
  with r evaluated at the point. Faces are sampled as in the iterations. Both share
  one CDF, so histories go to each term by mass.
- **Error:** `psi_sdev`, the conditional sampling error from pass-history tallies.
  The interpolated kernel retains deterministic interpolation bias; this is not
  included in `psi_sdev`. The exact-residual unbiasedness identity is conditional
  on using the exact kernel, not just matching its bin averages.

**A = 1 infinite medium (G = 21, 33.6k histories per pass):**

| Check | Result |
|---|---|
| Table vs exact kernel | 1.6e-7 |
| Fixed-point error | -1.1e-3 ... +1.3e-3 |
| Corrected, 8 passes | z within 3.3; error-pattern coefficient 0.31 +- 0.23 (1 = uncorrected) |
| Noise of one pass | 1.6e-3 per bin |
| Time | table 0.2 s; one pass about one iteration |

Fission is in U (isotropic lab, exact patch integral). It is not exercised until
the fast window.

**Pin cell (B), thermal, local runs** (G = 10 instead of 100, lattice variant, 4
ranks), 2026-10-16:

| Histories per bin | Behaviour after iteration 1 | Collision mass | Face mass |
|---|---|---|---|
| 5.2 | grows: error vs SMC rises every iteration | 0.53 | 1.03 |
| 50 | plateau at the noise of one iteration | 0.51 | 0.62 |
| 500 | plateau, sqrt(10) lower than at 50 | 0.51 | 0.60 |

‖q‖_1 = 1.

- At 5.2 per bin, the residual is larger than the source.
- The masses do not fall with more histories, so the residual is structural: with
  0.15-1 cm DG0 cells, the face jumps and the in-cell balance carry the streaming,
  and ‖r(psi~*)‖_1 ≈ 1.1 ‖q‖_1 at the fixed point.
- So each iteration and correction pass has about the per-history variance of an SMC
  solve, and the constant basis cannot beat SMC's FOM here (as in the absorber box).
  This is the handoff's M2 question (better spatial bases).
- The other lever is variance reduction that pairs the opposite-sign face and
  collision samples.

## 14. Polynomial spatial bases in 3D (2026-10-16)

`run3d(..., spatial_basis=...)` (`mcdc/rmc/space3d.py`, `polynomial3d.py`,
`writeups/cartesian_3d/spatial_bases.tex`):

| Basis | Kind | Unknowns |
|---|---|---|
| `dg1`, `dg2` | discontinuous, complete degree p | 4 / 10 per cell |
| `cg1`, `cg2` | continuous Q_p | nodal values |

**Representation and projection:**
- Everything runs on per-cell Legendre coefficients, so the residual, its sampling
  and the correction passes are shared.
- New MC/DC track-length scores `flux-xyz<a><b><c>` (exact 4-point Gauss per segment)
  give the cell moments.
- The DG projection is local. The CG projection is a Kronecker-product mass solve.
- CG imposes vacuum strongly; reflective boundaries keep a boundary residual.

**Sampling:** volume sub-cells and face bins share one CDF. Masses are the root mean
square of the spatial polynomial (orthogonality), and r is evaluated at the point.

**Reported result:** the last iterate's cell averages plus the *tallied* (unprojected)
cell averages of the correction pass. With an exact residual this is unbiased for
every basis; tabulated scattering adds interpolation bias. It avoids the global-projection mismatch of the 1D continuous basis
(§9).

**Scalar flux:** run3d also tallies the scalar flux per (cell, energy bin), so runs
with different bases and patch layouts compare against one SMC run.

**Histories:** N_per_bin counts per spatial unknown.

**Absorber box** (2 x 2 x 2, no scattering), corrected cell averages vs SMC, and the
residual masses relative to the source (rms bounds):

| Basis | z rms | Volume | Faces |
|---|---|---|---|
| dg1 | 1.02 | 1.1 | 0.71 |
| dg2 | 0.92 | 1.26 | 0.41 |
| cg1 | 0.84 | 2.0 | 0.03 |
| cg2 | 1.17 | 1.6 | 0.02 |

- Higher order shrinks the faces, and CG removes them, but the volume term (the
  in-patch angular variation of the streaming term with octant patches) does not
  fall.
- So the HPC sweep (`examples/rmc/submit_3d.sh`) also runs J = 32 patches.

**Unit tests:** run them with `--mode=numba`. Without `--mode`, `test/unit/conftest.py`
runs python mode first, and the RMC transport tests do run there (their `numba_only`
skip does not take effect), so they take hours.

## 15. Trial-space screening: characteristic source trials (2026-10-16, night)

`examples/rmc/basis_study/` projects a fine 3D S_N reference onto candidate trial
spaces and measures ||r(Pi psi)||_1/||q||_1, the residual an RMC correction pass
samples. It reproduces the measured RMC constant-basis residual of the thermal pin
(1.10 against 0.51 + 0.60). See `summary.md` there.

**Polynomial flux trial spaces** (energy x angle x space, original mesh): best r/q at
the original mesh.

| Problem | r/q | Trial space | Unknowns per cell-bin |
|---|---|---|---|
| Thermal lattice | 0.42 | E1 J32p2 dg2 | 3840 |
| Thermal isolated | 0.18 | J32p2 dg2 | 1920 |
| Fast lattice | 0.48 | J32p2 cg2 | 2352 |
| Absorber | 0.52 | J32p2 cg2 | 3000 |

- In these fine-group models, linear energy changes r/q by less than 0.01;
  this does not establish irrelevance for resolved resonances or full CE physics.
- P_N against patches with similar unknowns: roughly a tie.
- Space is the main lever in the absorber (cells are 1 mean free path).

**Streaming-exact trial:** psi~ = (Omega.grad + Sigma_t)^-1 (q + Q~), with Q~ a
projected *scattering source* (`project.streaming_exact`). Streaming is exact and
r = (I - S T^-1)(I - Pi) S psi. With Q~ flat and isotropic per cell and bin (1
unknown, the flat-source MOC approximation):

| Problem | r/q | Variance gain |
|---|---|---|
| Thermal lattice | 0.061 | about 270x |
| Thermal isolated | 0.041 | about 600x |
| Fast lattice | 0.051 | about 380x |

Higher orders reach 0.02-0.04. This is the best case (Q~ = Pi S psi).
These are historical screening values, not measured variance gains. The saved
study used an underresolved P7 quadrature and an indirect residual identity that
assumed the fixed-up reference shared the same linear inverse. The corrected
code uses stronger quadrature and constructs the trial directly; the tables
require regeneration. Norms based on absolute fine-cell averages can underestimate
pointwise L1 norms. See `writeups/method/basis_study.tex`.

**Open question:** a correction pass needs S psi~ pointwise, a small difference of
large terms (|r| about 2% of |S psi~|).
- `inner_cost.py` measures the ray-trace count needed for that accuracy in
  multigroup. Continuous energy adds an incoming-energy integral, with psi~(E')
  self-shielded along each ray.
- Proposed staging:
  1. Q~ from a deterministic or first-flight collision-probability solve of the
     flat-source equations (the transfer moments give the multigroup constants).
  2. Correction passes with an unbiased randomized-QMC estimate of S psi~ per residual
     particle.
- Literature (research agent): no published multi-D FOM for continuum RMC. Peterson's
  1D ECMC used linear-discontinuous space-angle bases with adaptivity. Exact regional
  weight cancellation in 3D (Belanger, Mancusi & Zoia, PRE 2021) is complementary.

## 16. Correctness fixes and a measured characteristic-source prototype

- Polynomial volume proposals now cover non-bilinear angular streaming departure.
  Corner values alone can all vanish while the interior residual is nonzero.
  Component-range bounds preserve support; manufactured tests exercise this case.
- Correction-table construction is timed separately from transport passes, so the
  FOM total includes it once. A clock-based regression checks both spatial paths.
- The harmonic projection rejects underresolved quadrature; signed streaming
  checks its full iterate and reports failure to converge.
- `examples/rmc/streaming_source` implements a one-group, heterogeneous 3D vacuum
  research estimator with a sampled flat-source solve, independently randomized
  trial tally and residual evaluation, and shared analog transport for RMC/SMC.
  Pilot proposals, forward and source-directed baseline alternatives, splitting,
  limited linear sources and antipodal inner rays are documented in
  `writeups/cartesian_3d/streaming_source.tex`.
- The acceptance matrix varies optical thickness, scattering ratio and source
  localization, keeping losses. Source construction, pilot, baseline and transport
  costs are included; baseline quadrature noise is not assumed zero. Raw independent
  runs and held-out-seed summaries are saved under the example.
- This remains early research. A win in some one-group configurations does not
  establish a broadly faster CE method. Localized sources and strongly scattering
  media are required stress tests, not cases to omit from the report.

## 17. C5G7 step 1: multigroup streaming-source RMC and the eps * M scaling (2026-10-18)

Branch `feature/RMC-c5g7`. Standalone research code in `examples/rmc/streaming_source`
(`c5g7_model.py`, `mg_solver.py`, `mcdc_crosscheck.py`). Math and results:
`writeups/c5g7/multigroup_streaming_source.tex`.

**Model.** C5G7 7-group data, square pins of equal area (3 cells per pin per axis),
water reflectors, vacuum outside. Default 25x25 pins x 100 cm (197k cells, 12,480
pin x axial response bins); with fission and the centre-pin source, k_s ~ 0.93.

**What failed, and why:**
- **Q~ from a previous Monte Carlo flux (the previous-step idea, cell by cell)**
  diverges: 1.4M cell-group unknowns are not resolved by 2e4 histories, and the noise
  feeds back through Q~; E[w^2] grew ~1e3 per step.
- **Deterministic flat-source Q~** (random-line MOC normalization, GMRES, ~90-110
  sweeps): stable, but the residual is set by the flat-source representation error:
  - eps = ||r||_1 / ||K phi~||_1 ~ 6.5% on a 9x9 lattice (converged in lines and inner
    rays; same with or without fission). 70% of it is in the water reflectors (thermal
    group); refining them 8x gives 3.6%. Subdividing the fuel did not help.
  - Case D (25x25, k_s ~ 0.93): ||K phi||_1 / ||q||_1 = M ~ 336, eps = 3.6% at 2^19
    lines, so ||r|| ~ 12 ||q|| and RMC's per-history variance is ~150x SMC's. The trial
    is still ~20% low in total fission: a 1-2% multiplication error amplified by
    1/(1 - k_s).
- **Inner rays:** K = 4 doubles E|w| against K >= 64; under-resolved line quadrature
  (2^14 for 197k cells) made the D trial 30% low.
- **Approximate regional cancellation of fission sites** (bounding experiment, biased):
  FOM vs SMC 0.008x (none), 0.019-0.044x (pin x 5 cm), 0.08-0.13x (5x5 pins x 20 cm)
  at 2e4 -> 2e5 histories. The gain grows about as N^0.4, still ~1e3x short of
  parity per step.

**Conclusion so far.** Per-history variance ratio ~ (eps M)^2, with M the collision
emissions per source neutron (collisions per neutron x 1/(1 - k_s)). For C5G7-like
near-critical water lattices M ~ 300, so a trial must be accurate to ~0.3% pointwise
to break even. No literature analysis of this scaling was found (research memo,
2026-10-18).

## 18. Polynomial collision sources and the first end-to-end FOM (2026-10-18)

**Basis screening on C5G7 data** (`examples/rmc/basis_study/c5g7_results.md`, ideal
projections of a converged S_N reference; reflective pin, 20 cm, vacuum in z):
- Fission on, M = 43: every polynomial flux space leaves r/q = 4.6-24 (best J32p1
  cg2, eps 10.6%). Streaming-exact (SX) trials with an isotropic collision source:
  dg0 eps 4.2% (r/q 1.8), dg1 0.6% (0.27), dg2 0.33% (0.15, still falling with mesh).
- Fission off, M = 10: SX dg2 r/q 0.034. A 3x3 lattice behaves like the pin.
- SX dg0 matches the flat-source solve's eps (3.6-4.4%): an independent cross-check.

**Linear/quadratic source in the RMC prototype**
(`examples/rmc/streaming_source/poly_source.py`; write-up "Polynomial collision
source"): closed-form segment integrals for a polynomial source (series below tau = 1,
checked to 7e-15), track mass matrices, same GMRES. D = 0 reproduces flat_source.
9x9 fission lattice (15k cells, M ~ 30), eps at 128 inner rays:

| lines | D=0 | D=1 | D=2 |
|---|---|---|---|
| 2^15 | 8.6% | 8.4% | 13.8% |
| 2^18 | 6.6% | 3.0% | 3.6% |
| 2^20 | - | 1.79% (r/q 0.53) | 1.71% (r/q 0.51) |

D=1 and D=2 are limited by the noise of the random-line quadrature (eps ~ L^-1/2);
fitting eps^2 = b^2 + a/L gives a floor of ~1.1% for D=1 and < 0.5% for D=2. The
solve cost is 400 s (D=1) / 740 s (D=2) at 2^20 on 8 cores.

**End to end, 9x9, 2e4 histories, D=1/D=2 at 2^20 lines, 16 inner rays:**
- SMC: 0.1 s, total-fission rel 0.66%. RMC: 20 s (D=1) / 39 s (D=2), rel 0.83% / 0.76%.
  FOM on total fission 1.9e5 (SMC) vs 733 / 442; per bin 235 vs 0.9 / 0.55.
- **Cost:** a residual particle costs ~160x (D=1) to ~330x (D=2) an SMC history here,
  almost all in the 16 backward rays (7 groups, polynomial source, whole geometry in
  the fast groups).
- **Variance:** no gain per history either. The inner-ray noise in phi~(x) is
  multiplied by M too: E|w| = 0.90 at K = 16 against r/q = 0.53 for the exact residual,
  and E[w^2] / E|w|^2 = 1.65-2.7 for every proposal tried (mixture, volume, emission,
  cell residual), so E[w^2] ~ 1.4 vs SMC's 1.0.
- D=1 total fission is 2.3 sigma below SMC (D=2 agrees); not yet investigated.

**Conclusion.** Everything in the residual is multiplied by M: the trial's
representation error, the quadrature noise in Q~, and the per-point noise of the
residual evaluation. A streaming-exact trial needs all three below 1/M, and its
pointwise residual needs K backward rays per particle whose noise also scales with M.
On the 9x9 lattice (M ~ 30) the best trial is ~250x short of SMC's FOM on total
fission; C5G7 case D has M ~ 336 and the rod-withdrawn transient phase will be
higher.

## 19. Polynomial trials end to end on the C5G7 pin (2026-10-18)

`examples/rmc/basis_study/rmc_fom.py` (logs `log_rmc_fom_{on,off}.txt`): trial = the
projection of the S_N reference (n=3, 2048 directions) onto energy x angle x space (the
stagnation point of the iteration); residual particles drawn in proportion to |r| from
its fine-grid table (volume + face jumps), weight sign(r) ||r||; one analog multigroup
kernel for RMC and SMC (reflective x, y; vacuum z); fuel fission rate in 10 axial bins;
5e4 histories; FOM = 1 / (rel^2 t) over sampling + transport (table build excluded).

- Checks: table norms equal the screening's r/q; RMC vs SMC means: rms 0.94 sigma over
  200 runs (max 3.3).
- Cost: a residual particle costs ~1.5x an SMC history (vs 160-330x for the
  streaming-exact trial with inner rays). Building the table costs 2-9 s per trial
  (2-7x the particle time at 5e4), and grows with the fine grid.
- FOM / SMC ~ 0.35 (q/r)^2 across all 200 runs (median; 0.23-0.47 without fission).
- Best, fission on (M = 43): J128p1 cg2 r/q 4.25 -> FOM 0.021x; J32p1 cg2 0.014-0.019x.
  Fission off (M = 10): J128p1 cg2 r/q 1.13 -> 0.26-0.30x; J32p1 cg2 0.21-0.26x.
- Energy: the 7 groups (exact in multigroup) are best; 2 bins with a linear term
  (B2-E1) doubles r/q, constant bins are much worse.
- Angle saturates (J32p1 -> J128p1: 4.73 -> 4.25); the residual is spatial (3x3 cells
  per pin, 2 cm axial). Parity needs r/q <~ 0.6 with fission (~7x lower) on the pin,
  and M ~ 336 on the 25x25 lattice raises that need ~8x. Refining the trial mesh could
  not be tested here (a finer reference does not fit in 8 GB).

## 20. 3D CE pin: local trials fail on angle; the streaming-exact trial wins (2026-10-29)

`examples/rmc/lc3d/` (`run_pin.py` local trials, `run_sx.py` streaming-exact). Math and
tables: `writeups/cartesian_3d/streaming_exact_ce.tex`. Pin cell 3x3x4 trial cells,
reflective x/y, vacuum z, 1-10 eV window, fuel-rod synthetic nuclides (0.1 K data, energies x 10^4: really 0.1-1 meV, smooth, no resonances), no fission.

**Local trials (LC2, DG2) with octant-constant coefficients fail:**
- LC2 (72,576 unknowns) diverged ~10x per iteration at 5e5 histories; iteration-0
  coefficients have median SNR ~1. Truncated SVD stops the blow-up but the floor is ~0.6.
- Cause: angle. In the 2D screen, sharing coefficients by quadrant takes LC2 from
  0.017 (per direction) to 2.33 (DG2 0.032 -> 0.38). Resolving angle multiplies the
  unknowns. This is the same lesson as section 19.

**Streaming-exact trial, iterative and MC-projected:** psi~ = T^-1(q/4pi + Q~), with
Q~ an isotropic Legendre emission per cell x bin.
- r = K psi~ - Q~ is volume only; psi~ comes from a backward ray (exact polynomial
  segments, unbiased roulette).
- Update: Q~ += Pi r + Pi K dpsi. Pi K dpsi comes from MC/DC `flux-xyz` moments on
  600 fine E' bins and an analytic elastic kernel.
- No deterministic solve: the rays only evaluate fixed basis functions.
- Converges in 1-2 iterations; unbiased (rms z 0.83-0.88 vs SMC over 108-216 bins).
- **FOM vs SMC 26x** (p=1, G=3, 3 iterations at 2e4, passes 4 x 2e5, K psi~ log-
  stratified in E', 4-8 rays). Uniform E' sampling gave 10x; 2e5-history iterations
  gave 1.6x (iteration cost).
- Floor ~0.05, 80% in water. It is insensitive to p (1 -> 2), G (3 -> 6) and
  iteration histories; cell-wise P1 in angle absorbs 13%, P1+P2 20%, space-quadratic only the fuel part.
- Cost per pass particle ~2.5x an SMC history (rays ~11 us + transport ~19 us).
- Rays are short here. NOTES section 18's 160-330x came from multigroup fast groups
  that crossed a whole lattice; ray cost must be re-measured for fast, near-critical
  or time-dependent problems.

**Real CE data (same pin, `LC3D_DATA=real`):** ENDF/B-VIII.1 at 293.6 K, window
12-120 eV, above MC/DC's free-gas threshold. U-238 resonances at 20.9-116.9 eV; fuel
Sigma_t 0.41-294 /cm; MC/DC's tabulated COM cosine pdfs are used in K psi~.
- Unbiased throughout (rms z 0.96-1.03).
- Energy bins: 3 geometric give floor 0.31; 13 resonance-aligned give 0.22 and
  FOM 1.9x; 18 bins at +-3% around each resonance give 0.21 and FOM 4.3x (546 bins;
  the FOM depends on the binning).
- MC/DC tally cost: with one batch, every history updates the statistics of every
  tally bin. The 3000-bin moment tally cost 412 us per particle; setting
  `history_based_statistics = False` and reading the raw score sums gives 47 us, with
  bit-identical answers.
- Floor ~0.20 with quadrature noise removed: 65% in water, flat in energy (a P1 fit in
  angle absorbs 37% of it); 35% in fuel within +-3% of the resonances.
- Open (decides viability): M here is small (fission is born above the window and
  killed). With fission feedback (M ~ 40-300, sections 17-18) the eps*M floor would
  grow proportionally. Next decisive test: the same pin with fission feedback (full
  energy range with a free-gas K psi~, or fission re-injected into the window).

**Fission feedback sweep (`LC3D_DATA=fission`, decisive):** the same real 293.6 K cross
sections as synthetic target-at-rest nuclides, with a constant nu and a fission spectrum
uniform on the 12-120 eV window, so fission feeds back inside the window
(`calibrate_nu.py`: f = 0.046 fissions per neutron born, M0 = 2.3). The K psi~ fission
term is isotropic chi(E)/4pi int nu Sigma_f phi~; the projection kernel gets the matching
term. Setup: 18 resonance bins, p = 1, 5 x 5e4 iteration histories, 4 x 1e5 passes.

| nu | k_s | M | iterations | floor r/q | rms z (max) | FOM/SMC |
|---|---|---|---|---|---|---|
| 0 | 0 | 2.3 | converge | 0.21 | 1.02 (3.41) | 1.3 (4 passes: noisy per-bin sd) |
| 10.8 | 0.5 | 4.6 | stall ~0.85 | 0.86 | 1.06 (3.94) | 0.22 |
| 17.3 | 0.8 | 11.5 | diverge 0.97 -> 4.6 | 6.2 | 1.29 (6.79) | ~0 |
| 19.5 | 0.9 | 23 | diverge 1 -> 7.9e6 | 9e8 | 2.91 (3.30), unreliable | 0.07 |

- eps = (r/q)/M grows with M (9% -> 19% -> 54%): projection noise grows with M. At
  k_s >= 0.8 the noise added per iteration exceeds the residual (noise feedback), as
  in section 17. Needs MC/DC `active_bank_buffer` raised (large nu stacks
  secondaries).
- Variance law check (section 20 runs, rms over bins / median bin): per-history
  variance ratio / ((r/q)^2 / 0.35) = 0.77-1.85 / 0.32-0.84, for r/q from 0.056 to 6.2.
  So 0.35/(r/q)^2 holds within ~2x; it is conservative for typical bins.
- Timing rule (2026-10-29): RMC FOM counts only the RMC process (iterations, trial
  integral, passes). SMC is timed by MC/DC's `runtime/simulation`; precomputable data
  (kernel tables) and preparation are excluded on both sides. With that, the real
  18-bin case is 3.2x and the synthetic case 31x.
- Literature checked this session (see writeups/photon/literature_floor.md for the
  earlier survey, which already covers Vermaak and Morel 2022, the residual MC defect
  of an S_n solution and error estimation): Bolding's dissertation (TAMU 2017), and
  NSE and M&C papers: HOLO moves absorption-reemission and scattering out of the
  MC. The high-order solve is a pure absorber (M ~ 1), so ECMC works there. Dolence
  et al. 2026 (arXiv 2602.03621): deterministic backward-characteristic MOC with an
  optical-depth cutoff closing a low-order system, which already covers the
  streaming-exact high-order idea in deterministic form.
