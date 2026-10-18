# Handoff: RMC with a higher FOM than SMC on C5G7, targeting LLNL Tuolumne

**Goal.** Run MC/DC's C5G7-TD transient (`examples/c5g7/transient`) with a residual
Monte Carlo (RMC) method whose figure of merit beats standard MC/DC (SMC):
- FOM = 1/(sigma^2 T), with sigma the rms relative standard error of the benchmark
  tallies (pin fission rates per time bin);
- T the *total* wall time: every precompute, deterministic and Monte Carlo phase;
- same hardware, same tallies, same physics.

The end target is a large GPU machine (LLNL Tuolumne, AMD GPUs through MC/DC's
Harmonize path).

**Proposed approach (the user's idea, refined below):**
- Use the previous time step's solution as the trial function for the next step.
- Run one correction pass per step, so Monte Carlo estimates only the *change* in the
  flux, not the whole flux.

Branch: `feature/RMC` (commit 7b71e746). Read first:
- `mcdc/rmc/NOTES.md`, sections 11-15;
- `mcdc/rmc/writeups/cartesian_3d/streaming_source.tex`;
- `examples/rmc/streaming_source/research_log.md`.

---

## 1. What the evidence so far says (do not repeat these experiments)

| Finding | Evidence |
|---|---|
| RMC's variance per history scales with the residual's L1 norm. The gain over SMC is at most about (‖q‖/‖r‖)^2, before costs. | NOTES §12-15 |
| Trial functions that represent the *flux* with piecewise polynomials leave a residual of about 0.4-1.1 ‖q‖ in 3D pins, whatever the order (constant, DG1/2, CG1/2, angular patch order 0-2, P_N). Streaming cannot be represented; the face jumps and the in-patch variation of Omega.grad psi~ stay O(source). | `examples/rmc/basis_study` (qualitative; its numbers predate a quadrature fix, rerun before quoting) |
| With those bases the 3D continuous-energy pin RMC runs at **FOM 0.03-0.07 x SMC**. | NOTES §14, local pin check |
| A **streaming-source trial** works much better. psi~ = (Omega.grad + Sigma_t)^-1 (q + Q~), with Q~ a collision source flat per cell (the flat-source MOC idea). Streaming is exact; the residual r = S psi~ - Q~ (+ fission) is about 0.05 ‖q‖ where Q~ is accurate. | basis study `--sx`; streaming_source prototype |
| Measured FOM of the streaming-source prototype (one group, 3D, vacuum, all costs included) is **15-52x SMC** for distributed sources, but **0.05-0.08x** for localized sources in thick or high-c media. | `examples/rmc/streaming_source/results.md` |
| In the losing cases the residual is not small (weight second moment about 0.8-1.8 against 0.004 in winning cases). Refinement and a linear source did not fix it. Leading hypothesis, not yet tested: Q~ is fitted from a *sampled* first-flight matrix, and its noise is amplified by about 1/(1-c). | `diagnose_source.py` (written, not run) |
| Continuous energy is doubtful for any trial that is flat within energy bins: the in-bin self-shielding residual (Sigma_t(E) - Sigma_bar) psi~ may not be small. | Open; C5G7 is multigroup, so it does not apply here |

**Conclusion:**
- Do not continue with polynomial flux bases.
- C5G7 is 7-group multigroup with transport-corrected isotropic scattering, which is
  exactly where a flat isotropic streaming source fits. Build on the streaming-source
  method.

## 2. Where I disagree with the plan as stated, and how to fix it

1. **"Previous flux as the trial" needs a trial whose own residual is small.**
   - The residual of a represented trial is r = q - L psi~. That includes the
     representation error, not only the change since the last step.
   - With the polynomial/patch bases the representation error is about the source size
     even if nothing changes between steps, so one correction pass would cost about as
     much as an SMC step.
   - The previous-step trial must therefore be a **streaming-source** trial: carry the
     previous step's collision source Q~_n (per flat-source region and group), not a
     projected flux.
2. **Formulate the single correction per step in continuous time, not with an implicit
   time discretization.**
   - MC/DC SMC is continuous in time (particles carry t; census only checkpoints the
     population).
   - An RMC that solves a backward-Euler equation per step would carry a
     time-discretization error, so it would not solve SMC's problem.
   - The consistent form is in §3.2; it fits MC/DC's census machinery directly.
3. **The gain will vary along the transient.** Where little changes per step
   (the slow, delayed-neutron-dominated phases), the change residual is small and
   gains can be large. During prompt jumps (fast rod moves), the change is a large
   part of the flux and the gain shrinks. Report FOM per phase, not only in aggregate.
4. **Multigroup RMC does not exist yet; it must be implemented.** MC/DC transports
   multigroup materials, but every RMC driver (`mcdc/rmc/driver.py`, `driver3d.py`) is
   continuous energy only: nuclides, transfer moments, inverted kernels, energy windows,
   tabulated in-scatter (U) tables. A multigroup path needs:
   - **Data:** read `mcdc.Material.multigroup` data (capture, scatter matrix, fission,
     nu_p/nu_d, chi_p/chi_d, speed, decay).
   - **Residual:** in-scatter and fission sources from the group matrices. They are
     isotropic (transport-corrected), so no transfer-moment precompute and no in-bin
     energy shape are needed.
   - **Driver:** set MC/DC's multigroup mode; bin tallies by group; skip the
     continuous-energy checks and caches (free gas, data fingerprints, moments).
   - **Checks:**
     - an analytic multigroup infinite medium;
     - multigroup RMC against multigroup SMC on a C5G7 pin, then an assembly;
     - both before any FOM claim.

   This is a simplification: it removes the most expensive and least certain parts of
   the continuous-energy RMC.
5. **Geometry.**
   - C5G7 has cylindrical pins, and the 3D RMC solver currently requires one material
     per Cartesian trial cell.
   - The streaming-source trial does not need a Cartesian trial space: flat-source
     regions can be (mesh cell ∩ material cell), as in MOC, with ray traces through
     MC/DC's own CSG geometry.
   - This is the main new piece of infrastructure.

## 3. Method

### 3.1 Steady state (needed first: C5G7-TD starts from a critical steady state)

**Trial:**
- Q~[region, g]: isotropic, flat per flat-source region (FSR) and group. It holds
  scattering plus fission/k (all prompt for steady state, or prompt plus delayed
  equilibrium).
- psi~ = T^-1 (q + Q~) through MC/DC's geometry. T = Omega.grad + Sigma_t; no
  collisions in the trial.

**Obtaining Q~ (deterministic, no Monte Carlo histories tied to unknowns):**
- **Collision-probability / first-flight response approach.** Compute P[region ->
  region, g] by **deterministic** ray tracing (randomized quasi-Monte Carlo rays is
  acceptable if its error is controlled), then solve the multigroup system for Q~ (and k).
- **Fix for the prototype's losses.** The prototype sampled P with few points. At high
  c, as in C5G7's moderator, solve with an accurate P, or iterate Q~ with a flat-source
  MOC sweep.

**Answer and correction:**
- The answer is A(psi~) + A(L^-1 r).
- A(psi~) is the trial's contribution to the tallies by ray quadrature, deterministic
  or randomized-QMC with its variance included.
- r = S psi~ + F psi~/k - Q~ is isotropic in multigroup with isotropic scattering. It
  needs only the trial's scalar flux phi~(x, g) at the sampled point, estimated from K
  randomized inner rays (unbiased).
- Residual particles are signed. They are transported by MC/DC's ordinary multigroup
  kernel.
- For eigenvalue: either fix k from the trial and correct the fission source, or treat
  the first correction as one power iteration of RMC. This needs a derivation; see
  §5, R7.

### 3.2 Time dependence: one correction per census step (the user's idea, in continuous time)

On step [t_n, t_{n+1}] the transport equation is (1/v) d psi/dt + L(t) psi =
q(t) + delayed source.

**Trial on the step:** psi~(t) = T(t)^-1 (q + Q~_n). It is quasi-static, with the
geometry (rod positions) at time t and Q~_n from the end of the previous step,
optionally extrapolated linearly from Q~_{n-1}, Q~_n.

**Correction:** epsilon = psi - psi~ satisfies the time-dependent transport equation
with
- (a) the volume residual r(t) = q + S psi~ + F_p psi~ + delayed(psi~) -
  (1/v) d psi~/dt - (Omega.grad + Sigma_t) psi~, which is small when the source changes
  little within the step;
- (b) an initial-condition term at t_n: epsilon(t_n) = psi(t_n) - psi~_{n}(t_n). Here
  psi(t_n) = psi~_{n-1}(t_n) + epsilon_{n-1}(t_n), where epsilon_{n-1}(t_n) is exactly
  the previous step's **census of signed correction particles**, continued.
  - The deterministic part [psi~_{n-1} - psi~_n](t_n) is sampled in proportion to its
    magnitude.
  - The census particles are simply continued.

**Properties:**
- This solves the same continuous-time problem as SMC, with no time-discretization
  error.
- MC/DC already transports time-dependent particles across census.
- Monte Carlo only ever carries the *change* plus the representation error.
- Refitting Q~_{n+1} from the step's tallies keeps the trial current.

**Delayed neutrons.** Precursor concentrations for the trial follow from the trial's
fission rate (a deterministic ODE per FSR). The correction's precursors come from the
correction's fission, using MC/DC's existing precursor handling. This needs a careful
derivation and its own verification.

## 4. Requirements and verification

| ID | Requirement (shall) | Verification (cheapest sufficient) |
|---|---|---|
| R0 | A multigroup RMC path exists (§2 item 4): MC/DC multigroup materials, group-matrix in-scatter and fission, group tallies. | Analytic multigroup infinite medium; multigroup RMC against SMC on a C5G7 pin |
| R1 | Unbiased: RMC and SMC answers agree on every tally, steady and transient. | z-scores against SMC on each test problem; repeated independent seeds |
| R2 | Every phase's time is included in the FOM: trial solve, ray quadrature, inner rays, residual sampling, transport, refits. | Disjoint timers (as in `test_3d_regressions.py`) |
| R3 | Flat-source regions work on MC/DC CSG geometry (cylinders, lattices, moving planes). | Ray-trace conservation; uncollided flux against SMC with c = 0 |
| R4 | The deterministic Q~ solve converges at high c (C5G7 moderator) without noise amplification. | Run `diagnose_source.py` first; residual-weight second moment against c |
| R5 | One correction per step in continuous time, including the signed census. | Kobayashi-TD or a 1-group 3D transient against SMC |
| R6 | Delayed neutrons in both trial and correction. | A step-reactivity problem with delayed neutrons against SMC; then C5G7-TD |
| R7 | Steady-state eigenvalue initialisation (k and the fission source). | C5G7 k-eigenvalue against SMC (`test/regression/c5g7_2d_k_eigenvalue`) |
| R8 | GPU: residual sampling and inner rays run on the GPU (Harmonize); statistics over batches (MC/DC GPU requires N_batch >= 2). | Same results CPU against GPU; GPU weak/strong scaling |
| R9 | FOM above SMC on C5G7-TD, with total time on Tuolumne, reported per transient phase. | Production runs with matched tallies |

## 5. Plan with gates (stop or redesign if a gate fails)

0. **Diagnose the prototype's losses.** Run `examples/rmc/streaming_source/diagnose_source.py`.
   - If the sampled-Q noise is the cause, switch the prototype to a deterministic Q~
     solve and rerun the 18-case matrix.
   - Gate: no case worse than about 0.5x SMC, most better than SMC.
1. **Add to the one-group prototype:**
   - reflective boundaries;
   - importance-weighted residual sampling (an adjoint-weighted proposal from the
     transposed collision-probability system) for remote responses;
   - multigroup, using the C5G7 7-group data for a pin and then an assembly
     (Cartesian first).
   - Gate: FOM above SMC on a C5G7 assembly, steady fixed source.
2. **Eigenvalue (R7).** Derive and verify RMC for k on the 2D C5G7 regression problem.
   Gate: k and pin powers agree with SMC, and FOM is above SMC.
3. **Time dependence (R5, R6)** in the prototype.
   - Kobayashi-TD-like and step-reactivity transients, one correction per step.
   - Gate: unbiased, with FOM above SMC on the slow phases.
   - Characterise the prompt phases honestly.
4. **Port to MC/DC:**
   - FSRs on CSG (mesh × material); deterministic ray tracer using MC/DC geometry
     routines;
   - residual source as a source-bank filler (CPU first);
   - trial tallies;
   - signed census continuation.
   - Implement the multigroup RMC path first (R0; it does not exist yet).
   - Reuse what exists:
     - signed weights and population control are already sign-safe;
     - MC/DC's multigroup *transport* kernels;
     - time census and moving surfaces.
5. **GPU (R8).**
   - The residual sampler and the inner rays become GPU kernels; ray tracing is
     particle-like tracking without collisions.
   - The RMC driver currently assumes N_batch = 1 history statistics; GPU needs batch
     statistics.
   - Gate: GPU and CPU agree; scaling on one node, then many.
6. **C5G7-TD on Tuolumne (R9).** FOM per phase against SMC MC/DC at equal node-hours.

## 6. Risks

- **Not yet shown:**
  - localized sources and deep penetration (the prototype's losses; gate 0-1);
  - high-c moderator noise amplification;
  - eigenvalue and delayed-neutron formulations;
  - prompt-jump phases.
- **Cost:** inner rays per residual particle (K) and the trial's tally quadrature can
  eat the gain. Measure, do not assume. The prototype found K = 4 often best.
- **Generality:** the result targets multigroup isotropic-scattering reactor problems.
  Continuous energy is a separate, doubtful question.
- **GPU:** ray tracing on CSG with many regions; memory for Q~ (FSR × 7 groups is
  small); load balance between signed-census particles and new residual particles.

## 7. Facts to reuse (verified in the repository)

- **C5G7 in MC/DC:**
  - `examples/c5g7/transient/input.py`: 3D, pitch 1.26, pin radius 0.54, core height
    128.52 cm, reflector 21.42 cm. Four control-rod banks move as planes
    (`surface.move`), with time census and time-resolved tallies.
  - Data: `examples/c5g7/MGXS-C5G7-TD.h5`, with capture, scatter, fission, nu_p, nu_d,
    chi_p, chi_d, speed and decay.
  - Also `examples/c5g7/k-eigenvalue/` and `test/regression/c5g7_2d_k_eigenvalue/`.
- **GPU:** `docs/source/user_guide/execution/gpu.rst`. Run with
  `--mode=numba --target=gpu`, Harmonize runtime, event scheduler (async on NVIDIA
  only), MPI+GPU supported. Fixed-source GPU transport requires `N_batch >= 2`.
- **RMC 3D today** (`mcdc/rmc/driver3d.py`):
  - Cartesian trial mesh, one material per cell, N_batch = 1, residual samplers in
    CPU numba.
  - Continuous energy with transfer moments.
  - Not built for multigroup or CSG.
- **Testing:** `pytest test/unit/rmc --mode=numba` (121 tests, about 37 min).
  Without `--mode`, Python mode runs first and takes hours.
- **Conventions:**
  - no co-author lines in commits;
  - push only to origin (massimolarsen/MCDC);
  - the HPC is read-only for agents: build and test locally, hand the user the
    commands;
  - lean testing (`~/Documents/Repos/skills/lean_testing.md`).
