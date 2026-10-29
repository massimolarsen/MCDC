# Does RMC help high-order finite elements in thermal radiative transfer?

`ho_rmc_1d.py`: 1D slab, gray, one linearized (IMC-like) time step,
mu dI/dx + sigma_t I = c sigma_t phi/2 + S/2, with S from a temperature front
(S = (1 - c) sigma_t T^4, so the thick equilibrium is phi = T^4). Ten elements; vacuum ends.

The quantities compared are the flux moments a high-order material update needs:
phi_k(e) = int_e phi P_k dx, k = 0..3.
- SMC: sample S, analog transport, exact track-length Legendre moments.
- RMC (ECMC-style): discontinuous trial of order p in x and q = 1 in |mu| per half-range;
  exact residual (volume + face jumps), sampled from a sub-cell proposal; the same
  transport; 4 iterations projecting the correction; one unbiased final pass.
  Initial guess: the local equilibrium S/(2 sigma_t (1 - c)) (a stand-in for the
  previous time step's solution).
- Errors from 24 independent replicates; FOM = 1/(var x time), at about equal histories.

Run: `python ho_rmc_1d.py --sig 100 --c 0.0 --Tw 0.2 --p 3 --iters 4 --N 80000 --reps 24`

## Results (results/scan_*.txt), FOM_RMC / FOM_SMC, median over elements, k = 0..3

**c = 0 (pure absorber; the HOLO high-order solve):**

| sigma (mfp per element) | front width | p = 1 | p = 2 | p = 3 |
|---|---|---|---|---|
| 10 (1) | 1.0 | 290-680 | 860-1800 | 910-2300 |
| 10 (1) | 0.2 | 14-29 | 55-94 | 69-123 |
| 10 (1) | 0.02 | 4-6 | 10-14 | 14-29 |
| 100 (10) | 1.0 | 8e3-1.4e4 | 3e5-8e5 | 6e5-2.5e6 |
| 100 (10) | 0.2 | 260-860 | 3.9e3-8.9e3 | 0.9e5-1.6e5 |
| 100 (10) | 0.02 | 46-164 | 240-640 | 850-1600 |

- **c = 0.9 (M ~ 10):** sigma 10 gives 1.5-12x, with p = 2 best and p = 3 noise-limited.
  sigma 100 gives 340-920x (smooth), 100-330x (front width 0.2, p = 2-3) and 15-63x
  (sharp, p = 2-3).
- **c = 0.99 (M ~ 100, pure RMC inside IMC-style effective scattering):** the iteration
  does not converge (noise feedback) and FOM is 0.01-0.09x. Higher p is worse.
- **Unbiased in every run:** rms z 0.72-1.24 against SMC, max 3.44, over 40 element
  moments each.

**Conclusion.** RMC strongly helps high-order FE moments in thermal radiative transfer
when the Monte Carlo solves a low-M problem: the pure-absorber high-order solve of a
HOLO scheme (c = 0), and moderately scattering cases. There, higher trial order gives
10-100x more FOM, most in optically thick elements, even at sharp fronts. Pure RMC with
IMC's effective scattering near 1 (c = 0.99) fails: the eps*M wall and noise feedback,
as in the neutron results (mcdc/rmc/NOTES.md sections 17 and 20).

Caveats: 1D, gray, one time step; the starting guess is the local equilibrium;
10 elements; angle q = 1 per half-range (1D angle is cheap; multi-D angle is the open
problem, see NOTES section 20).
