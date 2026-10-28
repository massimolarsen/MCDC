# Photon collision-source hybrids (CubeSat, 10 MeV, SV fluxes)

Not Residual Monte Carlo: no trial space, no iterations. These are the controls a
photon RMC method has to beat; iterative photon RMC is in `examples/rmc/photon_rmc/`.

Write-up: `mcdc/rmc/writeups/photon/photon_gate.tex`. Scripts: `smc.py` (G1/G2),
`analyze.py` (G3, once-collided trial, M), `fom.py` (SMC vs first-collision source vs
CS2, the two-term collision-source hybrid: psi_0 + psi_1 by ray tracing plus one
Monte Carlo pass from the second-collision source). `MCDC_LIB` = `hdf5lib-electrons`.

| quantity | obc | eps | adcs | comms |
|---|---|---|---|---|
| collided fraction f_c (SMC 1e6) | 0.129 ± 0.003 | 0.151 ± 0.003 | 0.168 ± 0.002 | 0.140 ± 0.009 |
| once-collided share R1/(R-R0) | 0.83 ± 0.02 | 0.78 ± 0.02 | 0.74 ± 0.01 | 0.70 ± 0.06 |
| remainder for MC, f_2+ | 0.022 | 0.034 | 0.044 | 0.042 |
| time to 1%: SMC | 547 s | 472 s | 187 s | 4390 s |
| time to 1%: first-collision source | 3.9 s | 17.8 s | 3.8 s | 60.5 s |
| time to 1%: CS2, psi_0 + psi_1 + MC remainder | 0.50 s | 0.58 s | 0.43 s | 2.44 s |

M = 0.077 collisions per source photon. Uncollided ray trace vs SMC top bin: |z| <= 1.03
(1e6 histories). FCS and CS2 totals agree (|z| <= 0.7) and agree with SMC (|z| <= 2.55).
Single rank, compilation excluded; a concurrent 2-rank job makes absolute times
uncertain by roughly ±50% (`results/fom_v1.json` vs `fom_v2.json`, same seeds).

Verdict: the uncollided ray trace gives the classical hybrid 26-140x over SMC; the
two-term construction (CS2) is a further 8-31x on these four SV
totals. Untested: broad spectra, low energies (exact coherent/fluorescence kernels),
SV spectra, many response regions (deterministic cost per region).
