# 0D proton RMC on MC/DC's condensed-history chain

Write-up: `mcdc/rmc/writeups/proton/proton_rmc_0d.tex`. Si-28, nuclear reactions off
(data copy without `proton_reactions`, made in `data/`, not committed), fel = 0.01,
E0 = 100 MeV, 60 log bins on (0.25, 100] MeV, 10 iterations x 5e3 residual protons,
SMC 2e4 per replica, 8 replicas, one rank.

    python run.py --basis csda --source flat --iterations 10 --residuals 5000 --smc 20000 --replicas 8 --name results/si_flat_csda
    python floor.py --basis csda --source flat --bins 60
    python check_signs.py

| | CSDA basis, flat source [20,100] MeV | CSDA basis, mono | flat basis, flat source |
|---|---|---|---|
| ||r||_1/||q||_1 by iteration | 1, 0.134, 0.061, 0.055, ... | 1, 1.61, 1.66, ... | 1, 6.21, 6.07, ... |
| floor (run / deterministic) | 0.054 / 0.057 | 1.66 / 1.55 | 6.2 / 6.2 |
| per-bin FOM RMC/SMC, last iterate | median 0.113 [0.023, 11.6] | 1.5e-4 | 4.6e-5 |
| per-bin FOM, mean of iterates >= 3 | median 2.24 [0.53, 134] | 1.2e-3 | 3.7e-4 |
| max abs z / rms z vs SMC (mean of iterates) | 3.85 / 1.25 | 0.78 / 0.52 | 1.45 / 0.52 |

Floor vs bins (`results/floor_vs_bins.json`), G = 15, 30, 60, 120, 240:
CSDA/flat source 0.044-0.059 (bin-independent); CSDA/mono 1.53-1.70 (comb below E0);
flat/flat source 6.9 -> 3.8; flat/mono 9.3 -> 6.0.

Signed weights: tally(-w) = -tally(w) exactly (same seeds); alternating +/- bank sums to
-6e-6 of the positive bank.
