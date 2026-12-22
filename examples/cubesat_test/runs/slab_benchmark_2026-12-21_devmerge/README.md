# Slab benchmark after merging dev into the coupling branch (2026-12-21)

Code: `mcdc-revision.txt`. Same geometry, 7 cases, N = 1000, `analyze.py` and Geant4 reference
(09-28, 40000 e-) as the earlier slab runs. `slab_mcdc.py` only changes `element_composition` to
`number_density` and drops the `det.surfaces` workaround, which dev no longer needs.
Data: the `electron-{Al,Mg,Si}.h5` files (mcdc-data 0.1.0) from the MCDC_LIB on the Mac. Al still
has only the 16 EPRDATA14 elastic angle tables, but the files now carry an elastic transport
cross section, which dev uses to correct the angles between tables.

## Results
| Case | 1 MeV back | 4 MeV det ratio | 4 MeV back | 6 MeV det ratio | 6 MeV back |
|---|---|---|---|---|---|
| Geant4 | 0.098 | 1 | 0.036 | 1 | 0.021 |
| EPRDATA14, before the elastic fixes (10-01) | 0.385 | 0.21 | 0.486 | 0.58 | 0.371 |
| **this run** | 0.096 ± 0.010 | 0.99 ± 0.03 | 0.043 ± 0.007 | 0.98 ± 0.03 | 0.032 ± 0.006 |

All 7 cases are in `results.md`; transmission out of the slab is in `results.csv`. Every number is
within 2 sigma of Geant4. The largest differences are backscatter at 6 MeV (1.9 sigma) and at
0.255 MeV (1.8 sigma), both high; N = 1000 cannot tell those from noise.

## Run time
4 MeV, 3 mm case alone on one core (Intel Xeon 2.30 GHz cloud VM, numba mode): about 145 s to
compile, then 0.49 s per source electron. The compile happens on every start, `--caching` did not
avoid it. Per electron: about 0.13 s at 1 MeV and 0.70 s at 6 MeV, timed with other cases running.
