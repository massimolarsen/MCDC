# Proton data preparation

The proton generator converts proton ACE and optional NIST PSTAR data into `proton-{nuclide}.h5` files in the MC/DC `mcdc-data` format.

For requirements, environment variables, command-line options (including `--keep-going` and `--mpi`), supported reactions, and output details, see the [Proton data preparation guide](../../../docs/source/user_guide/data_preparation/proton.rst).

Run the generator from the repository root:

```bash
python tools/data_library_generator/proton/generate.py
```

## Stopping powers from Geant4

Stopping-power tables go in `$MCDC_PSTAR_LIB` as `<symbol>.txt` with two
columns, kinetic energy (MeV) and total stopping power (MeV cm2/g). PSTAR covers
only 26 elements. `geant4_dedx/` tabulates Geant4's proton dE/dx (QGSP_BIC, the
coupling bridge's physics list) for any element in that format, so MC/DC slows
protons the way Geant4 does after a handoff:

```bash
cmake -S geant4_dedx -B build_dedx && cmake --build build_dedx
build_dedx/geant4_dedx $MCDC_PSTAR_LIB H Li C O Mg Al Si Co Cu Zn
```

TENDL has no p + H1 file, so H1 gets a stopping-power-only file (no nuclear
cross sections).

`merge_neutron_data.py` serves libraries in the old one-file-per-nuclide format.
The `mcdc-data` format keeps one file per projectile, so neutron and proton data
no longer need merging.
