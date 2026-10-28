"""
Gate analysis of an SMC run (smc.py): uncollided ray trace, once-collided trial, M.

    MCDC_LIB=<hdf5lib-electrons> python analyze.py results/g2_1e6 [N_power]
"""

import json
import os
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model import COMPONENTS, SENSITIVE  # noqa: E402
from raytrace import (MATERIAL_NAMES, once_collided_tally,  # noqa: E402
                      photon_sigma_materials, uncollided_tally)


def main():
    name = sys.argv[1]
    N_power = int(sys.argv[2]) if len(sys.argv) > 2 else 14
    f = h5py.File(f"{name}.h5", "r")
    edges = f[f"tallies/{SENSITIVE[0]}/grid/energy"][()]
    E0 = 0.5 * (edges[-1] + edges[-2])
    sigma0 = photon_sigma_materials(E0)

    # Collisions per source particle: sum over components of int Sigma_t phi dV,
    # Sigma_t at each bin's geometric centre (top bin: E0)
    centres = np.sqrt(edges[:-1] * edges[1:])
    centres[-1] = E0
    sigma_bins = photon_sigma_materials(centres)
    M = 0.0
    for comp, fill, _ in COMPONENTS:
        flux = f[f"tallies/{comp}/flux/mean"][()]
        M += np.dot(sigma_bins[MATERIAL_NAMES.index(fill)], flux)

    # Warm the compiled kernels
    uncollided_tally(SENSITIVE[0], sigma0, N_power=6, R=2)
    once_collided_tally(SENSITIVE[0], E0, edges, N_power=6, R=2)

    rows = {}
    for sv in SENSITIVE:
        split = f[f"tallies/{sv}_split/flux/mean"][()]
        split_sd = f[f"tallies/{sv}_split/flux/sdev"][()]
        spectrum = f[f"tallies/{sv}/flux/mean"][()]
        spectrum_sd = f[f"tallies/{sv}/flux/sdev"][()]
        t = time.perf_counter()
        R0, R0_sd = uncollided_tally(sv, sigma0, N_power=N_power)
        t0 = time.perf_counter() - t
        t = time.perf_counter()
        R1, R1_sd = once_collided_tally(sv, E0, edges, N_power=N_power)
        t1 = time.perf_counter() - t
        total = split.sum()
        collided_smc = split[0]  # all energies below the top bin
        R1_low = R1[:-1].sum()   # once collided below the top bin
        rows[sv] = dict(
            total=total, total_sd=float(np.hypot(*split_sd)),
            collided=collided_smc, collided_sd=split_sd[0],
            top=split[1], top_sd=split_sd[1],
            R0=R0, R0_sd=R0_sd, R0_time=t0,
            R1_low=R1_low, R1_low_sd=float(np.sqrt((R1_sd[:-1] ** 2).sum())),
            R1_top=R1[-1], R1_time=t1,
            spectrum=spectrum.tolist(), spectrum_sd=spectrum_sd.tolist(),
            R1=R1.tolist(), R1_sd=R1_sd.tolist())
        r = rows[sv]
        print(f"{sv:6s} f_c={collided_smc / total:.4f}+-{split_sd[0] / total:.4f}  "
              f"R1/Rc={R1_low / collided_smc:.3f} (+-{split_sd[0] / collided_smc:.3f} SMC, "
              f"{r['R1_low_sd'] / collided_smc:.1e} RQMC)  "
              f"top: SMC {split[1]:.5e}+-{split_sd[1]:.1e} vs R0+R1coh {R0 + R1[-1]:.5e}  "
              f"[{t0:.2f}s, {t1:.2f}s]")
    out = dict(M=M, E0=E0, edges=edges.tolist(), N_power=N_power, sv=rows)
    with open(f"{name}_gate.json", "w") as g:
        json.dump(out, g, indent=1, default=float)
    print(f"M (collisions per source photon) = {M:.4f}")


if __name__ == "__main__":
    main()
