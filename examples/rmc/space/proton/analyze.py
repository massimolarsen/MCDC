"""
Gate analysis of proton SMC runs (smc.py): straight-ahead CSDA trial vs SMC (G3),
nuclear collisions per source proton, and step-size comparisons (G4).

    MCDC_LIB=<lib> python analyze.py trial results/g2_1e6 [N_power]
    MCDC_LIB=<lib> python analyze.py compare results/a results/b
"""

import json
import os
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model import COMPONENTS, SENSITIVE  # noqa: E402
from raytrace import MATERIAL_NAMES, csda_tally, proton_tables  # noqa: E402

VARIANTS = ("total removal", "non-elastic removal", "no removal")


def sv_tally(f, sv):
    return f[f"tallies/{sv}/flux/mean"][()], f[f"tallies/{sv}/flux/sdev"][()]


def total_sd(f, sv):
    """Standard error of the energy-integrated SV tally from the two-bin split tally."""
    return float(np.sqrt((f[f"tallies/{sv}_split/flux/sdev"][()] ** 2).sum()))


def trial(name, N_power):
    f = h5py.File(f"{name}.h5", "r")
    edges = f[f"tallies/{SENSITIVE[0]}/grid/energy"][()]
    E0 = edges[-1] / (1.0 + 1.0e-6)
    tables = proton_tables(1.0001 * E0)
    E, R, G_total, _, rho = tables

    # Nuclear collisions per source proton: sum over components of int Sigma_nuc phi dV
    # with Sigma_nuc at each bin's geometric centre (G' = Sigma / (rho S) * rho S)
    centres = np.sqrt(edges[:-1] * edges[1:])
    M = 0.0
    for comp, fill, _ in COMPONENTS:
        m = MATERIAL_NAMES.index(fill)
        dG = np.gradient(G_total[m], E)
        dR = np.gradient(R[m], E)
        sigma = np.interp(centres, E, dG / dR)
        M += np.dot(sigma, f[f"tallies/{comp}/flux/mean"][()])

    csda_tally(SENSITIVE[0], E0, edges, tables, N_power=6, R_scramble=2)  # compile
    rows = {}
    for sv in SENSITIVE:
        smc, smc_sd = sv_tally(f, sv)
        t = time.perf_counter()
        tr, tr_sd = csda_tally(sv, E0, edges, tables, N_power=N_power)
        elapsed = time.perf_counter() - t
        R_smc = smc.sum()
        sd = total_sd(f, sv)
        rows[sv] = dict(R_smc=R_smc, R_smc_sd=sd, time=elapsed, edges=edges.tolist(),
                        smc=smc.tolist(), smc_sd=smc_sd.tolist(), trial=tr.tolist(),
                        trial_sd=tr_sd.tolist())
        line = f"{sv:6s} R_smc {R_smc:.5e} +- {sd:.1e} ({sd / R_smc:.4f})"
        for v, label in enumerate(VARIANTS):
            R_tr = tr[v].sum()
            delta = (R_smc - R_tr) / R_smc
            # Spectral mismatch: half the L1 distance between the normalized spectra
            l1 = 0.5 * np.abs(smc - tr[v]).sum() / R_smc
            rows[sv][f"delta_{v}"] = delta
            rows[sv][f"l1_{v}"] = l1
            line += f" | {label}: delta {delta:+.4f} +- {sd / R_smc:.4f}, L1 {l1:.3f}"
        print(line + f"  [{elapsed:.2f} s]")
    out = dict(M_nuclear=M, E0=E0, N_power=N_power, rho=dict(zip(MATERIAL_NAMES, rho)),
               sv=rows)
    with open(f"{name}_gate.json", "w") as g:
        json.dump(out, g, indent=1, default=float)
    print(f"nuclear collisions per source proton M = {M:.4f}")


def compare(a, b):
    fa = h5py.File(f"{a}.h5", "r")
    fb = h5py.File(f"{b}.h5", "r")
    for sv in SENSITIVE:
        ma, sa = sv_tally(fa, sv)
        mb, sb = sv_tally(fb, sv)
        Ra, Rb = ma.sum(), mb.sum()
        da, db = total_sd(fa, sv), total_sd(fb, sv)
        ok = (sa > 0) | (sb > 0)
        z = (ma[ok] - mb[ok]) / np.hypot(sa[ok], sb[ok])
        mean_a = (ma * fa[f"tallies/{sv}/grid/energy"][1:]).sum() / Ra
        mean_b = (mb * fb[f"tallies/{sv}/grid/energy"][1:]).sum() / Rb
        print(f"{sv:6s} total {Ra:.5e} vs {Rb:.5e}: rel diff {(Ra - Rb) / Rb:+.4f}, "
              f"z {(Ra - Rb) / np.hypot(da, db):+.2f}; spectrum bins chi2/dof "
              f"{(z ** 2).mean():.2f} (max |z| {np.abs(z).max():.1f}, {ok.sum()} bins); "
              f"upper-edge mean E {mean_a / 1e6:.2f} vs {mean_b / 1e6:.2f} MeV")


if __name__ == "__main__":
    if sys.argv[1] == "trial":
        trial(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 14)
    else:
        compare(sys.argv[2], sys.argv[3])
