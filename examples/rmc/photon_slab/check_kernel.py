"""
Consistency of the pointwise K' psi~ (sx.k_psi) with the projector's track-length moments
(projection.Projector.moments) for the same trial: int_k int_g int P_l K' psi~ both ways.

    MCDC_LIB=<hdf5lib-electrons> python check_kernel.py results/smoke
"""

import sys

import numpy as np

from floor import load
from model import grids
from physics import Data
from projection import Projector
from sx import k_psi, psi_c_bins


def main():
    T, E0, fine, _, _, _ = load(sys.argv[1])
    zf, ef, mf = grids(T, E0)
    tabs = Data().arrays()
    eg = ef[::3]
    zed = zf[::8]
    L = 3
    proj = Projector(zf, ef, mf, zed, eg, L, E0, tabs)
    coef = proj.coefficients(proj.moments(fine))
    trial = np.zeros_like(fine)
    psi_c_bins(coef, zed, eg, L, zf, ef, mf, tabs, 3, 3, 3, trial)
    M_proj = proj.moments(trial)

    xz, wz = np.polynomial.legendre.leggauss(6)
    xe, we = np.polynomial.legendre.leggauss(6)
    xm, wm = np.polynomial.legendre.leggauss(48)
    V = np.polynomial.legendre.legvander(xm, L)
    for g, k in ((19, 0), (12, 2), (5, 4), (17, 4)):
        M = np.zeros(L + 1)
        for iz in range(6):
            z = 0.5 * (zed[k] + zed[k + 1]) + 0.5 * (zed[k + 1] - zed[k]) * xz[iz]
            for ie in range(6):
                E = 0.5 * (eg[g] + eg[g + 1]) + 0.5 * (eg[g + 1] - eg[g]) * xe[ie]
                v = np.array([k_psi(z, E, m, coef, zed, eg, L, E0, tabs) for m in xm])
                M += (0.25 * wz[iz] * we[ie] * (zed[k + 1] - zed[k]) * (eg[g + 1] - eg[g])
                      * (wm * v) @ V)
        print(f"g={g:2d} k={k}: pointwise {np.array2string(M, precision=5)}  projector "
              f"{np.array2string(M_proj[g, k], precision=5)}  rel diff P0 "
              f"{M[0] / M_proj[g, k, 0] - 1:+.2e}")


if __name__ == "__main__":
    main()
