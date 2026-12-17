"""
Unbiasedness check of the integrated (add-and-subtract) residual sampler: region integrals of
the exact pointwise residual r = K' psi~ - Q~ against (integrated r_s weights) + int r_p, for a
realistic trial (Pi K' psi of an SMC reference).

    MCDC_LIB=<hdf5lib-electrons> python check_integrated.py results/smc_T12_s2
"""

import sys

import numpy as np
from scipy.stats import qmc

from floor import load
from integrated import N_NODE, h_table, m_table, residual_point_many, sample_integrated
from model import E_MIN, grids
from physics import ELECTRON_MASS, Data
from projection import Projector
from sx import residual_many


def main():
    name = sys.argv[1]
    K, L, A, B, G = 10, 7, 3, 3, 20
    T, E0, fine = load(name)[:3]
    zf, ef, mf = grids(T, E0)
    eg = np.geomspace(E_MIN, ef[-1], G + 1)
    edge = E0 / (1.0 + 2.0 * E0 / ELECTRON_MASS)
    eg[np.argmin(np.abs(np.log(eg[1:-1] / edge))) + 1] = edge
    zed = zf[:: (len(zf) - 1) // K]
    tabs = Data().arrays()
    proj = Projector(zf, ef, mf, zed, eg, L, E0, tabs, A=A, B=B)
    coef = proj.coefficients(proj.moments(fine))
    hg, ht = h_table(E_MIN, ef[-1], eg, L, A)
    m = np.zeros((K, N_NODE, G, A, L + 1))
    m_table(coef, zed, eg, L, tabs, hg, ht, 400, 64, 11, m)

    regions = [(0.0, 1.2, 2e5, 4e5, 0.0, 1.0), (4.8, 6.0, 1e5, 2e5, -1.0, 0.0),
               (10.8, 12.0, 5e5, 9e5, 0.0, 1.0), (0.0, 12.0, 3e4, 1e6, -1.0, 1.0)]
    span = np.log(ef[-1] / E_MIN)

    def uniform(Npow, seed):
        u = qmc.Sobol(3, scramble=True, seed=seed).random_base2(Npow)
        z = u[:, 0] * T
        E = E_MIN * np.exp(u[:, 1] * span)
        mu = 2.0 * u[:, 2] - 1.0
        dens = 1.0 / (T * span * E * 2.0)
        return np.column_stack([z, E, mu]), dens

    def inside(p, reg):
        z0, z1, e0, e1, m0, m1 = reg
        return ((p[:, 0] >= z0) & (p[:, 0] < z1) & (p[:, 1] >= e0) & (p[:, 1] < e1)
                & (p[:, 2] >= m0) & (p[:, 2] < m1))

    # Exact pointwise residual and r_p, R scrambles each
    R = 8
    exact, point = [], []
    for r_ in range(R):
        pts, dens = uniform(14, 100 + r_)
        r = np.empty(len(pts))
        residual_many(pts, coef, zed, eg, L, E0, tabs, r)
        rp = np.empty(len(pts))
        residual_point_many(pts, coef, zed, eg, L, E0, tabs, m, rp)
        exact.append([np.sum((r / dens)[inside(pts, g)]) / len(pts) for g in regions])
        point.append([np.sum((rp / dens)[inside(pts, g)]) / len(pts) for g in regions])
    exact, point = np.array(exact), np.array(point)

    # Integrated r_s: uniform incident proposal, R batches
    integ = []
    N_s = 2 ** 16
    for r_ in range(R):
        ipts, idens = uniform(16, 500 + r_)
        out = np.empty((N_s, 4))
        sample_integrated(ipts, idens, N_s, coef, zed, eg, L, tabs, hg, ht, 0.8, 900 + r_, out)
        integ.append([np.sum(out[inside(out[:, :3], g), 3]) for g in regions])
    integ = np.array(integ)

    for i, g in enumerate(regions):
        a = exact[:, i]
        b = point[:, i] + integ[:, i]
        se = np.hypot(a.std(ddof=1), b.std(ddof=1)) / np.sqrt(R)
        print(f"region {g}: exact {a.mean():+.5e}  split {b.mean():+.5e}  (r_p {point[:, i].mean():+.4e}, "
              f"r_s {integ[:, i].mean():+.4e})  z = {(b.mean() - a.mean()) / se:+.2f}")


if __name__ == "__main__":
    main()
