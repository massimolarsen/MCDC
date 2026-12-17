"""
Simple checks of the integrated (add-and-subtract) sampler, piece by piece:

  1. projection: for a fixed incident state at a Lagrange node, every trial-basis moment
     int_g int (f - f~) P_a(x_g(E)) P_l(mu) dE dmu of the sampled weights is zero (checks
     kernel_f against the Kahn + azimuth sampler, the proposal, and f~ = Pi f);
  2. inner table: m_table (stratified random) against a deterministic quadrature of the
     same incident integral.

    MCDC_LIB=<hdf5lib-electrons> python check_split.py results/smc_T12_s2
"""

import math
import sys

import numpy as np
from numba import njit

from floor import load
from integrated import N_NODE, NODE_X, _h_row, h_table, m_table, sample_integrated
from model import E_MIN, grids
from physics import ELECTRON_MASS, Data, legendre, sigma_prime, xs_at
from projection import Projector
from sx import coef_at, psi_c


@njit(cache=True)
def basis_moments(out_s, eg, A, L, M):
    """M[g, a, l] += sum of w P_a(x_g(E)) P_l(mu) over the samples."""
    Pa = np.empty(max(A, 1))
    P = np.empty(L + 1)
    for i in range(out_s.shape[0]):
        w = out_s[i, 3]
        if w == 0.0:
            continue
        E, mu = out_s[i, 1], out_s[i, 2]
        g = np.searchsorted(eg, E, side="right") - 1
        if g < 0 or g >= eg.shape[0] - 1:
            continue
        legendre((2 * E - eg[g] - eg[g + 1]) / (eg[g + 1] - eg[g]), A - 1, Pa)
        legendre(mu, L, P)
        for a in range(A):
            for l in range(L + 1):
                M[g, a, l] += w * Pa[a] * P[l]


@njit(cache=True)
def m_deterministic(z, coef, zed, eg, L, tabs, hg, ht, xe, we, xm, wm, out):
    """int int Sigma_inc psi~_c(z, E', mu') H_gal(E') P_l(mu'): GL per trial bin and mu half."""
    grid, inc, pe, pp, coh, E_tab, Pf, mu_q, u_w = tabs
    G = eg.shape[0] - 1
    A = coef.shape[1]
    P = np.empty(17)
    cbuf = np.empty((coef.shape[2], coef.shape[3], coef.shape[4]))
    hrow = np.empty((A, L + 1))
    for gp in range(G):
        for ie in range(xe.shape[0]):
            Ei = 0.5 * (eg[gp] + eg[gp + 1]) + 0.5 * (eg[gp + 1] - eg[gp]) * xe[ie]
            coef_at(Ei, coef, eg, cbuf)
            sig = sigma_prime(Ei, grid, inc, pe, pp, coh, E_tab, Pf)
            for half in range(2):
                for im in range(xm.shape[0]):
                    mu = 0.5 * (xm[im] + 1.0) - (1.0 if half == 0 else 0.0)
                    v = (xs_at(Ei, grid, inc) * psi_c(z, mu, sig, cbuf, zed, L, P)
                         * 0.5 * we[ie] * (eg[gp + 1] - eg[gp]) * 0.5 * wm[im])
                    legendre(mu, L, P)
                    for g in range(G):
                        _h_row(Ei, g, hg, ht, hrow)
                        for a in range(A):
                            for l in range(L + 1):
                                out[g, a, l] += v * hrow[a, l] * P[l]


def main():
    K, L, A, B, G = 10, 7, 3, 3, 20
    T, E0, fine = load(sys.argv[1])[:3]
    zf, ef, mf = grids(T, E0)
    eg = np.geomspace(E_MIN, ef[-1], G + 1)
    edge = E0 / (1.0 + 2.0 * E0 / ELECTRON_MASS)
    eg[np.argmin(np.abs(np.log(eg[1:-1] / edge))) + 1] = edge
    zed = zf[:: (len(zf) - 1) // K]
    tabs = Data().arrays()
    proj = Projector(zf, ef, mf, zed, eg, L, E0, tabs, A=A, B=B)
    coef = proj.coefficients(proj.moments(fine))
    hg, ht = h_table(E_MIN, ef[-1], eg, L, A)
    k = 3
    zj = 0.5 * (zed[k] + zed[k + 1]) + 0.5 * (zed[k + 1] - zed[k]) * NODE_X[1]

    print("1. projection: trial-basis moments of (f - f~) at a node (should be 0)")
    for Ei, mu_in in ((6.0e5, 0.3), (2.0e5, -0.7), (9.0e4, 0.9)):
        R, N = 8, 2 ** 18
        inc = np.tile([zj, Ei, mu_in], (N, 1))
        batches = []
        for r in range(R):
            out = np.empty((N, 4))
            sample_integrated(inc, np.ones(N), N, coef, zed, eg, L, tabs, hg, ht, 0.8, 31 + r, out)
            M = np.zeros((G, A, L + 1))
            basis_moments(out, eg, A, L, M)
            batches.append(M)
        batches = np.array(batches)
        mean = batches.mean(axis=0)
        se = batches.std(axis=0, ddof=1) / math.sqrt(R)
        # scale: the f-only moment magnitude Sigma_inc psi H P_l(mu')
        cbuf = np.empty(coef.shape[2:])
        coef_at(Ei, coef, eg, cbuf)
        sig = sigma_prime(Ei, *tabs[:7])
        psi = psi_c(zj, mu_in, sig, cbuf, zed, L, np.empty(17)) * xs_at(Ei, tabs[0], tabs[1])
        Pl = np.empty(L + 1)
        legendre(mu_in, L, Pl)
        scale = np.zeros((G, A, L + 1))
        for g in range(G):
            hrow = np.empty((A, L + 1))
            _h_row(Ei, g, hg, ht, hrow)
            scale[g] = np.abs(psi * hrow * Pl)
        ok = se > 0
        z = mean[ok] / se[ok]
        print(f"   E'={Ei:.0e} mu'={mu_in:+.1f}: max |z| {np.max(np.abs(z)):.2f} over {ok.sum()} "
              f"moments, rms z {np.sqrt(np.mean(z**2)):.2f}; max |mean| / f-moment scale "
              f"{np.max(np.abs(mean)) / scale.max():.1e}")

    print("2. inner table: m_table vs deterministic quadrature at the cell's nodes")
    xe, we = np.polynomial.legendre.leggauss(16)
    xm, wm = np.polynomial.legendre.leggauss(32)
    m_ref = []
    for j in range(N_NODE):
        z = 0.5 * (zed[k] + zed[k + 1]) + 0.5 * (zed[k + 1] - zed[k]) * NODE_X[j]
        out = np.zeros((G, A, L + 1))
        m_deterministic(z, coef, zed, eg, L, tabs, hg, ht, xe, we, xm, wm, out)
        m_ref.append(out)
    m_ref = np.array(m_ref)
    reps = []
    for r in range(6):
        m = np.zeros((K, N_NODE, G, A, L + 1))
        m_table(coef, zed, eg, L, tabs, hg, ht, 400, 64, 1000 * (r + 1), m)
        reps.append(m[k])
    reps = np.array(reps)
    mean = reps.mean(axis=0)
    se = reps.std(axis=0, ddof=1) / math.sqrt(len(reps))
    big = np.abs(m_ref) > 1e-6 * np.abs(m_ref).max()
    z = (mean - m_ref)[big] / np.maximum(se[big], 1e-300)
    rel = np.abs(mean - m_ref)[big] / np.abs(m_ref)[big]
    print(f"   {big.sum()} entries: max |z| {np.max(np.abs(z)):.2f}, rms z {np.sqrt(np.mean(z**2)):.2f}; "
          f"median relative difference {np.median(rel):.1e}")


if __name__ == "__main__":
    main()
