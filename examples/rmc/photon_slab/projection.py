"""
Projection of the emission density K' psi onto the trial space (cells k, flat energy bins
g, Legendre order L) from binned azimuth-integrated flux (writeups/photon/photon_slab_sx.tex).

By the addition theorem E[P_l(mu) | mu', mu0] = P_l(mu') P_l(mu0), the moment of K' psi
against 1_k(z) 1_g(E) P_l(mu) is a track-length functional of psi with weight
    W_gl(E', mu') = [Sigma_inc(E') H_gl(E') + 1_g(E') Sigma_coh(1-P_f)(E') c_l(E')] P_l(mu'),
    H_gl(E') = int_g p(E | E') P_l(mu0(E, E')) dE,   c_l = E_acc[P_l(mu0)].
"""

import numpy as np

from physics import (ELECTRON_MASS, coherent_accepted, kn_density, kn_mu0, legendre,
                     sigma_prime, xs_at)


def H(E_in, eg, L):
    """H[g, l](E_in) by 16-point Gauss-Legendre on g within [E_in tau, E_in)."""
    x, w = np.polynomial.legendre.leggauss(16)
    lo = E_in / (1.0 + 2.0 * E_in / ELECTRON_MASS)
    out = np.zeros((len(eg) - 1, L + 1))
    P = np.empty(L + 1)
    for g in range(len(eg) - 1):
        a, b = max(eg[g], lo), min(eg[g + 1], E_in)
        if b <= a:
            continue
        for xi, wi in zip(x, w):
            E = 0.5 * (a + b) + 0.5 * (b - a) * xi
            legendre(kn_mu0(E, E_in), L, P)
            out[g] += 0.5 * (b - a) * wi * kn_density(E, E_in) * P
    return out


def weights(ef, eg, L, tabs, n_node=3):
    """Fine-bin averages Wbar[e, g, l] of the energy factor of W_gl (P_l(mu') separate)."""
    grid, inc, pe, pp, coh, E_tab, Pf, mu_q, u_w = tabs
    x, w = np.polynomial.legendre.leggauss(n_node)
    out = np.zeros((len(ef) - 1, len(eg) - 1, L + 1))
    P = np.empty(L + 1)
    for e in range(len(ef) - 1):
        for xi, wi in zip(x, w):
            E = 0.5 * (ef[e] + ef[e + 1]) + 0.5 * (ef[e + 1] - ef[e]) * xi
            val = xs_at(E, grid, inc) * H(E, eg, L)
            g = np.searchsorted(eg, E, side="right") - 1
            if 0 <= g < len(eg) - 1:
                s_acc, nodes = coherent_accepted(E, grid, coh, E_tab, Pf, mu_q)
                c = np.zeros(L + 1)
                for ui, mi in zip(u_w, nodes):
                    legendre(mi, L, P)
                    c += ui * P
                val[g] += s_acc * c
            out[e] += 0.5 * wi * val
    return out


def legendre_bin_averages(mf, L):
    """Pbar[j, l]: average of P_l over the mu bin j."""
    x, w = np.polynomial.legendre.leggauss(16)
    out = np.zeros((len(mf) - 1, L + 1))
    P = np.empty(L + 1)
    for j in range(len(mf) - 1):
        for xi, wi in zip(x, w):
            legendre(0.5 * (mf[j] + mf[j + 1]) + 0.5 * (mf[j + 1] - mf[j]) * xi, L, P)
            out[j] += 0.5 * wi * P
    return out


def uncollided_moments(zed, L, sigma0):
    """U[k, l] = int_k dz int_0^1 2 exp(-sigma0 z / mu) P_l(mu) dmu."""
    x, w = np.polynomial.legendre.leggauss(64)
    mu = 0.5 * (x + 1.0)
    w = 0.5 * w
    P = np.array([np.polynomial.legendre.legval(mu, np.eye(L + 1)[l]) for l in range(L + 1)])
    out = np.zeros((len(zed) - 1, L + 1))
    for k in range(len(zed) - 1):
        f = 2.0 * mu / sigma0 * (np.exp(-sigma0 * zed[k] / mu) - np.exp(-sigma0 * zed[k + 1] / mu))
        out[k] = (P * (w * f)).sum(axis=1)
    return out


class Projector:
    """Q~ coefficients a[g, k, l] from fine-binned collided flux T[kf, e, j]."""

    def __init__(self, zf, ef, mf, zed, eg, L, E0, tabs):
        assert np.all(np.isin(np.round(zed, 12), np.round(zf, 12))), "cells must align"
        self.zf, self.ef, self.mf, self.zed, self.eg, self.L = zf, ef, mf, zed, eg, L
        self.W = weights(ef, eg, L, tabs)
        self.Pbar = legendre_bin_averages(mf, L)
        grid, inc, pe, pp, coh, E_tab, Pf, mu_q, u_w = tabs
        sigma0 = sigma_prime(E0, grid, inc, pe, pp, coh, E_tab, Pf)
        self.U = uncollided_moments(zed, L, sigma0)
        self.W0 = xs_at(E0, grid, inc) * H(E0, eg, L)  # Compton from the E0 line [g, l]
        self.cell_of = np.searchsorted(zed, 0.5 * (zf[:-1] + zf[1:]), side="right") - 1

    def moments(self, T):
        """M[g, k, l] of K' psi for psi = psi_0 + (collided flux with bin integrals T)."""
        K = len(self.zed) - 1
        # sum over mu bins with Pbar, then over e with W
        A = np.einsum("zej,jl->zel", T, self.Pbar)          # [kf, e, l]
        B = np.einsum("zel,egl->zgl", A, self.W)             # [kf, g, l]
        M = np.zeros((len(self.eg) - 1, K, self.L + 1))
        for kf, k in enumerate(self.cell_of):
            M[:, k, :] += B[kf]
        M += np.einsum("kl,gl->gkl", self.U, self.W0)
        return M

    def coefficients(self, M):
        h = np.diff(self.zed)
        dE = np.diff(self.eg)
        l = np.arange(self.L + 1)
        return (2 * l + 1)[None, None, :] / 2.0 * M / (dE[:, None, None] * h[None, :, None])
