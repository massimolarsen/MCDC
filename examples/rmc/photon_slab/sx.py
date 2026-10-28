"""
Streaming-exact (SX) trial for a homogeneous photon slab [0, T] with an isotropic
incident flux on z = 0 (writeups/photon/photon_slab_sx.tex).

Unknown: the emission density Q~(z, E, mu) = sum_{a,l} c[g, a, k, l] P_a(x_g(E)) P_l(mu)
on spatial cells k, energy bins g with Legendre order a < A in the bin coordinate
x_g = (2E - E_g - E_g+1) / (E_g+1 - E_g) (A = 1: flat bins), and Legendre order L in mu. Trial: psi~ = psi_0 + T^-1 Q~ with T = mu d/dz + Sigma'(E), vacuum incoming,
evaluated exactly (closed form per cell). Residual: r = K' psi~ - Q~ (no streaming or
face term), evaluated pointwise by quadrature over (E', theta) and, for coherent
scattering, the accepted-cosine quantiles.
"""

import math

import numpy as np
from numba import njit, prange

from physics import (ELECTRON_MASS, coherent_accepted, interp_log_row, kn_density,
                     kn_mu0, legendre, sigma_prime, xs_at)

GL_E_X, GL_E_W = np.polynomial.legendre.leggauss(6)
GL_T_X, GL_T_W = np.polynomial.legendre.leggauss(12)
MAX_L = 16


@njit(cache=True)
def psi0(z, mu, sigma0):
    """Uncollided azimuth-integrated flux: 2 exp(-Sigma0 z / mu) for mu > 0 (unit current)."""
    if mu <= 0.0:
        return 0.0
    return 2.0 * math.exp(-sigma0 * z / mu)


@njit(cache=True)
def q_value(z, mu, coef_g, zed, L, P):
    """Q~ at (z, mu) for one energy bin: coef_g[k, l]."""
    K = zed.shape[0] - 1
    k = min(max(np.searchsorted(zed, z, side="right") - 1, 0), K - 1)
    legendre(mu, L, P)
    s = 0.0
    for l in range(L + 1):
        s += coef_g[k, l] * P[l]
    return s


@njit(cache=True)
def coef_at(E, coef, eg, out):
    """out[k, l] = sum_a coef[g, a, k, l] P_a(x_g(E)); False if E is outside the bins."""
    G = eg.shape[0] - 1
    g = np.searchsorted(eg, E, side="right") - 1
    if g < 0 or g >= G:
        return False
    x = (2.0 * E - eg[g] - eg[g + 1]) / (eg[g + 1] - eg[g])
    out[:, :] = 0.0
    p_prev, p = 1.0, x
    for a in range(coef.shape[1]):
        if a == 0:
            Pa = 1.0
        elif a == 1:
            Pa = x
        else:
            p_next = ((2 * a - 1) * x * p - (a - 1) * p_prev) / a
            p_prev, p = p, p_next
            Pa = p
        out[:, :] += coef[g, a] * Pa
    return True


@njit(cache=True)
def psi_c(z, mu, sig, coef_g, zed, L, P):
    """T^-1 Q~ at (z, mu) for one energy bin with total xs sig (exact, piecewise-constant z)."""
    K = zed.shape[0] - 1
    legendre(mu, L, P)
    total = 0.0
    if mu > 1.0e-12:
        for k in range(K):
            zk, zk1 = zed[k], zed[k + 1]
            if z <= zk:
                break
            q = 0.0
            for l in range(L + 1):
                q += coef_g[k, l] * P[l]
            if q == 0.0:
                continue
            if z >= zk1:
                total += q / sig * (math.exp(-sig * (z - zk1) / mu) - math.exp(-sig * (z - zk) / mu))
            else:
                total += q / sig * (-math.expm1(-sig * (z - zk) / mu))
    elif mu < -1.0e-12:
        a = -mu
        for k in range(K - 1, -1, -1):
            zk, zk1 = zed[k], zed[k + 1]
            if z >= zk1:
                break
            q = 0.0
            for l in range(L + 1):
                q += coef_g[k, l] * P[l]
            if q == 0.0:
                continue
            if z <= zk:
                total += q / sig * (math.exp(-sig * (zk - z) / a) - math.exp(-sig * (zk1 - z) / a))
            else:
                total += q / sig * (-math.expm1(-sig * (zk1 - z) / a))
    else:
        k = min(max(np.searchsorted(zed, z, side="right") - 1, 0), K - 1)
        q = 0.0
        for l in range(L + 1):
            q += coef_g[k, l] * P[l]
        total = q / sig
    return total


@njit(cache=True)
def _theta_pieces(mu, mu0):
    """theta in [0, pi] split where mu'(theta) = mu mu0 + s s0 cos(theta) changes sign."""
    s = math.sqrt(max(1.0 - mu * mu, 0.0))
    s0 = math.sqrt(max(1.0 - mu0 * mu0, 0.0))
    c = mu * mu0
    b = s * s0
    split = -1.0
    if b > 0.0 and c - b < 0.0 < c + b:
        split = math.acos(-c / b)
    return c, b, split


@njit(cache=True)
def theta_avg_psi(z, mu, mu0, sig, coef_g, zed, L, P, uncollided, sigma0):
    """(1/pi) int_0^pi psi(z, mu mu0 + s s0 cos theta) d theta, Gauss-Legendre per piece."""
    c, b, split = _theta_pieces(mu, mu0)
    total = 0.0
    lo = 0.0
    for piece in range(2):
        if split < 0.0:
            if piece == 1:
                break
            hi = math.pi
        else:
            hi = split if piece == 0 else math.pi
            lo = 0.0 if piece == 0 else split
        half = 0.5 * (hi - lo)
        mid = 0.5 * (hi + lo)
        for q in range(GL_T_X.shape[0]):
            th = mid + half * GL_T_X[q]
            mup = c + b * math.cos(th)
            if uncollided:
                v = psi0(z, mup, sigma0)
            else:
                v = psi_c(z, mup, sig, coef_g, zed, L, P)
            total += GL_T_W[q] * half * v
    return total / math.pi


@njit(cache=True)
def k_psi(z, E, mu, coef, zed, eg, L, E0, tabs):
    """K' psi~ at (z, E, mu) for E in the continuum window (E < E0)."""
    grid, inc, pe, pp, coh, E_tab, Pf, mu_q, u_w = tabs
    P = np.empty(MAX_L + 1)
    cbuf = np.empty((coef.shape[2], coef.shape[3]))
    sigma0 = sigma_prime(E0, grid, inc, pe, pp, coh, E_tab, Pf)
    total = 0.0
    # Compton from the uncollided line
    kappa0 = E0 / ELECTRON_MASS
    if E >= E0 / (1.0 + 2.0 * kappa0):
        mu0 = kn_mu0(E, E0)
        total += xs_at(E0, grid, inc) * kn_density(E, E0) * theta_avg_psi(
            z, mu, mu0, 1.0, cbuf, zed, L, P, True, sigma0)
    # Compton from the collided continuum, E' in [E, E'_max(E)]
    if E >= 0.5 * ELECTRON_MASS:
        hi_support = np.inf
    else:
        hi_support = E / (1.0 - 2.0 * E / ELECTRON_MASS)
    G = eg.shape[0] - 1
    for g in range(G):
        a = max(eg[g], E)
        b = min(eg[g + 1], hi_support)
        if b <= a:
            continue
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        for q in range(GL_E_X.shape[0]):
            Ei = mid + half * GL_E_X[q]
            if not coef_at(Ei, coef, eg, cbuf):
                continue
            sig = sigma_prime(Ei, grid, inc, pe, pp, coh, E_tab, Pf)
            mu0 = kn_mu0(E, Ei)
            total += GL_E_W[q] * half * xs_at(Ei, grid, inc) * kn_density(E, Ei) * theta_avg_psi(
                z, mu, mu0, sig, cbuf, zed, L, P, False, sigma0)
    # Coherent (accepted part) within the collided continuum at the same energy
    if coef_at(E, coef, eg, cbuf):
        sig = sigma_prime(E, grid, inc, pe, pp, coh, E_tab, Pf)
        s_acc, nodes = coherent_accepted(E, grid, coh, E_tab, Pf, mu_q)
        if s_acc > 0.0:
            acc = 0.0
            for i in range(nodes.shape[0]):
                acc += u_w[i] * theta_avg_psi(z, mu, nodes[i], sig, cbuf, zed, L, P,
                                              False, sigma0)
            total += s_acc * acc
    return total


@njit(cache=True)
def line_e0_weight(z, mu, E0, tabs):
    """
    Coherent emission of the uncollided line, a delta at E0 (outside the continuum trial):
    Sigma_coh(E0)(1 - P_f) int f_acc psi_0 -- part of the residual, per unit z and mu.
    """
    grid, inc, pe, pp, coh, E_tab, Pf, mu_q, u_w = tabs
    P = np.empty(MAX_L + 1)
    sigma0 = sigma_prime(E0, grid, inc, pe, pp, coh, E_tab, Pf)
    s_acc, nodes = coherent_accepted(E0, grid, coh, E_tab, Pf, mu_q)
    acc = 0.0
    dummy = np.zeros((1, 1))
    for i in range(nodes.shape[0]):
        acc += u_w[i] * theta_avg_psi(z, mu, nodes[i], 1.0, dummy, np.array([0.0, 1.0]), 0, P,
                                      True, sigma0)
    return s_acc * acc


@njit(cache=True)
def residual(z, E, mu, coef, zed, eg, L, E0, tabs):
    """Continuum residual r = K' psi~ - Q~ at (z, E, mu), E in [E_min, E0)."""
    P = np.empty(MAX_L + 1)
    cbuf = np.empty((coef.shape[2], coef.shape[3]))
    q = q_value(z, mu, cbuf, zed, L, P) if coef_at(E, coef, eg, cbuf) else 0.0
    return k_psi(z, E, mu, coef, zed, eg, L, E0, tabs) - q


@njit(cache=True, parallel=True)
def residual_many(points, coef, zed, eg, L, E0, tabs, out):
    for i in prange(points.shape[0]):
        out[i] = residual(points[i, 0], points[i, 1], points[i, 2], coef, zed, eg, L, E0, tabs)


@njit(cache=True, parallel=True)
def line_many(points, E0, tabs, out):
    for i in prange(points.shape[0]):
        out[i] = line_e0_weight(points[i, 0], points[i, 2], E0, tabs)


@njit(cache=True, parallel=True)
def psi_c_bins(coef, zed, eg, L, zf, ef, mf, tabs, xz, wz, xe, we, xm, wm, out):
    """
    Bin integrals of T^-1 Q~ over the fine tally grid (zf, ef, mf): Gauss-Legendre nodes
    (xz, wz), (xe, we), (xm, wm) on [-1, 1] per fine bin. out[kz, e, j].
    """
    grid, inc, pe, pp, coh, E_tab, Pf, mu_q, u_w = tabs
    for e in prange(ef.shape[0] - 1):
        P = np.empty(MAX_L + 1)
        cbuf = np.empty((coef.shape[2], coef.shape[3]))
        for ie in range(xe.shape[0]):
            E = 0.5 * (ef[e] + ef[e + 1]) + 0.5 * (ef[e + 1] - ef[e]) * xe[ie]
            if not coef_at(E, coef, eg, cbuf):
                continue
            sig = sigma_prime(E, grid, inc, pe, pp, coh, E_tab, Pf)
            for kz in range(zf.shape[0] - 1):
                for iz in range(xz.shape[0]):
                    z = 0.5 * (zf[kz] + zf[kz + 1]) + 0.5 * (zf[kz + 1] - zf[kz]) * xz[iz]
                    for j in range(mf.shape[0] - 1):
                        for im in range(xm.shape[0]):
                            mu = 0.5 * (mf[j] + mf[j + 1]) + 0.5 * (mf[j + 1] - mf[j]) * xm[im]
                            v = psi_c(z, mu, sig, cbuf, zed, L, P)
                            out[kz, e, j] += (0.125 * we[ie] * wz[iz] * wm[im] * v
                                              * (ef[e + 1] - ef[e]) * (zf[kz + 1] - zf[kz])
                                              * (mf[j + 1] - mf[j]))


@njit(cache=True, parallel=True)
def residual_moments(coef, zed, eg, L, E0, tabs, xz, wz, xe, we, xm, wm, out):
    """
    out[g, a, k, l] = int_k int_g int_{-1}^{1} r(z, E, mu) P_a(x_g(E)) P_l(mu): the moments
    of the pointwise residual by tensor Gauss-Legendre (mu split at 0).
    """
    G = eg.shape[0] - 1
    K = zed.shape[0] - 1
    A = coef.shape[1]
    for g in prange(G):
        P = np.empty(MAX_L + 1)
        Pa = np.empty(A)
        for ie in range(xe.shape[0]):
            x = xe[ie]
            E = 0.5 * (eg[g] + eg[g + 1]) + 0.5 * (eg[g + 1] - eg[g]) * x
            legendre(x, A - 1, Pa)
            for k in range(K):
                for iz in range(xz.shape[0]):
                    z = 0.5 * (zed[k] + zed[k + 1]) + 0.5 * (zed[k + 1] - zed[k]) * xz[iz]
                    for half in range(2):
                        for im in range(xm.shape[0]):
                            mu = 0.5 * (xm[im] + 1.0) - (1.0 if half == 0 else 0.0)
                            r = residual(z, E, mu, coef, zed, eg, L, E0, tabs)
                            w = (0.5 * we[ie] * (eg[g + 1] - eg[g]) * 0.5 * wz[iz]
                                 * (zed[k + 1] - zed[k]) * 0.5 * wm[im])
                            legendre(mu, L, P)
                            for a in range(A):
                                for l in range(L + 1):
                                    out[g, a, k, l] += w * r * Pa[a] * P[l]
