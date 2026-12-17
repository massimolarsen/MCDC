"""
Integrand-level weight cancellation for the slab SX residual (writeups/photon/photon_slab_sx.tex,
Sec. "Integrated sampler"; the add-and-subtract in-scatter terms of the dissertation,
Eqs. 2.12 and 3.13).

Split of the residual r = K' psi~ - Q~ (continuum):
    r = [K'_C psi~_c - S]  +  [S + K'_C psi_0 + K'_coh psi~ - Q~]
        r_s (integrated)     r_p (pointwise, cheap)
with K'_C the Compton kernel, psi~_c = T^-1 Q~ the collided trial and
    S(z, E, mu) = int int Sigma_inc(E') psi~_c(z, E', mu') f~(E, mu | E', mu') dE' dmu',
    f~ = Pi_{E mu} f, the Klein-Nishina slab kernel projected onto the trial's outgoing
energy-angle basis: f~ = sum_{a,l} (2a+1)/dE_g P_a(x_g(E)) (2l+1)/2 P_l(mu) H_gal(E') P_l(mu').
r_s is sampled jointly in (z, E', mu', E, mu) with weight
    Sigma_inc(E') [psi~_c(z, E', mu') f - sum_j l_j(z) psi~_c(z_j, E', mu') f~] / q,
the control term at the Lagrange nodes z_j of the cell; r_p uses
    S(z) = sum_j l_j(z) m(z_j),   m_gal(z_j) = int int Sigma_inc psi~_c(z_j, E', mu') H_gal(E') P_l(mu'),
with m estimated by stratified random sampling (an unbiased inner estimate), so the added and
subtracted terms agree in expectation and the residual estimator stays unbiased. H is one
interpolated table used in both places.
"""

import math

import numpy as np
from numba import njit, prange

from physics import ELECTRON_MASS, kn_density, kn_mu0, legendre, sigma_prime, xs_at
from projection import H
from sx import MAX_L, coef_at, psi_c, psi0, q_value, theta_avg_psi, coherent_accepted

N_NODE = 4  # Lagrange nodes per cell for the control term
NODE_X = np.polynomial.legendre.leggauss(N_NODE)[0]


def h_table(E_min, E0, eg, L, A, N=1500):
    """(grid, H[i, g, a, l]) on a log grid of incident energies."""
    grid = np.geomspace(E_min, E0, N)
    return grid, np.array([H(E, eg, L, A) for E in grid])


@njit(cache=True)
def _h_row(E_in, g, hg, ht, out):
    """out[a, l] = H[g, a, l](E_in), linear in log E on the table."""
    n = hg.shape[0]
    t = (math.log(E_in) - math.log(hg[0])) / (math.log(hg[-1]) - math.log(hg[0])) * (n - 1)
    i = min(max(int(t), 0), n - 2)
    f = min(max(t - i, 0.0), 1.0)
    out[:, :] = (1.0 - f) * ht[i, g] + f * ht[i + 1, g]


@njit(cache=True)
def _lagrange(z, zk, zk1, out):
    """Lagrange basis l_j(z) on the cell's Gauss-Legendre nodes."""
    xi = (2.0 * z - zk - zk1) / (zk1 - zk)
    for j in range(N_NODE):
        v = 1.0
        for m in range(N_NODE):
            if m != j:
                v *= (xi - NODE_X[m]) / (NODE_X[j] - NODE_X[m])
        out[j] = v


@njit(cache=True)
def _basis_energy(E, eg, g, A, out):
    x = (2.0 * E - eg[g] - eg[g + 1]) / (eg[g + 1] - eg[g])
    legendre(x, A - 1, out)


@njit(cache=True, parallel=True)
def m_table(coef, zed, eg, L, tabs, hg, ht, N_E, N_mu, seed, out):
    """
    out[k, j, g, a, l] = m_gal(z_kj) by stratified random sampling over (ln E', mu'):
    N_E strata in ln E' over the window and N_mu in mu', one uniform point each.
    """
    grid, inc, pe, pp, coh, E_tab, Pf, mu_q, u_w = tabs
    K = zed.shape[0] - 1
    G = eg.shape[0] - 1
    A = coef.shape[1]
    lo, hi = math.log(eg[0]), math.log(eg[-1])
    for node in prange(K * N_NODE):
        k = node // N_NODE
        j = node % N_NODE
        np.random.seed(seed + node)
        z = 0.5 * (zed[k] + zed[k + 1]) + 0.5 * (zed[k + 1] - zed[k]) * NODE_X[j]
        P = np.empty(MAX_L + 1)
        cbuf = np.empty((coef.shape[2], coef.shape[3], coef.shape[4]))
        hrow = np.empty((A, L + 1))
        acc = np.zeros((G, A, L + 1))
        for ie in range(N_E):
            lnE = lo + (ie + np.random.random()) * (hi - lo) / N_E
            Ei = math.exp(lnE)
            if not coef_at(Ei, coef, eg, cbuf):
                continue
            sig = sigma_prime(Ei, grid, inc, pe, pp, coh, E_tab, Pf)
            s_inc = xs_at(Ei, grid, inc)
            dE = Ei * (hi - lo) / N_E  # stratum width in E (dE = E dlnE)
            for im in range(N_mu):
                mu_in = -1.0 + (im + np.random.random()) * 2.0 / N_mu
                v = s_inc * psi_c(z, mu_in, sig, cbuf, zed, L, P) * dE * (2.0 / N_mu)
                if v == 0.0:
                    continue
                legendre(mu_in, L, P)
                for g in range(G):
                    _h_row(Ei, g, hg, ht, hrow)
                    for a in range(A):
                        for l in range(L + 1):
                            acc[g, a, l] += v * hrow[a, l] * P[l]
        out[k, j] = acc


@njit(cache=True)
def s_bar(z, E, mu, zed, eg, L, A, m):
    """S(z, E, mu) = sum_{a,l} (2a+1)/dE (2l+1)/2 P_a P_l sum_j l_j(z) m[k, j, g, a, l]."""
    K = zed.shape[0] - 1
    G = eg.shape[0] - 1
    g = np.searchsorted(eg, E, side="right") - 1
    if g < 0 or g >= G:
        return 0.0
    k = min(max(np.searchsorted(zed, z, side="right") - 1, 0), K - 1)
    lj = np.empty(N_NODE)
    _lagrange(z, zed[k], zed[k + 1], lj)
    Pa = np.empty(max(A, 1))
    _basis_energy(E, eg, g, A, Pa)
    P = np.empty(MAX_L + 1)
    legendre(mu, L, P)
    dE = eg[g + 1] - eg[g]
    total = 0.0
    for a in range(A):
        for l in range(L + 1):
            c = 0.0
            for j in range(N_NODE):
                c += lj[j] * m[k, j, g, a, l]
            total += (2 * a + 1) / dE * (2 * l + 1) * 0.5 * Pa[a] * P[l] * c
    return total


@njit(cache=True)
def residual_point(z, E, mu, coef, zed, eg, L, E0, tabs, m):
    """r_p = S + K'_C psi_0 + K'_coh psi~ - Q~ (no continuum Compton loop)."""
    grid, inc, pe, pp, coh, E_tab, Pf, mu_q, u_w = tabs
    A = coef.shape[1]
    P = np.empty(MAX_L + 1)
    cbuf = np.empty((coef.shape[2], coef.shape[3], coef.shape[4]))
    sigma0 = sigma_prime(E0, grid, inc, pe, pp, coh, E_tab, Pf)
    total = s_bar(z, E, mu, zed, eg, L, A, m)
    if E >= E0 / (1.0 + 2.0 * E0 / ELECTRON_MASS):
        total += xs_at(E0, grid, inc) * kn_density(E, E0) * theta_avg_psi(
            z, mu, kn_mu0(E, E0), 1.0, cbuf, zed, L, P, True, sigma0)
    if coef_at(E, coef, eg, cbuf):
        sig = sigma_prime(E, grid, inc, pe, pp, coh, E_tab, Pf)
        s_acc, nodes = coherent_accepted(E, grid, coh, E_tab, Pf, mu_q)
        if s_acc > 0.0:
            acc = 0.0
            for i in range(nodes.shape[0]):
                acc += u_w[i] * theta_avg_psi(z, mu, nodes[i], sig, cbuf, zed, L, P, False,
                                              sigma0)
            total += s_acc * acc
        total -= q_value(z, mu, cbuf, zed, L, P)
    return total


@njit(cache=True, parallel=True)
def residual_point_many(points, coef, zed, eg, L, E0, tabs, m, out):
    for i in prange(points.shape[0]):
        out[i] = residual_point(points[i, 0], points[i, 1], points[i, 2], coef, zed, eg, L,
                                E0, tabs, m)


@njit(cache=True, parallel=True)
def residual_point_moments(coef, zed, eg, L, E0, tabs, m, xz, wz, xe, we, xm, wm, out):
    """Moments of r_p against the trial basis (as sx.residual_moments)."""
    G = eg.shape[0] - 1
    K = zed.shape[0] - 1
    A = coef.shape[1]
    B = coef.shape[3]
    for g in prange(G):
        P = np.empty(MAX_L + 1)
        Pa = np.empty(A)
        Pb = np.empty(3)
        for ie in range(xe.shape[0]):
            x = xe[ie]
            E = 0.5 * (eg[g] + eg[g + 1]) + 0.5 * (eg[g + 1] - eg[g]) * x
            legendre(x, A - 1, Pa)
            for k in range(K):
                for iz in range(xz.shape[0]):
                    z = 0.5 * (zed[k] + zed[k + 1]) + 0.5 * (zed[k + 1] - zed[k]) * xz[iz]
                    Pb[0] = 1.0
                    if B > 1:
                        Pb[1] = xz[iz]
                    if B > 2:
                        Pb[2] = 1.5 * xz[iz] ** 2 - 0.5
                    for half in range(2):
                        for im in range(xm.shape[0]):
                            mu = 0.5 * (xm[im] + 1.0) - (1.0 if half == 0 else 0.0)
                            r = residual_point(z, E, mu, coef, zed, eg, L, E0, tabs, m)
                            w = (0.5 * we[ie] * (eg[g + 1] - eg[g]) * 0.5 * wz[iz]
                                 * (zed[k + 1] - zed[k]) * 0.5 * wm[im])
                            legendre(mu, L, P)
                            for a in range(A):
                                for b in range(B):
                                    for l in range(L + 1):
                                        out[g, a, k, b, l] += w * r * Pa[a] * Pb[b] * P[l]


@njit(cache=True)
def _klein_nishina(E):
    """MC/DC's Kahn sampler: (eps, mu0)."""
    kappa = E / ELECTRON_MASS
    tau = 1.0 / (1.0 + 2.0 * kappa)
    a1 = math.log(1.0 / tau)
    a2 = (1.0 - tau * tau) / 2.0
    while True:
        if np.random.random() * (a1 + a2) < a1:
            eps = tau * math.exp(np.random.random() * a1)
        else:
            eps = math.sqrt(tau * tau + np.random.random() * (1.0 - tau * tau))
        mu = min(max(1.0 - (1.0 / eps - 1.0) / kappa, -1.0), 1.0)
        if np.random.random() <= 1.0 - eps * (1.0 - mu * mu) / (1.0 + eps * eps):
            return eps, mu


@njit(cache=True)
def kernel_f(E, mu, E_in, mu_in):
    """f(E, mu | E', mu') = p(E | E') / (pi sqrt(1 - mu^2 - mu'^2 - mu0^2 + 2 mu mu' mu0))."""
    p = kn_density(E, E_in)
    if p == 0.0:
        return 0.0
    mu0 = kn_mu0(E, E_in)
    D = 1.0 - mu * mu - mu_in * mu_in - mu0 * mu0 + 2.0 * mu * mu_in * mu0
    if D <= 0.0:
        return 0.0
    return p / (math.pi * math.sqrt(D))


@njit(cache=True)
def kernel_f_tilde(E, mu, E_in, mu_in, eg, L, A, hg, ht):
    """f~ = sum_{a,l} (2a+1)/dE_g P_a(x_g(E)) (2l+1)/2 P_l(mu) H_gal(E') P_l(mu')."""
    G = eg.shape[0] - 1
    g = np.searchsorted(eg, E, side="right") - 1
    if g < 0 or g >= G:
        return 0.0
    hrow = np.empty((A, L + 1))
    _h_row(E_in, g, hg, ht, hrow)
    Pa = np.empty(max(A, 1))
    _basis_energy(E, eg, g, A, Pa)
    P = np.empty(MAX_L + 1)
    Q = np.empty(MAX_L + 1)
    legendre(mu, L, P)
    legendre(mu_in, L, Q)
    dE = eg[g + 1] - eg[g]
    total = 0.0
    for a in range(A):
        for l in range(L + 1):
            total += (2 * a + 1) / dE * (2 * l + 1) * 0.5 * Pa[a] * P[l] * hrow[a, l] * Q[l]
    return total


@njit(cache=True)
def sample_integrated(inc_pts, inc_dens, N, coef, zed, eg, L, tabs, hg, ht, alpha, seed, out):
    """
    r_s photons from incident points (z, E', mu') with density inc_dens: outgoing (E, mu)
    from alpha f + (1 - alpha) u (u uniform over the bins f~ reaches and mu in [-1, 1]);
    out rows (z, E, mu, w). Returns sum |w|.
    """
    np.random.seed(seed)
    grid, inc, pe, pp, coh, E_tab, Pf, mu_q, u_w = tabs
    K = zed.shape[0] - 1
    G = eg.shape[0] - 1
    A = coef.shape[1]
    P = np.empty(MAX_L + 1)
    cbuf = np.empty((coef.shape[2], coef.shape[3], coef.shape[4]))
    lj = np.empty(N_NODE)
    total = 0.0
    for i in range(inc_pts.shape[0]):
        z, Ei, mu_in = inc_pts[i, 0], inc_pts[i, 1], inc_pts[i, 2]
        out[i, 0] = z
        out[i, 1] = eg[0]
        out[i, 2] = 0.0
        out[i, 3] = 0.0
        if not coef_at(Ei, coef, eg, cbuf):
            continue
        sig = sigma_prime(Ei, grid, inc, pe, pp, coh, E_tab, Pf)
        s_inc = xs_at(Ei, grid, inc)
        # Outgoing energy support of f~: the bins overlapping [E' tau, E'] within the window
        lo_E = max(Ei / (1.0 + 2.0 * Ei / ELECTRON_MASS), eg[0])
        g_lo = max(np.searchsorted(eg, lo_E, side="right") - 1, 0)
        g_hi = min(np.searchsorted(eg, Ei, side="right") - 1, G - 1)
        E_lo, E_hi = eg[g_lo], eg[g_hi + 1]
        u = 1.0 / ((E_hi - E_lo) * 2.0)
        if np.random.random() < alpha:
            eps, mu0 = _klein_nishina(Ei)
            E = Ei * eps
            phi = 2.0 * math.pi * np.random.random()
            mu = mu_in * mu0 + math.sqrt(max(1.0 - mu_in * mu_in, 0.0)) * math.sqrt(
                max(1.0 - mu0 * mu0, 0.0)) * math.cos(phi)
            mu = min(max(mu, -1.0), 1.0)
        else:
            E = E_lo + np.random.random() * (E_hi - E_lo)
            mu = 2.0 * np.random.random() - 1.0
        if E < eg[0]:
            continue
        f = kernel_f(E, mu, Ei, mu_in)
        ft = kernel_f_tilde(E, mu, Ei, mu_in, eg, L, A, hg, ht)
        q = alpha * f + ((1.0 - alpha) * u if E_lo <= E <= E_hi else 0.0)
        if q <= 0.0:
            continue
        k = min(max(np.searchsorted(zed, z, side="right") - 1, 0), K - 1)
        _lagrange(z, zed[k], zed[k + 1], lj)
        control = 0.0
        for j in range(N_NODE):
            zj = 0.5 * (zed[k] + zed[k + 1]) + 0.5 * (zed[k + 1] - zed[k]) * NODE_X[j]
            control += lj[j] * psi_c(zj, mu_in, sig, cbuf, zed, L, P)
        value = s_inc * (psi_c(z, mu_in, sig, cbuf, zed, L, P) * f - control * ft)
        w = value / (inc_dens[i] * q * N)
        out[i, 1] = E
        out[i, 2] = mu
        out[i, 3] = w
        total += abs(w)
    return total
