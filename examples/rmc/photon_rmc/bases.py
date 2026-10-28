"""
Energy trial spaces for 0D continuous-energy photon RMC (writeups/photon/photon_energy_bases.tex).

Per source photon the volume-integrated flux solves (coherent dropped exactly in 0D)
    Sigma'(E) Phi(E) = delta(E - E0) + K' Phi,
    K' = Sigma_inc(E') p_KN(E | E') + 2 Sigma_pp(E') delta(E - m).
Trial: Phi~ = A0 delta(E - E0) + A1 delta(E - m) + sum_{g,a} c[g, a] b_{g,a}(E),
    b_{g,a}(E) = P_a(x_g(E)) * w(E),   w = 1 (flux basis) or 1 / Sigma'(E) (collision basis),
with x_g the bin coordinate in lethargy (variable 0) or energy (variable 1), a <= 2.

Materials: one or several elements; cross sections are summed per element on each
element's grid with MC/DC's linear interpolation (xs_mat).
"""

import math
import os

import h5py
import numpy as np
from numba import njit

ELECTRON_MASS = 510998.95  # eV, as MC/DC
REACTIONS = ("coherent_scattering", "incoherent_scattering", "photoelectric",
             "pair_production")

# ======================================================================================
# Material cross sections: elements on their own grids, stacked with offsets
# ======================================================================================


class Material:
    """Macroscopic xs of an element mixture, as MC/DC sums them (per element grid)."""

    def __init__(self, composition, library=None):
        library = library or os.environ["MCDC_LIB"]
        grids, tables, densities = [], {r: [] for r in REACTIONS}, []
        for element, density in composition.items():
            with h5py.File(os.path.join(library, f"{element}.h5"), "r") as f:
                grid = f["photon_reactions/xs_energy_grid"][()]
                for name in REACTIONS:
                    xs = np.zeros_like(grid)
                    for MT in [k for k in f[f"photon_reactions/{name}"] if k.startswith("MT")]:
                        d = f[f"photon_reactions/{name}/{MT}/xs"]
                        xs[d.attrs["offset"]:] += d[()]
                    tables[name].append(xs * density)
            grids.append(grid)
        self.offsets = np.cumsum([0] + [len(g) for g in grids]).astype(np.int64)
        self.grid = np.concatenate(grids)
        self.inc = np.concatenate(tables["incoherent_scattering"])
        self.pp = np.concatenate(tables["pair_production"])
        self.removal = (np.concatenate(tables["incoherent_scattering"])
                        + np.concatenate(tables["photoelectric"])
                        + np.concatenate(tables["pair_production"]))
        self.composition = dict(composition)

    def arrays(self):
        return self.offsets, self.grid, self.inc, self.pp, self.removal


@njit(cache=True)
def _xs_one(E, grid, table):
    i = np.searchsorted(grid, E, side="right") - 1
    i = min(max(i, 0), grid.shape[0] - 2)
    E0, E1 = grid[i], grid[i + 1]
    if E1 <= E0:
        return table[i + 1]
    return table[i] + (E - E0) / (E1 - E0) * (table[i + 1] - table[i])


@njit(cache=True)
def xs_mat(E, offsets, grid, table):
    """Sum over elements of MC/DC's interpolated (already macroscopic) xs."""
    total = 0.0
    for k in range(offsets.shape[0] - 1):
        a, b = offsets[k], offsets[k + 1]
        total += _xs_one(E, grid[a:b], table[a:b])
    return total


@njit(cache=True)
def pp_mat(E, offsets, grid, table):
    if E < 2.0 * ELECTRON_MASS:
        return 0.0
    return xs_mat(E, offsets, grid, table)


# ======================================================================================
# Klein-Nishina density of MC/DC's Kahn sampler
# ======================================================================================


@njit(cache=True)
def kn_norm(E_in):
    kappa = E_in / ELECTRON_MASS
    tau = 1.0 / (1.0 + 2.0 * kappa)
    a = 1.0 / kappa
    L = math.log(1.0 / tau)
    sin2 = 2.0 * a * L - 2.0 * a * (1.0 - tau) - a * a * ((1.0 / tau - 1.0) - 2.0 * L + (1.0 - tau))
    return L + 0.5 * (1.0 - tau * tau) - sin2


@njit(cache=True)
def kn_density(E, E_in):
    kappa = E_in / ELECTRON_MASS
    eps = E / E_in
    if eps > 1.0 or eps < 1.0 / (1.0 + 2.0 * kappa):
        return 0.0
    mu = 1.0 - (1.0 / eps - 1.0) / kappa
    return (1.0 / eps + eps - (1.0 - mu * mu)) / kn_norm(E_in) / E_in


@njit(cache=True)
def E_in_max(E):
    if E >= 0.5 * ELECTRON_MASS:
        return np.inf
    return E / (1.0 - 2.0 * E / ELECTRON_MASS)


@njit(cache=True)
def compton_edge(E_line):
    return E_line / (1.0 + 2.0 * E_line / ELECTRON_MASS)


# ======================================================================================
# Basis functions
# ======================================================================================


@njit(cache=True)
def legendre(a, x):
    if a == 0:
        return 1.0
    if a == 1:
        return x
    return 1.5 * x * x - 0.5


@njit(cache=True)
def bin_coordinate(E, lo, hi, variable):
    if variable == 0:
        return (2.0 * math.log(E) - math.log(lo) - math.log(hi)) / (math.log(hi) - math.log(lo))
    return (2.0 * E - lo - hi) / (hi - lo)


@njit(cache=True)
def weight(E, kind, xs):
    """Basis weight: 1 for the flux basis, 1 / Sigma'(E) for the collision basis."""
    if kind == 0:
        return 1.0
    offsets, grid, inc, pp, removal = xs
    return 1.0 / xs_mat(E, offsets, grid, removal)


@njit(cache=True)
def trial_value(E, edges, c, kind, variable, xs):
    """Continuum part of Phi~ at E."""
    g = np.searchsorted(edges, E, side="right") - 1
    if g < 0 or g >= c.shape[0]:
        return 0.0
    x = bin_coordinate(E, edges[g], edges[g + 1], variable)
    s = 0.0
    for a in range(c.shape[1]):
        s += c[g, a] * legendre(a, x)
    return s * weight(E, kind, xs)


GL_X, GL_W = np.polynomial.legendre.leggauss(24)


@njit(cache=True)
def in_scatter(E, edges, c, kind, variable, A0, E0, A1, xs):
    """K' Phi~ at E (continuum part of the emission): bins by Gauss-Legendre, lines exact."""
    offsets, grid, inc, pp, removal = xs
    total = 0.0
    hi_support = E_in_max(E)
    for g in range(c.shape[0]):
        a = max(edges[g], E)
        b = min(edges[g + 1], hi_support)
        if b <= a:
            continue
        nonzero = False
        for k in range(c.shape[1]):
            if c[g, k] != 0.0:
                nonzero = True
        if not nonzero:
            continue
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        s = 0.0
        for q in range(GL_X.shape[0]):
            Ei = mid + half * GL_X[q]
            x = bin_coordinate(Ei, edges[g], edges[g + 1], variable)
            v = 0.0
            for k in range(c.shape[1]):
                v += c[g, k] * legendre(k, x)
            s += GL_W[q] * xs_mat(Ei, offsets, grid, inc) * kn_density(E, Ei) * v * weight(
                Ei, kind, xs)
        total += half * s
    total += A0 * xs_mat(E0, offsets, grid, inc) * kn_density(E, E0)
    total += A1 * xs_mat(ELECTRON_MASS, offsets, grid, inc) * kn_density(E, ELECTRON_MASS)
    return total


@njit(cache=True)
def source_density(E, src):
    """Continuous source q(E) = norm / E on [lo, hi] (src = (active, lo, hi, norm))."""
    if src[0] == 0.0 or E < src[1] or E > src[2]:
        return 0.0
    return src[3] / E


def lethargy_source(lo, hi):
    """src tuple of a 1/E spectrum on [lo, hi] holding one photon."""
    return np.array([1.0, lo, hi, 1.0 / math.log(hi / lo)])


NO_SOURCE = np.zeros(4)


@njit(cache=True)
def residual(E, edges, c, kind, variable, A0, E0, A1, xs, src=NO_SOURCE):
    offsets, grid, inc, pp, removal = xs
    return (source_density(E, src) + in_scatter(E, edges, c, kind, variable, A0, E0, A1, xs)
            - xs_mat(E, offsets, grid, removal) * trial_value(E, edges, c, kind, variable, xs))


@njit(cache=True)
def line_residual(edges, c, kind, variable, A0, E0, A1, xs):
    """Weight of the 511 keV delta: 2 (A0 Sigma_pp(E0) + int Sigma_pp Phi~) - Sigma'(m) A1."""
    offsets, grid, inc, pp, removal = xs
    rate = 2.0 * A0 * pp_mat(E0, offsets, grid, pp)
    for g in range(c.shape[0]):
        a, b = max(edges[g], 2.0 * ELECTRON_MASS), edges[g + 1]
        if b <= a:
            continue
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        s = 0.0
        for q in range(GL_X.shape[0]):
            Ei = mid + half * GL_X[q]
            s += GL_W[q] * pp_mat(Ei, offsets, grid, pp) * trial_value(Ei, edges, c, kind,
                                                                         variable, xs)
        rate += 2.0 * half * s
    return rate - xs_mat(ELECTRON_MASS, offsets, grid, removal) * A1


# ======================================================================================
# Projection from sub-bin integrals (least squares; idempotent on the basis)
# ======================================================================================


def sub_edges(edges, S, variable):
    """S equal sub-bins per bin in the bin coordinate."""
    out = [edges[0]]
    for g in range(len(edges) - 1):
        lo, hi = edges[g], edges[g + 1]
        t = np.linspace(0.0, 1.0, S + 1)[1:]
        sub = np.exp(np.log(lo) + t * (np.log(hi) - np.log(lo))) if variable == 0 else lo + t * (hi - lo)
        out.extend(sub.tolist())
    out = np.array(out)
    out[-1] = edges[-1]
    return out


def basis_sub_integrals(edges, S, order, kind, variable, xs, n_gl=24):
    """B[g, s, a] = int_{sub s of bin g} b_{g,a}(E) dE."""
    x, w = np.polynomial.legendre.leggauss(n_gl)
    sub = sub_edges(edges, S, variable)
    G = len(edges) - 1
    B = np.zeros((G, S, order + 1))
    for g in range(G):
        for s in range(S):
            lo, hi = sub[g * S + s], sub[g * S + s + 1]
            Ei = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x
            for a in range(order + 1):
                vals = np.array([legendre(a, bin_coordinate(e, edges[g], edges[g + 1], variable))
                                 * weight(e, kind, xs) for e in Ei])
                B[g, s, a] = 0.5 * (hi - lo) * np.dot(w, vals)
    return B


def projector(B):
    """Per-bin least-squares map from sub-bin integrals to coefficients: P[g] (order+1, S)."""
    G, S, n = B.shape
    P = np.zeros((G, n, S))
    for g in range(G):
        # Scale rows by the bin width to keep the least squares well conditioned
        P[g] = np.linalg.pinv(B[g])
    return P


def project(P, T):
    """Coefficients (G, order+1) from sub-bin integrals T (G, S)."""
    return np.einsum("gas,gs->ga", P, T)


# ======================================================================================
# Deterministic reference (downward march on a fine grid; no up-scatter)
# ======================================================================================


@njit(cache=True)
def _reference(nodes, E0, A0, xs, A1_in, src=NO_SOURCE):
    """
    Phi at descending nodes by product trapezoid on the Volterra equation
    Sigma'(E) Phi(E) = A0 Si(E0) p(E|E0) + A1 Si(m) p(E|m) + int_E^{Emax} Si p Phi dE'.
    A1 is computed when the march passes below 2m (it needs Phi above 2m only) unless
    A1_in >= 0 is given.
    """
    offsets, grid, inc, pp, removal = xs
    N = nodes.shape[0]
    phi = np.zeros(N)
    sig_inc = np.empty(N)
    for i in range(N):
        sig_inc[i] = xs_mat(nodes[i], offsets, grid, inc)
    A1 = A1_in
    A1_done = A1_in >= 0.0
    for i in range(N):
        E = nodes[i]
        if not A1_done and E < ELECTRON_MASS * 1.0000001:
            # 511 line: pair production from the line and from Phi above 2m
            rate = 2.0 * A0 * pp_mat(E0, offsets, grid, pp)
            for j in range(i - 1):
                if nodes[j + 1] >= 2.0 * ELECTRON_MASS:
                    h = nodes[j] - nodes[j + 1]
                    rate += h * (pp_mat(nodes[j], offsets, grid, pp) * phi[j]
                                 + pp_mat(nodes[j + 1], offsets, grid, pp) * phi[j + 1])
            A1 = rate / xs_mat(ELECTRON_MASS, offsets, grid, removal)
            A1_done = True
        q = source_density(E, src) + A0 * xs_mat(E0, offsets, grid, inc) * kn_density(E, E0)
        if A1_done:
            q += A1 * xs_mat(ELECTRON_MASS, offsets, grid, inc) * kn_density(E, ELECTRON_MASS)
        hi = E_in_max(E)
        integral = 0.0
        diag = 0.0
        for j in range(i):
            # interval [nodes[j+1], nodes[j]] (descending), clipped to [E, hi]
            a, b = nodes[j + 1], nodes[j]
            if a > hi:
                continue
            fa = sig_inc[j + 1] * kn_density(E, a)
            fb = sig_inc[j] * kn_density(E, b) if b <= hi else 0.0
            if b > hi:
                # truncate at hi: linear interpolation of phi to hi
                t = (hi - a) / (b - a)
                ph = phi[j + 1] + t * (phi[j] - phi[j + 1])
                fb = sig_inc[j + 1] * kn_density(E, hi * (1.0 - 1e-14))
                integral += 0.5 * (hi - a) * (fa * (phi[j + 1] if j + 1 < i else 0.0) + fb * ph)
                continue
            if j + 1 == i:
                diag += 0.5 * (b - a) * fa
                integral += 0.5 * (b - a) * fb * phi[j]
            else:
                integral += 0.5 * (b - a) * (fa * phi[j + 1] + fb * phi[j])
        phi[i] = (q + integral) / (xs_mat(E, offsets, grid, removal) - diag)
    return phi, A1


def reference(E0, E_min, xs, N=20000, extra=(), src=NO_SOURCE):
    """
    Phi on a fine descending grid with the kinks as nodes. Mono source at E0 if src is
    inactive, else the continuous src on [src lo, src hi] (window top E0 = src hi, A0 = 0).
    """
    pts = set(np.geomspace(E_min, E0 * (1 - 1e-9), N).tolist())
    kinks = [compton_edge(E0), compton_edge(ELECTRON_MASS), 2 * ELECTRON_MASS, ELECTRON_MASS]
    if src[0] != 0.0:
        kinks += [src[1], src[2]]
    for e in (*kinks, *extra):
        if E_min < e < E0:
            pts.update([e * (1 - 1e-9), e * (1 + 1e-9)])
    nodes = np.array(sorted(pts, reverse=True))
    offsets, grid, inc, pp, removal = xs
    A0 = 0.0 if src[0] != 0.0 else 1.0 / xs_mat(E0, offsets, grid, removal)
    phi, A1 = _reference(nodes, E0, A0, xs, -1.0, src)
    return nodes, phi, A0, A1


def reference_sub_integrals(nodes, phi, sub):
    """int phi over each sub-bin from the reference (trapezoid on the fine nodes)."""
    E = nodes[::-1]
    f = phi[::-1]
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(E))])
    F = np.interp(sub, E, cum)
    return np.diff(F)


# ======================================================================================
# Residual masses
# ======================================================================================


@njit(cache=True)
def residual_on(points, edges, c, kind, variable, A0, E0, A1, xs, src=NO_SOURCE):
    out = np.empty(points.shape[0])
    for i in range(points.shape[0]):
        out[i] = residual(points[i], edges, c, kind, variable, A0, E0, A1, xs, src)
    return out


def floor(edges, c, kind, variable, A0, E0, A1, xs, E_min, n=8000, src=NO_SOURCE):
    """||r||_1 on the continuum (midpoint rule on n log cells) plus |r_511|."""
    fine = np.geomspace(E_min, E0 * (1 - 1e-12), n + 1)
    mids = np.sqrt(fine[:-1] * fine[1:])
    r = residual_on(mids, edges, c, kind, variable, A0, E0, A1, xs, src)
    r1 = line_residual(edges, c, kind, variable, A0, E0, A1, xs)
    return np.sum(np.abs(r) * np.diff(fine)), abs(r1), fine, r


def collisions(nodes, phi, A0, E0, A1, xs):
    """M = int Sigma' Phi dE + Sigma'(E0) A0 + Sigma'(m) A1 per source photon."""
    offsets, grid, inc, pp, removal = xs
    E = nodes[::-1]
    f = phi[::-1] * np.array([xs_mat(e, offsets, grid, removal) for e in E])
    return (np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(E))
            + A0 * xs_mat(E0, offsets, grid, removal)
            + A1 * xs_mat(ELECTRON_MASS, offsets, grid, removal))
