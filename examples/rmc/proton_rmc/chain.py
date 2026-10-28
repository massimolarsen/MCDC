"""
MC/DC's proton condensed-history step in an infinite medium with nuclear reactions off,
as a Markov chain on the step-start energy (writeups/proton/proton_rmc_0d.tex, Sec. 2):

  from step-start energy E (eV):  score track length d(E) at E,
                                   if E <= E_cut: die,
                                   else E' = E - clamp(mu(E) + s(E) Z, 0, E), Z ~ N(0, 1)
  d(E)  = fel E / (S(E) rho)        (max_condensed_step_distance)
  mu(E) = S(E) rho d(E) = fel E     (mean loss over the step)
  s(E)^2 = 0.1569 rho (Z/A) d(E) MeV^2   (Bohr straggling)

The step-start density chi solves chi = q + P chi; the track-length flux per unit energy
is phi = d chi. Everything here is numba so the residual can be evaluated exactly at
every sampled residual particle.
"""

import math

import numpy as np
from numba import njit

from mcdc.constant import PROTON_CUTOFF_ENERGY

E_CUT = float(PROTON_CUTOFF_ENERGY)
SQRT2 = math.sqrt(2.0)
SQRT2PI = math.sqrt(2.0 * math.pi)

# 32-point Gauss-Legendre on [-1, 1]
GL_X, GL_W = np.polynomial.legendre.leggauss(32)


class Medium:
    """One-nuclide medium as MC/DC evaluates it (calculate_total_stopping_power)."""

    def __init__(self, h5_path, atom_density, fel):
        import h5py

        with h5py.File(h5_path, "r") as f:
            self.table_E = f["stopping_power/energy"][()].astype(np.float64)  # MeV
            self.table_S = f["stopping_power/total_stopping_power"][()].astype(np.float64)
            awr = float(f["atomic_weight_ratio"][()])
            self.Z = float(f["atomic_number"][()])
            self.A = float(f["mass_number"][()])
        self.rho = atom_density * 1e24 * awr / 6.022e23  # g/cm^3, MC/DC's formula
        self.fel = fel

    def args(self):
        return (self.table_E, self.table_S, self.rho, self.Z / self.A, self.fel)


@njit(cache=True)
def stopping(E, table_E, table_S):
    """S(E) [eV cm^2/g]: clamped linear table in MeV, times 1e6."""
    x = E / 1.0e6
    if x <= table_E[0]:
        return table_S[0] * 1.0e6
    if x >= table_E[-1]:
        return table_S[-1] * 1.0e6
    return np.interp(x, table_E, table_S) * 1.0e6


@njit(cache=True)
def step(E, table_E, table_S, rho, ZA, fel):
    """(d, mu, s): step length [cm], mean energy loss [eV], straggling sd [eV]."""
    S = stopping(E, table_E, table_S)
    d = fel * E / S / rho
    mu = S * rho * d
    s = math.sqrt(0.1569 * rho * ZA * d) * 1.0e6
    return d, mu, s


@njit(cache=True)
def _Phi(x):
    return 0.5 * math.erfc(-x / SQRT2)


@njit(cache=True)
def kernel(Ep, E, table_E, table_S, rho, ZA, fel):
    """Continuous density of the next step-start energy E given Ep (0 < E < Ep)."""
    if E <= 0.0 or E >= Ep:
        return 0.0
    _, mu, s = step(Ep, table_E, table_S, rho, ZA, fel)
    z = (Ep - E - mu) / s
    return math.exp(-0.5 * z * z) / (s * SQRT2PI)


@njit(cache=True)
def stay(E, table_E, table_S, rho, ZA, fel):
    """Point mass at E' = E (sampled loss < 0, clamped to 0)."""
    _, mu, s = step(E, table_E, table_S, rho, ZA, fel)
    return _Phi(-mu / s)


BASIS_FLAT = 0  # phi~ constant per bin: chi~ = c_g / d(E)
BASIS_CSDA = 1  # chi~ = c_g N_>(E) / (fel E): the CSDA step-start density of the source
TRAILER = 3  # trial arrays end with (basis, source low, source high); high <= low: mono


@njit(cache=True)
def basis_value(E, meta, table_E, table_S, rho, ZA, fel):
    """b(E) of the basis meta = (basis, source low, source high)."""
    if meta[0] == BASIS_CSDA:
        above = 1.0  # N_>(E): fraction of source particles born above E
        if meta[2] > meta[1] and E > meta[1]:
            above = max(meta[2] - E, 0.0) / (meta[2] - meta[1])
        return above / (fel * E)
    d, _, _ = step(E, table_E, table_S, rho, ZA, fel)
    return 1.0 / d


@njit(cache=True)
def chi_trial(E, edges, phi, table_E, table_S, rho, ZA, fel):
    """chi~ = c_g b(E) on (edges[0], edges[-1]] (phi = c followed by the meta), else 0."""
    if E <= edges[0] or E > edges[-1]:
        return 0.0
    G = phi.shape[0] - TRAILER
    g = min(np.searchsorted(edges, E) - 1, G - 1)
    return phi[g] * basis_value(E, phi[G:], table_E, table_S, rho, ZA, fel)


@njit(cache=True)
def in_scatter(E, edges, phi, table_E, table_S, rho, ZA, fel):
    """int_E^{E0} kernel(E' -> E) chi~(E') dE' by Gauss-Legendre, split at trial edges."""
    E0 = edges[-1]
    Ec = E / (1.0 - fel)  # E' whose mean landing point is E
    _, _, sc = step(min(Ec, E0), table_E, table_S, rho, ZA, fel)
    half = 14.0 * sc / (1.0 - fel)
    a = max(E, Ec - half)
    b = min(E0, Ec + half)
    if a >= b:
        return 0.0
    total = 0.0
    lo = a
    k = np.searchsorted(edges, a, side="right")
    while lo < b:
        hi = b
        if k < edges.shape[0] and edges[k] < b:
            hi = edges[k]
        k += 1
        if hi > lo:
            half_width = 0.5 * (hi - lo)
            mid = 0.5 * (hi + lo)
            for i in range(GL_X.shape[0]):
                Ep = mid + half_width * GL_X[i]
                total += half_width * GL_W[i] * kernel(Ep, E, table_E, table_S, rho, ZA, fel) \
                    * chi_trial(Ep, edges, phi, table_E, table_S, rho, ZA, fel)
        lo = hi
    return total


@njit(cache=True)
def source(E, E0, src):
    """
    Continuous source of step starts: src[0] == 0: q_c = kernel(E0 -> E), what is left
    of a mono E0 source after its first (deterministic) step; src[0] == 1: flat
    density 1 / (src[2] - src[1]) on [src[1], src[2]].
    """
    if src[0] == 1.0:
        if src[1] <= E <= src[2]:
            return 1.0 / (src[2] - src[1])
        return 0.0
    return -1.0  # mono: evaluated by the caller with the kernel


@njit(cache=True)
def residual(E, E0, edges, phi, table_E, table_S, rho, ZA, fel, src):
    """
    r(E) = q(E) + int kernel chi~ + stay(E) chi~(E) - chi~(E) on (E_cut, E0].
    """
    if E <= edges[0] or E > E0:
        return 0.0
    chi = chi_trial(E, edges, phi, table_E, table_S, rho, ZA, fel)
    r = source(E, E0, src)
    if r < 0.0:
        r = kernel(E0, E, table_E, table_S, rho, ZA, fel)
    r += in_scatter(E, edges, phi, table_E, table_S, rho, ZA, fel)
    r += (stay(E, table_E, table_S, rho, ZA, fel) - 1.0) * chi
    return r


def fine_nodes(edges, medium, per_sd=3.0):
    """Nodes on [edges[0], edges[-1]] spaced s(E)/per_sd, including every trial edge."""
    args = medium.args()
    nodes = [edges[0]]
    E = edges[0]
    while E < edges[-1]:
        _, _, s = step(E, *args)
        E = min(E + s / per_sd, edges[-1])
        nodes.append(E)
    return np.unique(np.concatenate([np.array(nodes), edges]))


@njit(cache=True)
def residual_on(nodes, E0, edges, phi, table_E, table_S, rho, ZA, fel, src):
    out = np.empty(nodes.shape[0])
    for i in range(nodes.shape[0]):
        out[i] = residual(nodes[i], E0, edges, phi, table_E, table_S, rho, ZA, fel, src)
    return out


@njit(cache=True)
def sample(N, seed, nodes, r_nodes, defensive, E0, edges, phi, table_E, table_S, rho,
           ZA, fel, src, out_E, out_w):
    """
    N residual energies with weights r(E)/p(E): p = (1 - a) envelope + a log-uniform,
    the envelope piecewise constant on node cells with height max |r| at the cell ends.
    """
    np.random.seed(seed)
    M = nodes.shape[0] - 1
    cell = np.empty(M)
    for k in range(M):
        cell[k] = max(abs(r_nodes[k]), abs(r_nodes[k + 1])) * (nodes[k + 1] - nodes[k])
    cdf = np.empty(M + 1)
    cdf[0] = 0.0
    for k in range(M):
        cdf[k + 1] = cdf[k] + cell[k]
    H = cdf[M]
    lo, hi = nodes[0], nodes[M]
    log_range = math.log(hi / lo)
    for n in range(N):
        if np.random.random() < defensive:
            E = lo * math.exp(np.random.random() * log_range)
        else:
            k = min(np.searchsorted(cdf, np.random.random() * H, side="right") - 1, M - 1)
            E = nodes[k] + np.random.random() * (nodes[k + 1] - nodes[k])
        k = min(max(np.searchsorted(nodes, E, side="right") - 1, 0), M - 1)
        p = (1.0 - defensive) * cell[k] / (H * (nodes[k + 1] - nodes[k])) \
            + defensive / (E * log_range)
        out_E[n] = E
        out_w[n] = residual(E, E0, edges, phi, table_E, table_S, rho, ZA, fel, src) / p


@njit(cache=True)
def sweep(nodes, E0, table_E, table_S, rho, ZA, fel, src):
    """
    Deterministic solution of chi(E) (1 - stay(E)) = q_c(E) + int_{E}^{E0} kernel chi
    on the nodes, descending (transitions only lower the energy). The in-scatter
    integral uses the trapezoid rule on the nodes above E (the kernel is negligible
    within a few sd of E' = E, where the unknown is not yet known).
    """
    M = nodes.shape[0]
    chi = np.zeros(M)
    for i in range(M - 2, -1, -1):
        E = nodes[i]
        acc = source(E, E0, src)
        if acc < 0.0:
            acc = kernel(E0, E, table_E, table_S, rho, ZA, fel)
        Ec = E / (1.0 - fel)
        _, _, sc = step(min(Ec, E0), table_E, table_S, rho, ZA, fel)
        upper = min(E0, Ec + 14.0 * sc / (1.0 - fel))
        j = i + 1
        prev = 0.0
        while j < M and nodes[j] <= upper:
            f = kernel(nodes[j], E, table_E, table_S, rho, ZA, fel) * chi[j]
            acc += 0.5 * (f + prev) * (nodes[j] - nodes[j - 1])
            prev = f
            j += 1
        chi[i] = acc / (1.0 - stay(E, table_E, table_S, rho, ZA, fel))
    return chi
