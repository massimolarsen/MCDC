"""
Continuous-energy photon kernels of MC/DC in slab angles (writeups/photon/photon_slab_sx.tex):
cross sections, the Klein-Nishina energy-angle law (Kahn sampler) and the coherent law
of MC/DC's capped rejection sampler, for Al.

Operator in a slab (psi azimuth-integrated, mu = Omega . z):
    mu dpsi/dz + Sigma'(E) psi = K' psi,
    Sigma' = Sigma_inc + Sigma_pe + Sigma_pp + Sigma_coh (1 - P_f)
    K' = Compton (KN) + coherent accepted part [+ pair 511 line above threshold],
the forward fallback (probability P_f) of the coherent sampler being an exact null event.
"""

import math
import os
import sys

import h5py
import numpy as np
from numba import njit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "photon_rmc"))
from rmc0d import (DENSITY, ELECTRON_MASS, ELEMENT, element_tables,  # noqa: E402
                   kn_density, xs_at)

HC = 12398.42  # eV angstrom, as MC/DC
N_REJECT = 1000  # MC/DC's coherent rejection cap


class Data:
    """Macroscopic cross sections and coherent tables of the slab material."""

    def __init__(self, library=None, N_E=3000, N_quantile=24):
        grid, xs = element_tables(ELEMENT, library)
        xs = {k: DENSITY * v for k, v in xs.items()}
        self.grid = grid
        self.inc = xs["incoherent_scattering"]
        self.pe = xs["photoelectric"]
        self.pp = xs["pair_production"]
        self.coh = xs["coherent_scattering"]
        library = library or os.environ["MCDC_LIB"]
        with h5py.File(os.path.join(library, f"{ELEMENT}.h5"), "r") as f:
            g = f["photon_reactions/coherent_scattering/MT502/form_factor"]
            self.ff_q = g["momentum_transfer"][()]
            self.ff_v = g["value"][()]
        # Coherent acceptance a(E), fallback P_f(E) and accepted-cosine quantiles on a
        #   log energy grid
        self.E_tab = np.geomspace(1.0e3, 2.0e7, N_E)
        self.u_nodes, self.u_weights = np.polynomial.legendre.leggauss(N_quantile)
        self.u_nodes = 0.5 * (self.u_nodes + 1.0)
        self.u_weights = 0.5 * self.u_weights
        self.Pf = np.empty(N_E)
        self.mu_q = np.empty((N_E, N_quantile))
        for i, E in enumerate(self.E_tab):
            a, mu_q = self._coherent(E)
            self.Pf[i] = (1.0 - a) ** N_REJECT
            self.mu_q[i] = mu_q

    def _coherent(self, E):
        """Acceptance a = 1/2 int w dmu and the quantiles of w(mu)/(2a) at u_nodes."""
        k = E / HC
        q_max = 2.0 * k
        F0 = np.interp(0.0, self.ff_q, self.ff_v)
        # q grid: table nodes below q_max, each interval split 8 ways, plus q_max
        nodes = self.ff_q[self.ff_q < q_max]
        fine = np.concatenate([np.linspace(a, b, 9)[:-1] for a, b in zip(nodes[:-1], nodes[1:])]
                              + [np.linspace(nodes[-1], q_max, 9)])
        mu = 1.0 - fine**2 / (2.0 * k * k)
        w = (np.interp(fine, self.ff_q, self.ff_v) / F0) ** 2 * 0.5 * (1.0 + mu * mu)
        # d mu = q / k^2 dq; integrate from q_max (mu = -1) to 0 (mu = 1)
        dens = w * fine / (k * k)
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(fine))])
        a = 0.5 * cum[-1]
        # CDF in mu from -1 (q = q_max) upward: F(mu) = (cum[-1] - cum(q)) / cum[-1]
        cdf_mu = (cum[-1] - cum) / cum[-1]
        order = np.argsort(mu)
        mu_q = np.interp(self.u_nodes, cdf_mu[order], mu[order])
        return a, mu_q

    def arrays(self):
        return (self.grid, self.inc, self.pe, self.pp, self.coh, self.E_tab, self.Pf,
                self.mu_q, self.u_weights)


@njit(cache=True)
def interp_log_row(E, E_tab, values):
    """Linear interpolation in log E of values[i] (1D) or rows (2D -> row)."""
    t = (math.log(E) - math.log(E_tab[0])) / (math.log(E_tab[-1]) - math.log(E_tab[0]))
    t *= E_tab.shape[0] - 1
    i = min(max(int(t), 0), E_tab.shape[0] - 2)
    f = t - i
    return i, f


@njit(cache=True)
def sigma_prime(E, grid, inc, pe, pp, coh, E_tab, Pf):
    """Sigma'(E): total minus the coherent forward-fallback null part."""
    i, f = interp_log_row(E, E_tab, Pf)
    pf = (1.0 - f) * Pf[i] + f * Pf[i + 1]
    s = xs_at(E, grid, inc) + xs_at(E, grid, pe) + xs_at(E, grid, coh) * (1.0 - pf)
    if E >= 2.0 * ELECTRON_MASS:
        s += xs_at(E, grid, pp)
    return s


@njit(cache=True)
def coherent_accepted(E, grid, coh, E_tab, Pf, mu_q):
    """(Sigma_coh (1 - P_f), quantile cosines of the accepted density) at E."""
    i, f = interp_log_row(E, E_tab, Pf)
    pf = (1.0 - f) * Pf[i] + f * Pf[i + 1]
    nodes = (1.0 - f) * mu_q[i] + f * mu_q[i + 1]
    return xs_at(E, grid, coh) * (1.0 - pf), nodes


@njit(cache=True)
def kn_mu0(E, E_in):
    """Compton scattering cosine taking E_in to E."""
    return 1.0 - (E_in / E - 1.0) / (E_in / ELECTRON_MASS)


@njit(cache=True)
def legendre(x, L, out):
    out[0] = 1.0
    if L >= 1:
        out[1] = x
    for l in range(2, L + 1):
        out[l] = ((2 * l - 1) * x * out[l - 1] - (l - 1) * out[l - 2]) / l
