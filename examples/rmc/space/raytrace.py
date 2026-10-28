"""
Exact ray tracing through the CubeSat boxes, and randomized quasi-Monte Carlo (RQMC)
averages over a sensitive volume and all directions (writeups/photon/photon_gate.tex).

The model's boxes are disjoint, axis-aligned and inside the convex outer cube, so the
path length of a ray in each box is a slab intersection; no cell search is needed.
"""

import math
import os

import h5py
import numpy as np
from numba import njit
from scipy.stats import qmc

from model import COMPONENTS, OUTER, OUTER_AREA, component, volume

BOXES = np.array([bounds for _, _, bounds in COMPONENTS], dtype=np.float64)
MATERIAL_NAMES = sorted({fill for _, fill, _ in COMPONENTS})
BOX_MATERIAL = np.array([MATERIAL_NAMES.index(fill) for _, fill, _ in COMPONENTS])


@njit(cache=True)
def _slab(x, u, lo, hi):
    """Entry and exit distances t0 <= t1 of the ray x + t u, t >= 0, in [lo, hi]."""
    t0 = -np.inf
    t1 = np.inf
    for a in range(3):
        if u[a] == 0.0:
            if x[a] < lo[a] or x[a] > hi[a]:
                return 1.0, 0.0
        else:
            ta = (lo[a] - x[a]) / u[a]
            tb = (hi[a] - x[a]) / u[a]
            if ta > tb:
                ta, tb = tb, ta
            t0 = max(t0, ta)
            t1 = min(t1, tb)
    return max(t0, 0.0), t1


@njit(cache=True)
def segments(x, u, boxes, entry, chord):
    """entry[b], chord[b]: distance to and path length in box b along x + t u, t >= 0."""
    lo = np.empty(3)
    hi = np.empty(3)
    for b in range(boxes.shape[0]):
        for a in range(3):
            lo[a] = boxes[b, 2 * a]
            hi[a] = boxes[b, 2 * a + 1]
        t0, t1 = _slab(x, u, lo, hi)
        entry[b] = t0
        chord[b] = max(t1 - t0, 0.0)


@njit(cache=True)
def _uniform_direction(s1, s2):
    mu = 2.0 * s1 - 1.0
    phi = 2.0 * math.pi * s2
    r = math.sqrt(max(1.0 - mu * mu, 0.0))
    return np.array([r * math.cos(phi), r * math.sin(phi), mu])


@njit(cache=True)
def _mean_transmission(points, lo, hi, boxes, sigma_box):
    """Mean of exp(-tau) over points (x in [lo, hi], Omega on the sphere)."""
    entry = np.empty(boxes.shape[0])
    chord = np.empty(boxes.shape[0])
    total = 0.0
    x = np.empty(3)
    for n in range(points.shape[0]):
        for a in range(3):
            x[a] = lo[a] + points[n, a] * (hi[a] - lo[a])
        u = _uniform_direction(points[n, 3], points[n, 4])
        segments(x, u, boxes, entry, chord)
        tau = 0.0
        for b in range(boxes.shape[0]):
            tau += sigma_box[b] * chord[b]
        total += math.exp(-tau)
    return total / points.shape[0]


def rqmc(function, N_power, R, seed):
    """Mean and standard error of R independently scrambled Sobol estimates."""
    estimates = []
    for r in range(R):
        points = qmc.Sobol(5, scramble=True, seed=seed + r).random_base2(N_power)
        estimates.append(function(points))
    estimates = np.array(estimates)
    return estimates.mean(axis=0), estimates.std(axis=0, ddof=1) / math.sqrt(R)


def sv_bounds(name):
    bounds = np.array(component(name)[2])
    return bounds[0::2].copy(), bounds[1::2].copy()


def uncollided_tally(name, sigma_material, N_power=14, R=16, seed=1):
    """
    Uncollided track-length tally int_V phi dV per source particle in component `name`
    for a uniform isotropic incident flux 1/(pi A) on the outer cube:
    (4 V / A) E[exp(-tau)], with sigma_material[m] the total macroscopic xs [1/cm].
    """
    lo, hi = sv_bounds(name)
    sigma_box = np.asarray(sigma_material)[BOX_MATERIAL]
    mean, error = rqmc(lambda p: _mean_transmission(p, lo, hi, BOXES, sigma_box),
                       N_power, R, seed)
    scale = 4.0 * volume(component(name)[2]) / OUTER_AREA
    return scale * mean, scale * error


# ======================================================================================
# Photon data (MC/DC's linear-linear interpolation, upper value at repeated edges)
# ======================================================================================


PHOTON_REACTIONS = ("coherent_scattering", "incoherent_scattering", "photoelectric",
                    "pair_production")


def photon_total_xs(element, E, library=None, reactions=PHOTON_REACTIONS):
    """
    Microscopic photon xs [b] of an element at energies E [eV], summed over
    `reactions` as MC/DC sums them (all four: the total).
    """
    library = library or os.environ["MCDC_LIB"]
    with h5py.File(os.path.join(library, f"{element}.h5"), "r") as f:
        grid = f["photon_reactions/xs_energy_grid"][()]
        total = np.zeros_like(grid)
        for name in reactions:
            for MT in [k for k in f[f"photon_reactions/{name}"] if k.startswith("MT")]:
                xs = f[f"photon_reactions/{name}/{MT}/xs"]
                total[xs.attrs["offset"]:] += xs[()]
    E = np.atleast_1d(E)
    idx = np.clip(np.searchsorted(grid, E, side="right") - 1, 0, len(grid) - 2)
    E0, E1 = grid[idx], grid[idx + 1]
    x0, x1 = total[idx], total[idx + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(E1 <= E0, x1, x0 + (E - E0) / (E1 - E0) * (x1 - x0))
    return value


def photon_sigma_materials(E, library=None, reactions=PHOTON_REACTIONS):
    """
    Macroscopic photon xs [1/cm] of each material in MATERIAL_NAMES, summed over
    `reactions`, at the energies E: shape (N_material,) for a scalar E, else
    (N_material, len(E)).
    """
    from model import ELEMENTS

    E_array = np.atleast_1d(np.asarray(E, dtype=float))
    table = np.array([sum(density * photon_total_xs(e, E_array, library, reactions)
                          for e, density in ELEMENTS[m].items())
                      for m in MATERIAL_NAMES])
    return table[:, 0] if np.ndim(E) == 0 else table


# ======================================================================================
# Once-collided photon flux (writeups/photon/photon_gate.tex, Sec. "Once-collided")
# ======================================================================================

ELECTRON_MASS = 510998.95  # eV, as MC/DC


def klein_nishina_inverse(E0, N=200001):
    """
    Tables (u, eps) inverting the CDF of MC/DC's Klein-Nishina sampler in
    eps = E'/E0 on [1 / (1 + 2 kappa), 1]: density proportional to
    1/eps + eps - sin^2(theta), mu = 1 - (1/eps - 1)/kappa.
    """
    kappa = E0 / ELECTRON_MASS
    eps = np.linspace(1.0 / (1.0 + 2.0 * kappa), 1.0, N)
    mu = 1.0 - (1.0 / eps - 1.0) / kappa
    density = 1.0 / eps + eps - (1.0 - mu * mu)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(eps))])
    return cdf / cdf[-1], eps


@njit(cache=True)
def _rotate(u, mu, phi):
    """Direction at polar cosine mu and azimuth phi about the unit vector u."""
    if abs(u[0]) < 0.9:
        p = np.array([1.0, 0.0, 0.0])
    else:
        p = np.array([0.0, 1.0, 0.0])
    a = np.cross(u, p)
    a /= math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
    b = np.cross(u, a)
    s = math.sqrt(max(1.0 - mu * mu, 0.0))
    return mu * u + s * (math.cos(phi) * a + math.sin(phi) * b)


@njit(cache=True)
def _tau(x, u, boxes, box_material, sigma, entry, chord, s_max):
    """Optical depth along x + t u for t in [0, s_max], sigma[m] per material."""
    segments(x, u, boxes, entry, chord)
    tau = 0.0
    for b in range(boxes.shape[0]):
        length = min(entry[b] + chord[b], s_max) - entry[b]
        if chord[b] > 0.0 and length > 0.0:
            tau += sigma[box_material[b]] * length
    return tau


@njit(cache=True)
def _interp_log(E, grid, values):
    """values (N_material, N_grid) linearly interpolated in log E: (N_material,)."""
    t = (math.log(E) - math.log(grid[0])) / (math.log(grid[-1]) - math.log(grid[0]))
    t *= grid.shape[0] - 1
    i = min(max(int(t), 0), grid.shape[0] - 2)
    f = t - i
    return (1.0 - f) * values[:, i] + f * values[:, i + 1]


@njit(cache=True)
def _once_collided(points, lo, hi, boxes, box_material, E0, sigma_t0, sigma_inc,
                   sigma_pair, sigma_coh, grid, sigma_table, kn_cdf, kn_eps, edges, out):
    """
    Sum over points of the once-collided estimator per energy bin (edges), before the
    (4 pi V / pi A) scale: see photon_gate.tex. Dimensions: x (0-2), Omega (3-4),
    collision distance along the backward ray within material (5), incident
    direction (6-7).
    """
    N_box = boxes.shape[0]
    entry = np.empty(N_box)
    chord = np.empty(N_box)
    entry2 = np.empty(N_box)
    chord2 = np.empty(N_box)
    x = np.empty(3)
    kappa = E0 / ELECTRON_MASS
    sigma_511 = _interp_log(ELECTRON_MASS, grid, sigma_table)
    for n in range(points.shape[0]):
        for a in range(3):
            x[a] = lo[a] + points[n, a] * (hi[a] - lo[a])
        omega = _uniform_direction(points[n, 3], points[n, 4])
        back = -omega
        segments(x, back, boxes, entry, chord)
        # Collision point uniform over the material length of the backward ray
        L = 0.0
        for b in range(N_box):
            L += chord[b]
        if L == 0.0:
            continue
        target = points[n, 5] * L
        s = 0.0
        m = -1
        for b in range(N_box):
            if chord[b] > 0.0:
                if target <= chord[b]:
                    s = entry[b] + target
                    m = box_material[b]
                    break
                target -= chord[b]
        if m < 0:
            continue
        x1 = x + s * back

        # Incoherent: incident direction Omega' from the Klein-Nishina cosine about
        # Omega (Omega' . Omega = mu), so E = E0 eps; the photon arrived along Omega'
        eps = np.interp(points[n, 6], kn_cdf, kn_eps)
        mu = 1.0 - (1.0 / eps - 1.0) / kappa
        mu = min(max(mu, -1.0), 1.0)
        omega_in = _rotate(omega, mu, 2.0 * math.pi * points[n, 7])
        psi0 = math.exp(-_tau(x1, -omega_in, boxes, box_material, sigma_t0,
                              entry2, chord2, np.inf))
        E = E0 * eps
        sigma_E = _interp_log(E, grid, sigma_table)
        value = L * sigma_inc[m] * psi0 * math.exp(
            -_tau(x, back, boxes, box_material, sigma_E, entry2, chord2, s))
        k = np.searchsorted(edges, E) - 1
        if 0 <= k < out.shape[0]:
            out[k] += value

        # Pair production: two isotropic 511 keV photons, phi0 = 4 pi E[psi0]
        omega_iso = _uniform_direction(points[n, 6], points[n, 7])
        psi0 = math.exp(-_tau(x1, -omega_iso, boxes, box_material, sigma_t0,
                              entry2, chord2, np.inf))
        value = L * 2.0 * sigma_pair[m] * psi0 * math.exp(
            -_tau(x, back, boxes, box_material, sigma_511, entry2, chord2, s))
        k = np.searchsorted(edges, ELECTRON_MASS) - 1
        if 0 <= k < out.shape[0]:
            out[k] += value

        # Coherent: forward at E0 (MC/DC's capped rejection falls back to mu = 1)
        psi0 = math.exp(-_tau(x1, back, boxes, box_material, sigma_t0,
                              entry2, chord2, np.inf))
        value = L * sigma_coh[m] * psi0 * math.exp(
            -_tau(x, back, boxes, box_material, sigma_t0, entry2, chord2, s))
        k = np.searchsorted(edges, E0) - 1
        if 0 <= k < out.shape[0]:
            out[k] += value


def once_collided_tally(name, E0, edges, N_power=14, R=16, seed=7, library=None):
    """
    Once-collided track-length tally int_V phi_1 dV per source particle in component
    `name`, binned in `edges`, for a monoenergetic E0 uniform isotropic incident flux.
    Returns (mean, standard error) per bin over R scrambles.
    """
    lo, hi = sv_bounds(name)
    grid = np.geomspace(1.0e3, 1.2 * E0, 4000)
    sigma_table = photon_sigma_materials(grid, library)
    sigma_t0 = photon_sigma_materials(E0, library)
    sigma_inc = photon_sigma_materials(E0, library, ("incoherent_scattering",))
    sigma_pair = photon_sigma_materials(E0, library, ("pair_production",))
    sigma_coh = photon_sigma_materials(E0, library, ("coherent_scattering",))
    kn_cdf, kn_eps = klein_nishina_inverse(E0)
    scale = 4.0 * volume(component(name)[2]) / OUTER_AREA  # 4 pi V psi_b

    def estimate(points):
        out = np.zeros(len(edges) - 1)
        _once_collided(points, lo, hi, BOXES, BOX_MATERIAL, E0, sigma_t0, sigma_inc,
                       sigma_pair, sigma_coh, grid, sigma_table, kn_cdf, kn_eps,
                       np.asarray(edges, dtype=float), out)
        return scale * out / points.shape[0]

    estimates = []
    for r in range(R):
        points = qmc.Sobol(8, scramble=True, seed=seed + r).random_base2(N_power)
        estimates.append(estimate(points))
    estimates = np.array(estimates)
    return estimates.mean(axis=0), estimates.std(axis=0, ddof=1) / math.sqrt(R)


# ======================================================================================
# Straight-ahead CSDA proton trial (writeups/proton/proton_gate.tex, Sec. "Trial")
# ======================================================================================

PROTON_CUTOFF = 2.5e5  # eV, MC/DC's PROTON_CUTOFF_ENERGY
AVOGADRO_MCDC = 6.022e23  # as in condensed_interactions.calculate_total_stopping_power
PROTON_REACTIONS = ("elastic_scattering", "inelastic_scattering", "capture")


def _proton_nuclide_xs(path, reactions):
    """(grid [eV], micro xs [b], awr) of a proton nuclide summed over `reactions`."""
    with h5py.File(path, "r") as f:
        awr = float(f["atomic_weight_ratio"][()])
        if "proton_reactions" not in f:
            # Stopping power only (e.g. H-1): MC/DC zeroes the nuclear xs
            return np.array([0.0, 1.0e12]), np.zeros(2), awr
        grid = f["proton_reactions/xs_energy_grid"][()] * 1.0e6
        xs = np.zeros_like(grid)
        for name in reactions:
            for MT in [k for k in f[f"proton_reactions/{name}"] if k.startswith("MT")]:
                data = f[f"proton_reactions/{name}/{MT}/xs"]
                xs[data.attrs["offset"]:] += data[()]
        awr = float(f["atomic_weight_ratio"][()])
    return grid, xs, awr


def proton_tables(E_max, library=None, N=6000):
    """
    Per material (MATERIAL_NAMES order) on a log grid E [eV] from the cutoff to E_max:
    residual range R(E) = int dE / (rho S) [cm] and the removal integrals
    G_x(E) = int Sigma_x / (rho S) dE for x = total nuclear and non-elastic. rho is
    MC/DC's nuclide-density sum (awr / 6.022e23) and S/rho the material table that
    Material.add_stopping_power loads (linear in MeV, clamped).
    """
    from model import NUCLIDES

    library = library or os.environ["MCDC_LIB"]
    E = np.geomspace(PROTON_CUTOFF, E_max, N)
    R = np.zeros((len(MATERIAL_NAMES), N))
    G_total = np.zeros_like(R)
    G_nonelastic = np.zeros_like(R)
    rho = np.zeros(len(MATERIAL_NAMES))
    for m, name in enumerate(MATERIAL_NAMES):
        with h5py.File(os.path.join(library, f"stopping_{name}.h5"), "r") as f:
            table_E = f["stopping_power/energy"][()]
            table_S = f["stopping_power/total_stopping_power"][()]
        S = np.interp(E / 1.0e6, table_E, table_S) * 1.0e6  # eV cm^2/g
        sigma_total = np.zeros(N)
        sigma_nonelastic = np.zeros(N)
        for nuclide, density in NUCLIDES[name].items():
            path = os.path.join(library, f"{nuclide}-0.0K.h5")
            grid, xs, awr = _proton_nuclide_xs(path, PROTON_REACTIONS)
            _, xs_ne, _ = _proton_nuclide_xs(path, ("inelastic_scattering", "capture"))
            rho[m] += density * 1.0e24 * awr / AVOGADRO_MCDC
            sigma_total += density * np.interp(E, grid, xs)
            sigma_nonelastic += density * np.interp(E, grid, xs_ne)
        loss = rho[m] * S  # eV/cm
        dE = np.diff(E)
        R[m, 1:] = np.cumsum(0.5 * (1.0 / loss[1:] + 1.0 / loss[:-1]) * dE)
        g = sigma_total / loss
        G_total[m, 1:] = np.cumsum(0.5 * (g[1:] + g[:-1]) * dE)
        g = sigma_nonelastic / loss
        G_nonelastic[m, 1:] = np.cumsum(0.5 * (g[1:] + g[:-1]) * dE)
    return E, R, G_total, G_nonelastic, rho


@njit(cache=True)
def _csda(points, lo, hi, boxes, box_material, E0, E, R, G_total, G_nonelastic,
          edges, out):
    """
    Sum over points of the straight-ahead CSDA trial per energy bin, for removal
    by the total nuclear xs (out[0]), the non-elastic xs (out[1]) and none (out[2]).
    """
    N_box = boxes.shape[0]
    entry = np.empty(N_box)
    chord = np.empty(N_box)
    x = np.empty(3)
    for n in range(points.shape[0]):
        for a in range(3):
            x[a] = lo[a] + points[n, a] * (hi[a] - lo[a])
        omega = _uniform_direction(points[n, 3], points[n, 4])
        segments(x, -omega, boxes, entry, chord)
        # Forward from the boundary: boxes in decreasing distance behind x
        order = np.argsort(-entry)
        energy = E0
        removal_total = 0.0
        removal_nonelastic = 0.0
        alive = True
        for i in range(N_box):
            b = order[i]
            if chord[b] <= 0.0:
                continue
            m = box_material[b]
            r_in = np.interp(energy, E, R[m])
            r_out = r_in - chord[b]
            if r_out <= 0.0:
                alive = False
                break
            energy_out = np.interp(r_out, R[m], E)
            removal_total += (np.interp(energy, E, G_total[m])
                              - np.interp(energy_out, E, G_total[m]))
            removal_nonelastic += (np.interp(energy, E, G_nonelastic[m])
                                   - np.interp(energy_out, E, G_nonelastic[m]))
            energy = energy_out
        if not alive:
            continue
        k = np.searchsorted(edges, energy) - 1
        if 0 <= k < out.shape[1]:
            out[0, k] += math.exp(-removal_total)
            out[1, k] += math.exp(-removal_nonelastic)
            out[2, k] += 1.0


def csda_tally(name, E0, edges, tables, N_power=14, R_scramble=16, seed=11):
    """
    Straight-ahead CSDA track-length tally int_V phi dV per source proton in component
    `name`, binned in `edges`; rows: total-nuclear removal, non-elastic removal, none.
    Returns (mean, standard error) over R_scramble scrambles.
    """
    E, R, G_total, G_nonelastic, _ = tables
    lo, hi = sv_bounds(name)
    scale = 4.0 * volume(component(name)[2]) / OUTER_AREA
    estimates = []
    for r in range(R_scramble):
        points = qmc.Sobol(5, scramble=True, seed=seed + r).random_base2(N_power)
        out = np.zeros((3, len(edges) - 1))
        _csda(points, lo, hi, BOXES, BOX_MATERIAL, E0, E, R, G_total, G_nonelastic,
              np.asarray(edges, dtype=float), out)
        estimates.append(scale * out / points.shape[0])
    estimates = np.array(estimates)
    return estimates.mean(axis=0), estimates.std(axis=0, ddof=1) / math.sqrt(R_scramble)
