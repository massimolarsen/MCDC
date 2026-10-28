"""
Residual Monte Carlo for continuous-energy photons in an infinite medium (0D), with
MC/DC as the transport operator (writeups/photon/photon_rmc_0d.tex).

Per source photon the volume-integrated flux Phi(E) solves
    Sigma'_t Phi = delta(E - E0) + K' Phi,
where ' drops coherent scattering (it does not change energy, so in 0D it is a null
event) and K' = Klein-Nishina in-scatter + 2 Sigma_pp delta(E - m c^2); photoelectric
absorption emits only fluorescence lines below the energy window for Al.

Trial space: Phi~ = A0 delta(E - E0) + A1 delta(E - m c^2) + sum_g c_g 1_g(E) on
[E_min, E0], with A0 = 1 / Sigma'_t(E0) exact. Each iteration evaluates the residual
r = delta(E - E0) + K' Phi~ - Sigma'_t Phi~ pointwise, samples signed residual photons,
transports them with MC/DC unchanged (reflective box), tallies the correction's bin
averages and adds them to (c, A1). Correction passes at a fixed trial then average
the remaining correction.

    MCDC_LIB=<hdf5lib-electrons> python rmc0d.py --energy 1e6 --histories 2e4
"""

import argparse
import json
import math
import os
import sys
import time

import h5py
import numpy as np
from numba import njit

import mcdc
import mcdc.numba_types as type_
import mcdc.transport.particle_bank as particle_bank_module
import mcdc.transport.simulation as simulation_module
import mcdc.transport.tally as tally_module
from mcdc.constant import PARTICLE_PHOTON
from mcdc.main import prepare

ELECTRON_MASS = 510998.95  # eV, as MC/DC
LINE = 1.0e-7  # relative half-width of the line tally bins
BOX = 10.0  # cm, reflective cube
ELEMENT = "Al"
DENSITY = 0.060261  # atoms/b-cm (2.70 g/cm3)

# ======================================================================================
# Cross sections (MC/DC: sum of MT groups, linear-linear, upper value at repeated edges)
# ======================================================================================


def element_tables(element, library=None):
    library = library or os.environ["MCDC_LIB"]
    with h5py.File(os.path.join(library, f"{element}.h5"), "r") as f:
        grid = f["photon_reactions/xs_energy_grid"][()]
        out = {}
        for name in ("coherent_scattering", "incoherent_scattering", "photoelectric",
                     "pair_production"):
            xs = np.zeros_like(grid)
            for MT in [k for k in f[f"photon_reactions/{name}"] if k.startswith("MT")]:
                d = f[f"photon_reactions/{name}/{MT}/xs"]
                xs[d.attrs["offset"]:] += d[()]
            out[name] = xs
    return grid, out


@njit(cache=True)
def xs_at(E, grid, table):
    """MC/DC's interpolate_xs on the element grid (find_bin: grid[i] <= E < grid[i+1])."""
    i = np.searchsorted(grid, E, side="right") - 1
    i = min(max(i, 0), grid.shape[0] - 2)
    E0, E1 = grid[i], grid[i + 1]
    if E1 <= E0:
        return table[i + 1]
    return table[i] + (E - E0) / (E1 - E0) * (table[i + 1] - table[i])


@njit(cache=True)
def pair_xs_at(E, grid, table):
    if E < 2.0 * ELECTRON_MASS:
        return 0.0
    return xs_at(E, grid, table)


# ======================================================================================
# Klein-Nishina energy-transfer density of MC/DC's Kahn sampler
# ======================================================================================


@njit(cache=True)
def kn_norm(E_in):
    """C(kappa) = int_tau^1 (1/eps + eps - sin^2 theta(eps)) d eps."""
    kappa = E_in / ELECTRON_MASS
    tau = 1.0 / (1.0 + 2.0 * kappa)
    a = 1.0 / kappa
    L = math.log(1.0 / tau)
    sin2 = 2.0 * a * L - 2.0 * a * (1.0 - tau) - a * a * ((1.0 / tau - 1.0) - 2.0 * L + (1.0 - tau))
    return L + 0.5 * (1.0 - tau * tau) - sin2


@njit(cache=True)
def kn_density(E, E_in):
    """p(E | E_in) per unit outgoing energy (0 outside [E_in tau, E_in])."""
    kappa = E_in / ELECTRON_MASS
    eps = E / E_in
    if eps > 1.0 or eps < 1.0 / (1.0 + 2.0 * kappa):
        return 0.0
    mu = 1.0 - (1.0 / eps - 1.0) / kappa
    return (1.0 / eps + eps - (1.0 - mu * mu)) / kn_norm(E_in) / E_in


@njit(cache=True)
def E_in_max(E):
    """Largest incident energy that can Compton-scatter to E (inf if E >= m/2)."""
    if E >= 0.5 * ELECTRON_MASS:
        return np.inf
    return E / (1.0 - 2.0 * E / ELECTRON_MASS)


# 16-point Gauss-Legendre on [-1, 1]; 64 points for the shape-function integrals
GL_X, GL_W = np.polynomial.legendre.leggauss(16)
GL64_X, GL64_W = np.polynomial.legendre.leggauss(64)


@njit(cache=True)
def edge_of(E_line):
    """Compton edge (backscatter energy) of a line."""
    return E_line / (1.0 + 2.0 * E_line / ELECTRON_MASS)


@njit(cache=True)
def line_shape(E, E_line, grid, xs_inc, xs_removal):
    """Once-scattered continuum of a unit line: Sigma_inc(E_l) p(E | E_l) / Sigma'_t(E)."""
    return xs_at(E_line, grid, xs_inc) * kn_density(E, E_line) / xs_at(E, grid, xs_removal)


@njit(cache=True)
def _shape_in_scatter(E, E_line, a, b, grid, xs_inc, xs_removal):
    """int_a^b Sigma_inc(E') p(E | E') s_line(E') dE' (64-point Gauss-Legendre)."""
    if b <= a:
        return 0.0
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    s = 0.0
    for q in range(GL64_X.shape[0]):
        Ei = mid + half * GL64_X[q]
        s += GL64_W[q] * xs_at(Ei, grid, xs_inc) * kn_density(E, Ei) * line_shape(
            Ei, E_line, grid, xs_inc, xs_removal)
    return half * s


@njit(cache=True)
def in_scatter(E, edges, c, A0, E0, A1, grid, xs_inc, xs_removal, shape):
    """
    K' Phi~ at E: from the continuum bins (Gauss-Legendre per bin segment) and, without
    shape functions, both lines; with them (shape = 1), from the shape functions A0 s0,
    A1 s1 (the line-to-continuum terms cancel exactly against Sigma'_t A s and are left
    out of both sides).
    """
    total = 0.0
    hi_support = E_in_max(E)
    for g in range(c.shape[0]):
        if c[g] == 0.0:
            continue
        a = max(edges[g], E)
        b = min(edges[g + 1], hi_support)
        if b <= a:
            continue
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        s = 0.0
        for q in range(GL_X.shape[0]):
            Ei = mid + half * GL_X[q]
            s += GL_W[q] * xs_at(Ei, grid, xs_inc) * kn_density(E, Ei)
        total += c[g] * half * s
    if shape == 0:
        total += A0 * xs_at(E0, grid, xs_inc) * kn_density(E, E0)
        total += A1 * xs_at(ELECTRON_MASS, grid, xs_inc) * kn_density(E, ELECTRON_MASS)
    else:
        total += A0 * _shape_in_scatter(E, E0, max(E, edge_of(E0)), min(E0, hi_support),
                                        grid, xs_inc, xs_removal)
        total += A1 * _shape_in_scatter(E, ELECTRON_MASS, max(E, edge_of(ELECTRON_MASS)),
                                        min(ELECTRON_MASS, hi_support), grid, xs_inc,
                                        xs_removal)
    return total


@njit(cache=True)
def residual(E, edges, c, A0, E0, A1, grid, xs_inc, xs_removal, shape):
    """Continuum residual r(E) = K' Phi~ - Sigma'_t Phi~ (E in (E_min, E0), E != m)."""
    g = np.searchsorted(edges, E, side="right") - 1
    phi = c[g] if 0 <= g < c.shape[0] else 0.0
    return (in_scatter(E, edges, c, A0, E0, A1, grid, xs_inc, xs_removal, shape)
            - xs_at(E, grid, xs_removal) * phi)


def shape_bin_averages(edges, E_line, grid, xs_inc, xs_removal):
    """Bin averages of the unit line shape, split at the Compton edge and the line."""
    out = np.zeros(len(edges) - 1)
    x, w = np.polynomial.legendre.leggauss(64)
    lo, hi = edge_of(E_line), E_line
    for g in range(len(out)):
        a, b = max(edges[g], lo), min(edges[g + 1], hi)
        if b > a:
            Ei = 0.5 * (a + b) + 0.5 * (b - a) * x
            out[g] = 0.5 * (b - a) * sum(wi * line_shape(e, E_line, grid, xs_inc, xs_removal)
                                         for e, wi in zip(Ei, w)) / (edges[g + 1] - edges[g])
    return out


def line_residual(edges, c, A0, E0, A1, grid, xs_pp, xs_removal, xs_inc=None, shape=0):
    """Weight of the 511 keV delta: 2 int Sigma_pp Phi~ - Sigma'_t(m) A1."""
    rate = 2.0 * A0 * pair_xs_at(E0, grid, xs_pp)
    x, w = np.polynomial.legendre.leggauss(32)
    if shape:
        # Pair production from A0 s0 above threshold (s1 lies below it)
        a, b = max(edge_of(E0), 2.0 * ELECTRON_MASS), E0
        if b > a:
            x64, w64 = np.polynomial.legendre.leggauss(64)
            Ei = 0.5 * (a + b) + 0.5 * (b - a) * x64
            rate += 2.0 * A0 * 0.5 * (b - a) * sum(
                wi * pair_xs_at(e, grid, xs_pp) * line_shape(e, E0, grid, xs_inc, xs_removal)
                for e, wi in zip(Ei, w64))
    for g in range(len(c)):
        a, b = max(edges[g], 2.0 * ELECTRON_MASS), edges[g + 1]
        if b > a and c[g] != 0.0:
            Ei = 0.5 * (a + b) + 0.5 * (b - a) * x
            rate += 2.0 * c[g] * 0.5 * (b - a) * sum(
                wi * pair_xs_at(e, grid, xs_pp) for e, wi in zip(Ei, w))
    return rate - xs_at(ELECTRON_MASS, grid, xs_removal) * A1


# ======================================================================================
# Residual sampling (defensive proposal on a fine grid, exact pointwise weights)
# ======================================================================================


@njit(cache=True)
def sample_continuum(N, fine, mass, edges, c, A0, E0, A1, grid, xs_inc, xs_removal, seed,
                     out, shape):
    """
    N photons from the proposal p (piecewise constant on the fine grid, proportional to
    `mass`), weights r(E) / (N p(E)); out rows (E, w). Returns sum |w| and sum w.
    """
    np.random.seed(seed)
    cdf = np.cumsum(mass)
    total = cdf[-1]
    for i in range(N):
        k = np.searchsorted(cdf, np.random.random() * total, side="right")
        k = min(k, mass.shape[0] - 1)
        lo, hi = fine[k], fine[k + 1]
        E = lo + np.random.random() * (hi - lo)
        p = mass[k] / total / (hi - lo)
        out[i, 0] = E
        out[i, 1] = residual(E, edges, c, A0, E0, A1, grid, xs_inc, xs_removal, shape) / (N * p)


@njit(cache=True)
def _splitmix(z):
    z = (z + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def fill_bank(particles, n, seed, program):
    """Bank n photons (E, w) uniform in the box with isotropic directions."""
    np.random.seed(seed)
    container = np.zeros(1, type_.particle_data)
    particle = container[0]
    for i in range(n):
        particle["x"] = BOX * np.random.random()
        particle["y"] = BOX * np.random.random()
        particle["z"] = BOX * np.random.random()
        particle["t"] = 0.0
        mu = 2.0 * np.random.random() - 1.0
        phi = 2.0 * math.pi * np.random.random()
        s = math.sqrt(1.0 - mu * mu)
        particle["ux"] = s * math.cos(phi)
        particle["uy"] = s * math.sin(phi)
        particle["uz"] = mu
        particle["E"] = particles[i, 0]
        particle["w"] = particles[i, 1]
        particle["particle_type"] = PARTICLE_PHOTON
        particle["rng_seed"] = _splitmix(np.uint64(seed) * np.uint64(1000003) + np.uint64(i))
        particle_bank_module.bank_source_particle(container, program)


# ======================================================================================
# MC/DC model and transport
# ======================================================================================


def tally_edges(edges, E0):
    """Continuum edges plus the two narrow line bins (at 511 keV and E0)."""
    m = ELECTRON_MASS
    cuts = [e for e in edges[:-1] if not (m * (1 - LINE) <= e <= m * (1 + LINE))]
    full = sorted(set(cuts + [m * (1 - LINE), m * (1 + LINE), E0 * (1 - LINE), E0 * (1 + LINE)]))
    return np.array(full)


class Model:
    def __init__(self, E0, edges, capacity, smc_histories):
        material = mcdc.Material(element_composition={ELEMENT: DENSITY})
        s = [mcdc.Surface.PlaneX(x=0.0, boundary_condition="reflective"),
             mcdc.Surface.PlaneX(x=BOX, boundary_condition="reflective"),
             mcdc.Surface.PlaneY(y=0.0, boundary_condition="reflective"),
             mcdc.Surface.PlaneY(y=BOX, boundary_condition="reflective"),
             mcdc.Surface.PlaneZ(z=0.0, boundary_condition="reflective"),
             mcdc.Surface.PlaneZ(z=BOX, boundary_condition="reflective")]
        cell = mcdc.Cell(region=+s[0] & -s[1] & +s[2] & -s[3] & +s[4] & -s[5], fill=material)
        self.edges_tally = tally_edges(edges, E0)
        tally = mcdc.Tally(name="flux", scores=["flux"], particle_type="photon",
                           energy=self.edges_tally)
        source = mcdc.Source(x=[0.0, BOX], y=[0.0, BOX], z=[0.0, BOX], isotropic=True,
                             energy=E0, particle_type="photon")
        simulation = mcdc.Simulation("rmc0d")
        simulation.set_model([cell])
        simulation.set_sources([source])
        simulation.set_tallies([tally])
        simulation.settings.N_particle = max(capacity // 2, smc_histories)
        simulation.settings.N_batch = 1
        simulation.settings.use_source_bank = True
        simulation.settings.use_progress_bar = False
        simulation.settings.output_name = "results/rmc0d_tmp"
        self.tally = tally
        simulation.compile()
        self.container, self.data = prepare(simulation)
        self.program = self.container[0]

    def transport(self, particles, n, seed):
        """Sum over banked photons of the bin track lengths, and their history errors."""
        program, data = self.program, self.data
        particle_bank_module.set_bank_size(program["bank_source"], 0)
        fill_bank(particles, n, seed, program)
        program["settings"]["N_particle"] = n
        tally_module.closeout.reset_statistics(program, data)
        simulation_module.fixed_source_simulation(self.container, data)
        record = program["tallies"][self.tally.ID]
        N_bin = record["bin_length"]
        mean = data[record["bin_mean_offset"]: record["bin_mean_offset"] + N_bin].copy()
        sd = data[record["bin_sum_squared_deviations_offset"]:
                  record["bin_sum_squared_deviations_offset"] + N_bin].copy()
        return mean * n, sd * n


def split_tally(values, edges, edges_tally, E0):
    """Continuum bin integrals (line bins removed) and the 511 / E0 line integrals."""
    m = ELECTRON_MASS
    k511 = int(np.argmin(np.abs(edges_tally - m * (1 - LINE))))
    kE0 = int(np.argmin(np.abs(edges_tally - E0 * (1 - LINE))))
    centres = 0.5 * (edges_tally[:-1] + edges_tally[1:])
    cont = np.zeros(len(edges) - 1)
    for k, x in enumerate(centres):
        if k in (k511, kE0):
            continue
        g = np.searchsorted(edges, x, side="right") - 1
        if 0 <= g < len(cont):
            cont[g] += values[k]
    return cont, values[k511], values[kE0]


# ======================================================================================
# Driver
# ======================================================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--energy", type=float, default=1.0e6)
    parser.add_argument("--E-min", type=float, default=1.0e4)
    parser.add_argument("--bins", type=int, default=40)
    parser.add_argument("--histories", type=float, default=2.0e4)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--passes", type=int, default=16)
    parser.add_argument("--smc-histories", type=float, default=2.0e5)
    parser.add_argument("--smc-replicas", type=int, default=4)
    parser.add_argument("--name", default="results/rmc0d")
    parser.add_argument("--shapes", type=int, default=0,
                        help="1: add the once-scattered line shapes A0 s0 + A1 s1 to the trial")
    args, _ = parser.parse_known_args()
    E0, N = args.energy, int(args.histories)
    os.makedirs(os.path.dirname(args.name) or ".", exist_ok=True)

    grid, xs = element_tables(ELEMENT)
    xs = {k: DENSITY * v for k, v in xs.items()}  # macroscopic [1/cm]
    xs_inc = xs["incoherent_scattering"]
    xs_pp = xs["pair_production"]
    xs_removal = xs["incoherent_scattering"] + xs["photoelectric"] + xs["pair_production"]
    edges = np.geomspace(args.E_min, E0, args.bins + 1)
    # Keep 511 keV off a continuum edge (the line has its own trial unknown)
    A0 = 1.0 / xs_at(E0, grid, xs_removal)
    fine = np.geomspace(args.E_min, E0 * (1 - 1e-12), 4001)

    N_smc = int(args.smc_histories)
    model = Model(E0, edges, capacity=2 * max(N, N_smc) + 16, smc_histories=N_smc)
    particles = np.empty((2 * max(N, N_smc) + 16, 2))

    # Warm-up (compilation) of sampling and transport
    c = np.zeros(args.bins)
    A1 = 0.0
    mass = np.ones(len(fine) - 1)
    shape = args.shapes
    s0_avg = shape * shape_bin_averages(edges, E0, grid, xs_inc, xs_removal)
    s1_avg = shape * shape_bin_averages(edges, ELECTRON_MASS, grid, xs_inc, xs_removal)
    sample_continuum(10, fine, mass, edges, c, A0, E0, A1, grid, xs_inc, xs_removal, 1, particles,
                     shape)
    model.transport(particles, 10, 1)

    def residual_masses(c, A1):
        mids = np.sqrt(fine[:-1] * fine[1:])
        r = np.array([residual(E, edges, c, A0, E0, A1, grid, xs_inc, xs_removal, shape)
                      for E in mids])
        r1 = line_residual(edges, c, A0, E0, A1, grid, xs_pp, xs_removal, xs_inc, shape)
        return np.abs(r) * np.diff(fine), r1

    def correction(c, A1, seed):
        """One RMC transport of the current residual: (eps_c per unit E, eps_A1, eps_A0)."""
        t = time.perf_counter()
        r_abs, r1 = residual_masses(c, A1)
        cont_mass = r_abs.sum()
        # 10% defensive mixture in lethargy keeps every fine cell in the support
        lethargy = np.diff(np.log(fine))
        mass = 0.9 * r_abs / cont_mass + 0.1 * lethargy / lethargy.sum()
        N_line = int(round(N * abs(r1) / (abs(r1) + cont_mass)))
        N_line = min(max(N_line, 1 if r1 != 0.0 else 0), N - 1)
        N_cont = N - N_line
        sample_continuum(N_cont, fine, mass, edges, c, A0, E0, A1, grid, xs_inc, xs_removal,
                         seed, particles, shape)
        particles[N_cont:N, 0] = ELECTRON_MASS
        particles[N_cont:N, 1] = r1 / max(N_line, 1)
        t_sample = time.perf_counter() - t
        t = time.perf_counter()
        values, _ = model.transport(particles, N, seed)
        t_transport = time.perf_counter() - t
        cont, line, lineE0 = split_tally(values, edges, model.edges_tally, E0)
        return cont / np.diff(edges), line, lineE0, cont_mass + abs(r1), t_sample, t_transport

    history = []
    t_total = 0.0
    for n in range(args.iterations):
        eps, eps1, eps0, rmass, ts, tt = correction(c, A1, 100 + n)
        t_total += ts + tt
        c = c + eps - eps1 * s1_avg
        A1 = A1 + eps1
        norm = np.sum(np.abs(eps) * np.diff(edges)) + abs(eps1)
        size = np.sum(np.abs(c) * np.diff(edges)) + abs(A1)
        history.append(dict(iteration=n, residual_mass=rmass, eps_L1=norm, rel=norm / size,
                            eps_A0=eps0, t_sample=ts, t_transport=tt))
        print(f"iter {n}: ||r||_1 = {rmass:.3e}  ||eps||_1/||phi||_1 = {norm / size:.3e}  "
              f"A1 = {A1:.4e}  (sample {ts:.2f}s, transport {tt:.2f}s)", flush=True)

    passes, passes1 = [], []
    for k in range(args.passes):
        eps, eps1, eps0, rmass, ts, tt = correction(c, A1, 10000 + k)
        t_total += ts + tt
        passes.append(eps - eps1 * s1_avg)
        passes1.append(eps1)
    passes = np.array(passes)
    rmc = c + passes.mean(axis=0)
    rmc_sd = passes.std(axis=0, ddof=1) / math.sqrt(len(passes))
    rmc_A1 = A1 + np.mean(passes1)
    rmc_A1_sd = np.std(passes1, ddof=1) / math.sqrt(len(passes1))
    # Bin averages of the full trial (the shape functions included), per pass
    passes = passes + (np.array(passes1)[:, None] * s1_avg)
    rmc = c + A0 * s0_avg + A1 * s1_avg + passes.mean(axis=0)
    rmc_sd = passes.std(axis=0, ddof=1) / math.sqrt(len(passes))
    print(f"RMC total time {t_total:.1f}s; A1 = {rmc_A1:.5e} +- {rmc_A1_sd:.1e}", flush=True)

    # SMC: analog source photons, same compiled program
    smc_runs, smc_var, t_smc = [], [], 0.0
    for k in range(args.smc_replicas):
        particles[:N_smc, 0] = E0
        particles[:N_smc, 1] = 1.0 / N_smc
        t = time.perf_counter()
        values, errors = model.transport(particles, N_smc, 50000 + k)
        t_smc += time.perf_counter() - t
        cont, line, lineE0 = split_tally(values, edges, model.edges_tally, E0)
        smc_runs.append(np.concatenate([cont / np.diff(edges), [line, lineE0]]))
        # History standard errors (independent analog histories); the two halves of
        #   the continuum bin split by the 511 keV line are added in quadrature
        v_cont, v_line, v_E0 = split_tally(errors**2, edges, model.edges_tally, E0)
        smc_var.append(np.concatenate([v_cont / np.diff(edges) ** 2, [v_line, v_E0]]))
    smc_runs = np.array(smc_runs)
    smc = smc_runs.mean(axis=0)
    smc_sd = np.sqrt(np.sum(smc_var, axis=0)) / len(smc_runs)
    smc_replica_sd = smc_runs.std(axis=0, ddof=1) / math.sqrt(len(smc_runs))

    # Error metric over the populated bins (flux >= 1e-3 of the peak)
    ok = (smc[:-2] >= 1.0e-3 * smc[:-2].max()) & (rmc_sd > 0)
    z = (rmc - smc[:-2]) / np.hypot(rmc_sd, smc_sd[:-2])
    rel_rmc = np.sqrt(np.mean((rmc_sd[ok] / rmc[ok]) ** 2))
    rel_smc = np.sqrt(np.mean((smc_sd[:-2][ok] / smc[:-2][ok]) ** 2))
    fom_rmc = 1.0 / (rel_rmc**2 * t_total)
    fom_smc = 1.0 / (rel_smc**2 * t_smc)
    print(f"SMC time {t_smc:.1f}s; A1 SMC = {smc[-2]:.5e} +- {smc_sd[-2]:.1e}; "
          f"A0 exact {A0:.5e}, SMC {smc[-1]:.5e} +- {smc_sd[-1]:.1e}")
    print(f"z: max |z| {np.max(np.abs(z[ok])):.2f}, rms {np.sqrt(np.mean(z[ok] ** 2)):.2f} over {ok.sum()} bins; "
          f"SMC replica/history sd (median) {np.median(smc_replica_sd[:-2][ok] / smc_sd[:-2][ok]):.2f}")
    print(f"rms relative error: RMC {rel_rmc:.2e} ({t_total:.1f}s), SMC {rel_smc:.2e} ({t_smc:.1f}s); "
          f"FOM RMC/SMC = {fom_rmc / fom_smc:.1f}")
    with open(f"{args.name}.json", "w") as f:
        json.dump(dict(args=vars(args), edges=edges.tolist(), history=history,
                       rmc=rmc.tolist(), rmc_sd=rmc_sd.tolist(), A1=rmc_A1, A1_sd=rmc_A1_sd,
                       A0=A0, smc=smc.tolist(), smc_sd=smc_sd.tolist(), z=z.tolist(), metric_bins=ok.tolist(),
                       t_rmc=t_total, t_smc=t_smc, rel_rmc=rel_rmc, rel_smc=rel_smc,
                       fom_ratio=fom_rmc / fom_smc), f, indent=1, default=float)


if __name__ == "__main__":
    main()
