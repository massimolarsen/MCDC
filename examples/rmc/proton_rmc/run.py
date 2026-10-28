"""
0D continuous-energy proton RMC on MC/DC's condensed-history chain
(writeups/proton/proton_rmc_0d.tex).

    python run.py --iterations 12 --residuals 2e4 --smc 2e4 --replicas 8 --name results/si_100MeV

One MC/DC program (Si-28, nuclear reactions removed from a copy of the TENDL file,
point isotropic source in a 2 m vacuum box so no step meets a surface) transports
banked particles: SMC (mono E0 source particles) and the RMC residual particles.
Each RMC iteration: residual r = q_c + P chi~ - chi~ of the piecewise-constant trial
phi~ (chi~ = phi~ / d), signed particles r/p, MC/DC transport, eps~_g = T_g / dE_g,
phi~ += eps~. Replicas are independent runs from phi~ = 0.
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

HERE = os.path.dirname(os.path.abspath(__file__))
_trapz = getattr(np, "trapezoid", None) or np.trapz
sys.path.insert(0, HERE)

import mcdc  # noqa: E402
import mcdc.numba_types as type_  # noqa: E402
import mcdc.transport.particle_bank as particle_bank_module  # noqa: E402
import mcdc.transport.simulation as simulation_module  # noqa: E402
import mcdc.transport.tally as tally_module  # noqa: E402
from mcdc.constant import PARTICLE_PROTON  # noqa: E402
from mcdc.main import prepare  # noqa: E402
from chain import (BASIS_CSDA, BASIS_FLAT, E_CUT, GL_W, GL_X, Medium,  # noqa: E402
                   basis_value, fine_nodes, residual_on, sample, step, sweep)

SOURCE_LIB = "/Users/massimolarsen/Documents/Repos/MCDC/hdf5libProton"
NUCLIDE = "Si28"
ATOM_DENSITY = 0.05  # atoms/b-cm
HALF_WIDTH = 100.0  # cm; the 100 MeV CSDA range in Si is about 3.4 cm


def prepare_library(lib):
    """Copy of the nuclide file without proton_reactions (MC/DC zeroes nuclear xs)."""
    os.makedirs(lib, exist_ok=True)
    path = os.path.join(lib, f"{NUCLIDE}-0.0K.h5")
    if not os.path.exists(path):
        with h5py.File(os.path.join(SOURCE_LIB, f"{NUCLIDE}-0.0K.h5"), "r") as src, \
                h5py.File(path, "w") as dst:
            for key in src:
                if key != "proton_reactions":
                    src.copy(key, dst)
    return path


@njit(cache=True)
def _splitmix(z):
    mask = np.uint64(0xFFFFFFFFFFFFFFFF)
    z = (z + np.uint64(0x9E3779B97F4A7C15)) & mask
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & mask
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & mask
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def fill_bank(E, w, n, seed, program):
    """Bank n protons at the origin, isotropic, with energies E and weights w."""
    np.random.seed(seed)
    container = np.zeros(1, type_.particle_data)
    particle = container[0]
    for i in range(n):
        mu = 2.0 * np.random.random() - 1.0
        phi = 2.0 * math.pi * np.random.random()
        sin = math.sqrt(1.0 - mu * mu)
        particle["x"] = 0.0
        particle["y"] = 0.0
        particle["z"] = 0.0
        particle["t"] = 0.0
        particle["ux"] = sin * math.cos(phi)
        particle["uy"] = sin * math.sin(phi)
        particle["uz"] = mu
        particle["E"] = E[i]
        particle["w"] = w[i]
        particle["particle_type"] = PARTICLE_PROTON
        particle["rng_seed"] = _splitmix(np.uint64(seed) * np.uint64(1000003) + np.uint64(i))
        particle_bank_module.bank_source_particle(container, program)


class Transport:
    """One compiled MC/DC program; transports a bank and returns the energy tally."""

    def __init__(self, E0, fel, tally_edges, capacity):
        material = mcdc.Material(nuclide_composition={NUCLIDE: ATOM_DENSITY},
                                 temperature=0.0)
        planes = [mcdc.Surface.PlaneX(x=-HALF_WIDTH, boundary_condition="vacuum"),
                  mcdc.Surface.PlaneX(x=HALF_WIDTH, boundary_condition="vacuum"),
                  mcdc.Surface.PlaneY(y=-HALF_WIDTH, boundary_condition="vacuum"),
                  mcdc.Surface.PlaneY(y=HALF_WIDTH, boundary_condition="vacuum"),
                  mcdc.Surface.PlaneZ(z=-HALF_WIDTH, boundary_condition="vacuum"),
                  mcdc.Surface.PlaneZ(z=HALF_WIDTH, boundary_condition="vacuum")]
        region = +planes[0] & -planes[1] & +planes[2] & -planes[3] & +planes[4] & -planes[5]
        cell = mcdc.Cell(region=region, fill=material)
        source = mcdc.Source(x=0.0, y=0.0, z=0.0, isotropic=True, energy=E0,
                             particle_type="proton")
        self.tally = mcdc.Tally(name="flux", cell=cell, scores=["flux"],
                                particle_type="proton", energy=tally_edges)
        simulation = mcdc.Simulation("proton_rmc")
        simulation.set_model([cell])
        simulation.set_sources([source])
        simulation.set_tallies([self.tally])
        simulation.settings.N_particle = capacity // 2
        simulation.settings.N_batch = 1
        simulation.settings.use_source_bank = True
        simulation.settings.use_progress_bar = False
        simulation.settings.active_bank_buffer = 100
        simulation.settings.output_name = os.path.join(HERE, "results", "proton_rmc_tmp")
        simulation.settings.condensed_interactions(max_fractional_energy_loss=fel)
        simulation.compile()
        self.container, self.data = prepare(simulation)
        self.program = self.container[0]

    def run(self, E, w, seed):
        """Tally per banked particle times n/N... returned as the mean and history sd."""
        program, data = self.program, self.data
        n = E.shape[0]
        particle_bank_module.set_bank_size(program["bank_source"], 0)
        fill_bank(E, w, n, seed, program)
        program["settings"]["N_particle"] = n
        tally_module.closeout.reset_statistics(program, data)
        simulation_module.fixed_source_simulation(self.container, data)
        record = program["tallies"][self.tally.ID]
        size = record["bin_length"]
        shape = self.tally.bin_shape
        mean = data[record["bin_mean_offset"]: record["bin_mean_offset"] + size]
        sdev = data[record["bin_sum_squared_deviations_offset"]:
                    record["bin_sum_squared_deviations_offset"] + size]
        axes = tuple(a for a in range(len(shape)) if a != 2)
        return (mean.reshape(shape).sum(axis=axes).copy(),
                np.sqrt((sdev.reshape(shape) ** 2).sum(axis=axes)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--E0", type=float, default=1.0e8)
    parser.add_argument("--fel", type=float, default=0.01)
    parser.add_argument("--bins", type=int, default=60)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--residuals", type=float, default=2.0e4)
    parser.add_argument("--smc", type=float, default=2.0e4)
    parser.add_argument("--replicas", type=int, default=8)
    parser.add_argument("--defensive", type=float, default=0.1)
    parser.add_argument("--basis", choices=("flat", "csda"), default="flat")
    parser.add_argument("--source", choices=("mono", "flat"), default="mono")
    parser.add_argument("--source-low", type=float, default=2.0e7)
    parser.add_argument("--average-from", type=int, default=3)
    parser.add_argument("--name", default="results/si_100MeV")
    args, _ = parser.parse_known_args()
    E0, fel = args.E0, args.fel
    N_r, N_smc = int(args.residuals), int(args.smc)

    lib = os.path.join(HERE, "data")
    path = prepare_library(lib)
    os.environ["MCDC_LIB"] = lib
    medium = Medium(path, ATOM_DENSITY, fel)
    margs = medium.args()

    # Trial space: G log bins on [E_cut, E0]; the tally adds [0, E_cut] below and
    #   closes the top bin just above E0
    edges = np.geomspace(E_CUT, E0, args.bins + 1)
    tally_edges = np.concatenate([[0.0], edges[:-1], [E0 * (1.0 + 1.0e-6)]])
    nodes = fine_nodes(edges, medium)
    mono = args.source == "mono"
    # Mono: the source's first step is deterministic (top bin); flat: none
    d0 = step(E0, *margs)[0] if mono else 0.0
    src = np.array([0.0, 0.0, 0.0]) if mono else np.array([1.0, args.source_low, E0])
    basis = BASIS_CSDA if args.basis == "csda" else BASIS_FLAT
    meta = np.array([float(basis), src[1], src[2]])
    # m_g = int_g d(E) b(E) dE: the tally of chi~ = b in bin g (64-point Gauss-Legendre
    #   on 4 panels per bin; the integrand 1 or 1/(rho S) is smooth)
    mass = np.zeros(args.bins)
    for g, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        for k in range(4):
            lo, hi = a + k * (b - a) / 4, a + (k + 1) * (b - a) / 4
            for x, w in zip(GL_X, GL_W):
                E = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x
                mass[g] += 0.5 * (hi - lo) * w * step(E, *margs)[0] \
                    * basis_value(E, meta, *margs)

    def trial(c):
        return np.concatenate([c, meta])

    t = time.perf_counter()
    chi = sweep(nodes, E0, *margs, src)
    t_sweep = time.perf_counter() - t
    dn = np.array([step(E, *margs)[0] for E in nodes])
    flux = dn * chi
    T_sweep = np.array([_trapz(flux[(nodes >= a) & (nodes <= b)],
                                 nodes[(nodes >= a) & (nodes <= b)])
                        for a, b in zip(edges[:-1], edges[1:])])
    T_sweep[-1] += d0
    print(f"{nodes.size} fine nodes; sweep {t_sweep:.2f}s")

    capacity = 2 * max(N_r, N_smc) + 16
    transport = Transport(E0, fel, tally_edges, capacity)
    E_buf = np.empty(capacity)
    w_buf = np.empty(capacity)

    # Warm-up: compile transport, residual and sampler
    phi = trial(np.zeros(args.bins))
    r_nodes = residual_on(nodes, E0, edges, phi, *margs, src)
    sample(64, 1, nodes, r_nodes, args.defensive, E0, edges, phi, *margs, src, E_buf, w_buf)
    transport.run(E_buf[:64], w_buf[:64], 1)
    rng = np.random.default_rng(12345)

    # SMC replicas: mono E0 source particles
    smc, smc_time = [], 0.0
    for r in range(args.replicas):
        E_buf[:N_smc] = E0 if mono else rng.uniform(args.source_low, E0, N_smc)
        w_buf[:N_smc] = 1.0
        t = time.perf_counter()
        mean, _ = transport.run(E_buf[:N_smc], w_buf[:N_smc], 10_000 + r)
        smc_time += time.perf_counter() - t
        smc.append(mean[1:])
    smc = np.array(smc)
    print(f"SMC: {args.replicas} x {N_smc} in {smc_time:.1f}s")

    # RMC replicas
    rmc, history, rmc_time = [], [], {"residual": 0.0, "transport": 0.0}
    for r in range(args.replicas):
        c = np.zeros(args.bins)
        rows, iterates = [], []
        for n in range(args.iterations):
            t = time.perf_counter()
            phi = trial(c)
            r_nodes = residual_on(nodes, E0, edges, phi, *margs, src)
            seed = 100_000 * (r + 1) + n
            sample(N_r, seed, nodes, r_nodes, args.defensive, E0, edges, phi, *margs,
                   src, E_buf, w_buf)
            rmc_time["residual"] += time.perf_counter() - t
            t = time.perf_counter()
            mean, _ = transport.run(E_buf[:N_r], w_buf[:N_r], seed)
            rmc_time["transport"] += time.perf_counter() - t
            eps = mean[1:] / mass
            c = c + eps
            T_n = c * mass
            T_n[-1] += d0
            iterates.append(T_n)
            r_l1 = float(_trapz(np.abs(r_nodes), nodes))
            rows.append(dict(eps_rel=float(np.linalg.norm(eps * mass)
                                           / np.linalg.norm(c * mass)),
                             r_l1=r_l1, r_sum=float(_trapz(r_nodes, nodes)),
                             w_mean=float(w_buf[:N_r].mean()),
                             w_rms=float(np.sqrt((w_buf[:N_r] ** 2).mean()))))
        rmc.append(np.array(iterates))
        history.append(rows)
        print(f"RMC replica {r}: " + " ".join(f"{row['eps_rel']:.1e}" for row in rows))
    rmc = np.array(rmc)

    # Statistics over replicas
    def stats(x):
        return x.mean(axis=0), x.std(axis=0, ddof=1) / math.sqrt(x.shape[0])

    smc_mean, smc_sd = stats(smc)
    t_rmc = rmc_time["residual"] + rmc_time["transport"]
    # RMC estimates: the last iterate, and the mean of the iterates from --average-from
    #   on (each iterate n >= 1 is unbiased; their errors are martingale differences)
    estimates = {"last": rmc[:, -1, :], "average": rmc[:, args.average_from:, :].mean(axis=1)}
    summary = {}
    for label, values in estimates.items():
        mean, sd = stats(values)
        z = (mean - smc_mean) / np.hypot(sd, smc_sd)
        fom_bin = (smc_sd**2 * smc_time) / (sd**2 * t_rmc)
        fom_sum = (np.sum((smc_sd / smc_mean) ** 2) * smc_time) / (np.sum((sd / smc_mean) ** 2) * t_rmc)
        summary[label] = dict(mean=mean.tolist(), sd=sd.tolist(), z=z.tolist(),
                              fom_bin=fom_bin.tolist(), fom_sum=float(fom_sum))
        print(f"RMC {label}: max |z| {np.abs(z).max():.2f}, rms z {np.sqrt((z**2).mean()):.2f}; "
              f"per-bin FOM RMC/SMC median {np.median(fom_bin):.3g} "
              f"[{fom_bin.min():.3g}, {fom_bin.max():.3g}], summed {fom_sum:.3g}")
    z_sweep_smc = (T_sweep - smc_mean) / smc_sd
    print(f"sweep vs SMC: max relative difference "
          f"{np.abs(T_sweep / smc_mean - 1.0).max():.2e} (sweep is a trapezoid discretization)")
    print(f"time SMC {smc_time:.1f}s, RMC residual {rmc_time['residual']:.1f}s + transport "
          f"{rmc_time['transport']:.1f}s")
    os.makedirs(os.path.dirname(os.path.join(HERE, args.name)), exist_ok=True)
    with open(os.path.join(HERE, f"{args.name}.json"), "w") as f:
        json.dump(dict(args=vars(args), edges=edges.tolist(), n_nodes=int(nodes.size),
                       T_sweep=T_sweep.tolist(), smc_mean=smc_mean.tolist(),
                       smc_sd=smc_sd.tolist(), rmc=summary,
                       z_sweep_smc=z_sweep_smc.tolist(), smc_time=smc_time,
                       rmc_time=rmc_time, history=history), f, indent=1)


if __name__ == "__main__":
    main()
