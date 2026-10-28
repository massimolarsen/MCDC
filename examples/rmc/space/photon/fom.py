"""
Total-cost figure of merit of three photon estimators of the SV fluxes, on one rank,
with one compiled MC/DC program and the same banked-source path
(writeups/photon/photon_gate.tex, Sec. "Measured efficiency"):

  smc     analog: source photons on the six faces, transported by MC/DC
  fcs     first-collision source: R0 by ray tracing + MC/DC transport of the
          first-collision source (forced first collision, weight 1 - exp(-tau))
  rmc     CS2 (labelled rmc in the output; not iterative RMC): R0 + R1 by RQMC +
          MC/DC transport of K psi_1 (second-collision source: forced first and second
          collisions)

    MCDC_LIB=<hdf5lib-electrons> python fom.py --sources 20000 --replicas 8 --fom-replicas 16

Errors are the spread of independent replicas. The forced collisions use MC/DC's
kernels with two stated simplifications: coherent scattering is forward (MC/DC's
capped rejection at E0; nearly so at the second collision) and photoelectric
absorption emits no fluorescence.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
from numba import njit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mcdc.transport.particle_bank as particle_bank_module  # noqa: E402
import mcdc.transport.simulation as simulation_module  # noqa: E402
import mcdc.transport.tally as tally_module  # noqa: E402
import mcdc.numba_types as type_  # noqa: E402
from mcdc.constant import PARTICLE_PHOTON  # noqa: E402
from mcdc.main import prepare  # noqa: E402
from model import OUTER, SENSITIVE, build  # noqa: E402
from raytrace import (BOXES, BOX_MATERIAL, ELECTRON_MASS, _interp_log,  # noqa: E402
                      _rotate, _uniform_direction, once_collided_tally,
                      photon_sigma_materials, segments, uncollided_tally)

REACTIONS = ("incoherent_scattering", "pair_production", "coherent_scattering",
             "photoelectric")


# ======================================================================================
# Sampling (numba; numpy's generator, seeded per replica)
# ======================================================================================


@njit(cache=True)
def _seed(seed):
    np.random.seed(seed)


@njit(cache=True)
def _source(E0):
    """A source photon: face uniform, position uniform on it, inward cosine law."""
    lo, hi = OUTER[0] + 1.0e-6, OUTER[1] - 1.0e-6
    face = min(int(np.random.random() * 6.0), 5)
    axis = face // 2
    x = np.empty(3)
    for a in range(3):
        x[a] = lo + np.random.random() * (hi - lo)
    n = np.zeros(3)
    if face % 2 == 0:
        x[axis] = lo
        n[axis] = 1.0
    else:
        x[axis] = hi
        n[axis] = -1.0
    mu = math.sqrt(np.random.random())
    u = _rotate(n, mu, 2.0 * math.pi * np.random.random())
    return x, u


@njit(cache=True)
def _forced_collision(x, u, E, grid, sigma_t, entry, chord):
    """
    Collision point along x + s u forced inside the material: returns
    (probability 1 - exp(-tau), point, material); probability 0 if no material.
    """
    segments(x, u, BOXES, entry, chord)
    sigma = _interp_log(E, grid, sigma_t)
    order = np.argsort(entry)
    tau = 0.0
    for b in order:
        if chord[b] > 0.0:
            tau += sigma[BOX_MATERIAL[b]] * chord[b]
    if tau == 0.0:
        return 0.0, x, -1
    P = -math.expm1(-tau)
    target = -math.log1p(-np.random.random() * P)
    for b in order:
        if chord[b] > 0.0:
            t = sigma[BOX_MATERIAL[b]] * chord[b]
            if target <= t:
                s = entry[b] + target / sigma[BOX_MATERIAL[b]]
                return P, x + s * u, BOX_MATERIAL[b]
            target -= t
    b = order[-1]
    return P, x + (entry[b] + chord[b]) * u, BOX_MATERIAL[b]


@njit(cache=True)
def _klein_nishina(E):
    """MC/DC's Kahn sampler (sample_klein_nishina)."""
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
def _collide(x, u, E, m, grid, sigma_r, out, n_out, w):
    """
    Emerging photons of a collision in material m (reaction by partial xs), appended
    to out[n_out:] as (x, y, z, ux, uy, uz, E, w). Returns the new count.
    """
    sig = np.empty(4)
    for r in range(4):
        sig[r] = _interp_log(E, grid, sigma_r[r])[m]
    xi = np.random.random() * sig.sum()
    if xi < sig[0]:  # incoherent
        eps, mu = _klein_nishina(E)
        v = _rotate(u, mu, 2.0 * math.pi * np.random.random())
        out[n_out, :3] = x
        out[n_out, 3:6] = v
        out[n_out, 6] = E * eps
        out[n_out, 7] = w
        return n_out + 1
    if xi < sig[0] + sig[1]:  # pair: two back-to-back 511 keV photons
        v = _uniform_direction(np.random.random(), np.random.random())
        for sign in (1.0, -1.0):
            out[n_out, :3] = x
            out[n_out, 3:6] = sign * v
            out[n_out, 6] = ELECTRON_MASS
            out[n_out, 7] = w
            n_out += 1
        return n_out
    if xi < sig[0] + sig[1] + sig[2]:  # coherent: forward
        out[n_out, :3] = x
        out[n_out, 3:6] = u
        out[n_out, 6] = E
        out[n_out, 7] = w
        return n_out + 1
    return n_out  # photoelectric: absorbed


@njit(cache=True)
def sample_bank(method, N_source, E0, grid, sigma_t, sigma_r, out):
    """Fill out with the banked photons of N_source source photons; return the count."""
    N_box = BOXES.shape[0]
    entry = np.empty(N_box)
    chord = np.empty(N_box)
    first = np.empty((2, 8))
    n = 0
    for _ in range(N_source):
        x, u = _source(E0)
        if method == 0:
            out[n, :3] = x
            out[n, 3:6] = u
            out[n, 6] = E0
            out[n, 7] = 1.0
            n += 1
            continue
        P, x1, m = _forced_collision(x, u, E0, grid, sigma_t, entry, chord)
        if m < 0:
            continue
        if method == 1:
            n = _collide(x1, u, E0, m, grid, sigma_r, out, n, P)
            continue
        # Second-collision source: each first-collided photon is forced to collide
        n1 = _collide(x1, u, E0, m, grid, sigma_r, first, 0, P)
        for k in range(n1):
            P2, x2, m2 = _forced_collision(first[k, :3], first[k, 3:6], first[k, 6],
                                           grid, sigma_t, entry, chord)
            if m2 < 0:
                continue
            n = _collide(x2, first[k, 3:6], first[k, 6], m2, grid, sigma_r, out, n,
                         first[k, 7] * P2)
    return n


@njit(cache=True)
def _splitmix(z):
    z = (z + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def fill_bank(out, n, seed, program):
    container = np.zeros(1, type_.particle_data)
    particle = container[0]
    for i in range(n):
        particle["x"] = out[i, 0]
        particle["y"] = out[i, 1]
        particle["z"] = out[i, 2]
        particle["t"] = 0.0
        particle["ux"] = out[i, 3]
        particle["uy"] = out[i, 4]
        particle["uz"] = out[i, 5]
        particle["E"] = out[i, 6]
        particle["w"] = out[i, 7]
        particle["particle_type"] = PARTICLE_PHOTON
        particle["rng_seed"] = _splitmix(np.uint64(seed) * np.uint64(1000003) + np.uint64(i))
        particle_bank_module.bank_source_particle(container, program)


# ======================================================================================
# Driver
# ======================================================================================


class Transport:
    """One compiled MC/DC program; transports a bank and returns the SV totals."""

    def __init__(self, E0, capacity):
        simulation = build("photon", E0, None, capacity // 2, output="results/fom_tmp",
                           sv_totals_only=True)
        simulation.settings.use_source_bank = True
        simulation.settings.N_batch = 1
        simulation.settings.use_progress_bar = False
        self.tallies = list(simulation.tallies)
        simulation.compile()
        self.container, self.data = prepare(simulation)
        self.program = self.container[0]

    def run(self, out, n, seed):
        program, data = self.program, self.data
        particle_bank_module.set_bank_size(program["bank_source"], 0)
        fill_bank(out, n, seed, program)
        program["settings"]["N_particle"] = n
        tally_module.closeout.reset_statistics(program, data)
        simulation_module.fixed_source_simulation(self.container, data)
        # Tally means and history standard errors are per banked particle; times n
        #   gives the replica's sum and its standard error (banked particles as
        #   independent histories: exact for smc, approximate when one source photon
        #   banks two annihilation photons)
        values, errors = [], []
        for tally in self.tallies:
            record = program["tallies"][tally.ID]
            values.append(data[record["bin_mean_offset"]] * n)
            errors.append(data[record["bin_sum_squared_deviations_offset"]] * n)
        return np.array(values), np.array(errors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=float, default=2.0e4)
    parser.add_argument("--smc-sources", type=float, default=1.0e5)
    parser.add_argument("--replicas", type=int, default=8)
    parser.add_argument("--fom-replicas", type=int, default=16)
    parser.add_argument("--energy", type=float, default=1.0e7)
    parser.add_argument("--name", default="results/fom")
    args, _ = parser.parse_known_args()
    E0 = args.energy
    N_fom = int(args.sources)
    N_smc = int(args.smc_sources)

    grid = np.geomspace(1.0e3, 1.2 * E0, 4000)
    sigma_t = photon_sigma_materials(grid)
    sigma_r = np.array([photon_sigma_materials(grid, reactions=(r,)) for r in REACTIONS])
    capacity = 2 * max(N_smc, 2 * N_fom) + 16
    out = np.empty((capacity, 8))
    transport = Transport(E0, capacity)

    # Warm-up (compilation) on a tiny bank of every method
    for method in range(3):
        _seed(1)
        n = sample_bank(method, 50, E0, grid, sigma_t, sigma_r, out)
        transport.run(out, n, 1)

    # Deterministic parts, timed: R0 to ~1e-4 and R1 to ~1e-3 relative (RQMC)
    deterministic = {}
    sigma0 = photon_sigma_materials(E0)
    for sv in SENSITIVE:
        t = time.perf_counter()
        R0, R0_sd = uncollided_tally(sv, sigma0, N_power=10, R=8)
        t0 = time.perf_counter() - t
        t = time.perf_counter()
        R1, R1_sd = once_collided_tally(sv, E0, [1.0, 2.0 * E0], N_power=10, R=8)
        t1 = time.perf_counter() - t
        deterministic[sv] = dict(R0=R0, R0_sd=R0_sd, t0=t0, R1=R1[0], R1_sd=R1_sd[0], t1=t1)

    results = {}
    for method, label, N, replicas in ((0, "smc", N_smc, args.replicas),
                                       (1, "fcs", N_fom, args.fom_replicas),
                                       (2, "rmc", N_fom, args.fom_replicas)):
        sums, history_sd, t_sample, t_transport, banked = [], [], 0.0, 0.0, 0
        for r in range(replicas):
            seed = 1000 * (method + 1) + r
            t = time.perf_counter()
            _seed(seed)
            n = sample_bank(method, N, E0, grid, sigma_t, sigma_r, out)
            t_sample += time.perf_counter() - t
            t = time.perf_counter()
            value, error = transport.run(out, n, seed)
            sums.append(value / N)
            history_sd.append(error / N)
            t_transport += time.perf_counter() - t
            banked += n
        sums = np.array(sums)
        replica_sd = sums.std(axis=0, ddof=1) / math.sqrt(len(sums))
        history = np.sqrt((np.array(history_sd) ** 2).sum(axis=0)) / len(sums)
        # smc: independent analog histories, so MC/DC's history error is the sharper
        #   estimate; fcs/rmc: replica spread (pairs of banked photons are correlated)
        sd = history if label == "smc" else replica_sd
        results[label] = dict(N_source=N, replicas=replicas, banked=banked,
                              t_sample=t_sample, t_transport=t_transport,
                              mean=sums.mean(axis=0).tolist(), sd=sd.tolist(),
                              replica_sd=replica_sd.tolist(), history_sd=history.tolist(),
                              replica_values=sums.tolist())
        print(f"{label}: {banked} banked, sample {t_sample:.1f}s, transport "
              f"{t_transport:.1f}s, replica/history sd ratio "
              f"{np.round(replica_sd / history, 2).tolist()}")

    # Totals, errors and time to a 1% relative error on every SV total
    report = {}
    for i, sv in enumerate(SENSITIVE):
        d = deterministic[sv]
        row = {}
        for label in ("smc", "fcs", "rmc"):
            r = results[label]
            mc, sd = r["mean"][i], r["sd"][i]
            det = {"smc": 0.0, "fcs": d["R0"], "rmc": d["R0"] + d["R1"]}[label]
            det_sd = {"smc": 0.0, "fcs": d["R0_sd"],
                      "rmc": math.hypot(d["R0_sd"], d["R1_sd"])}[label]
            t_det = {"smc": 0.0, "fcs": d["t0"], "rmc": d["t0"] + d["t1"]}[label]
            total = det + mc
            t_mc = r["t_sample"] + r["t_transport"]
            # The MC variance scales as 1/time; the deterministic part is computed once
            #   at a fixed cost and error (here far below 1%)
            t_1pct = t_mc * sd**2 / ((0.01 * total) ** 2 - det_sd**2) + t_det
            row[label] = dict(total=total, mc=mc, mc_sd=sd, det_sd=det_sd,
                              sd=math.hypot(sd, det_sd), t_mc=t_mc, t_det=t_det,
                              t_1pct=t_1pct)
        report[sv] = row
        s = row["smc"]
        print(f"{sv:6s} SMC {s['total']:.5e}+-{s['sd']:.1e} (1%: {s['t_1pct']:.0f}s) | "
              + " | ".join(f"{k} {row[k]['total']:.5e}+-{row[k]['sd']:.1e} "
                           f"z={(row[k]['total'] - s['total']) / math.hypot(row[k]['sd'], s['sd']):+.2f} "
                           f"1%: {row[k]['t_1pct']:.1f}s speedup {s['t_1pct'] / row[k]['t_1pct']:.0f}x"
                           for k in ("fcs", "rmc")))
    with open(f"{args.name}.json", "w") as f:
        json.dump(dict(results=results, deterministic=deterministic, report=report),
                  f, indent=1, default=float)


if __name__ == "__main__":
    main()
