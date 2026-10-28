"""
0D CE photon RMC with a general energy trial space (bases.py), MC/DC as the transport
operator (writeups/photon/photon_energy_bases.tex).

Iteration: residual r = q + K' Phi~ - Sigma' Phi~ (pointwise) and r_511 -> signed
residual photons (defensive fine-grid proposal, exact weights) -> MC/DC transport in a
reflective box -> track-length integrals over S sub-bins per trial bin (+ the 511 keV
line bin) -> least-squares projection onto the bin's basis -> update.

    MCDC_LIB=<hdf5lib-electrons> python rmc_basis.py --energy 1e6 --order 2 --kind 1
"""

import argparse
import json
import math
import os
import time

import numpy as np
from numba import njit

from bases import (ELECTRON_MASS, Material, basis_sub_integrals, collisions, line_residual,
                   project, projector, reference, reference_sub_integrals, residual,
                   residual_on, sub_edges, xs_mat)
import mcdc
import mcdc.transport.particle_bank as particle_bank_module
import mcdc.transport.simulation as simulation_module
import mcdc.transport.tally as tally_module
from mcdc.main import prepare
from rmc0d import BOX, fill_bank, split_tally, tally_edges
from screen import MATERIALS, bin_edges


class Model:
    """Reflective box of the material; one flux tally on the sub-bin edges + line bins."""

    def __init__(self, composition, E0, edges, capacity, smc_histories):
        material = mcdc.Material(element_composition=composition)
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
        simulation = mcdc.Simulation("rmc_basis")
        simulation.set_model([cell])
        simulation.set_sources([source])
        simulation.set_tallies([tally])
        simulation.settings.N_particle = max(capacity // 2, smc_histories)
        simulation.settings.N_batch = 1
        simulation.settings.use_source_bank = True
        simulation.settings.use_progress_bar = False
        simulation.settings.output_name = "results/rmc_basis_tmp"
        self.tally = tally
        simulation.compile()
        self.container, self.data = prepare(simulation)
        self.program = self.container[0]

    def transport(self, particles, n, seed):
        """Sums over banked photons of the bin track lengths, and their history errors."""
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


@njit(cache=True)
def sample_continuum(N, fine, mass, edges, c, kind, variable, A0, E0, A1, xs, seed, out):
    """N photons from the fine-grid proposal; weights r(E) / (N q(E)); rows (E, w)."""
    np.random.seed(seed)
    cdf = np.cumsum(mass)
    total = cdf[-1]
    for i in range(N):
        k = min(np.searchsorted(cdf, np.random.random() * total, side="right"),
                mass.shape[0] - 1)
        lo, hi = fine[k], fine[k + 1]
        E = lo + np.random.random() * (hi - lo)
        q = mass[k] / total / (hi - lo)
        out[i, 0] = E
        out[i, 1] = residual(E, edges, c, kind, variable, A0, E0, A1, xs) / (N * q)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--energy", type=float, default=1.0e6)
    parser.add_argument("--E-min", type=float, default=1.0e4)
    parser.add_argument("--material", default="Al")
    parser.add_argument("--bins", type=int, default=40)
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--kind", type=int, default=1, help="0 flux, 1 collision density")
    parser.add_argument("--variable", type=int, default=0, help="0 lethargy, 1 energy")
    parser.add_argument("--align", type=int, default=1)
    parser.add_argument("--sub", type=int, default=4)
    parser.add_argument("--fine", type=int, default=8000)
    parser.add_argument("--histories", type=float, default=2.0e4)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--passes", type=int, default=16)
    parser.add_argument("--smc-histories", type=float, default=2.0e5)
    parser.add_argument("--smc-replicas", type=int, default=4)
    parser.add_argument("--name", default="results/basis")
    args, _ = parser.parse_known_args()
    E0, N, E_min = args.energy, int(args.histories), args.E_min
    os.makedirs(os.path.dirname(args.name) or ".", exist_ok=True)

    xs = Material(MATERIALS[args.material]).arrays()
    offsets, grid, inc, pp, removal = xs
    kind, variable, order, S = args.kind, args.variable, args.order, args.sub
    edges = bin_edges(E_min, E0, args.bins, args.align)
    G = len(edges) - 1
    sub = sub_edges(edges, S, variable)
    B = basis_sub_integrals(edges, S, order, kind, variable, xs)
    P = projector(B)
    A0 = 1.0 / xs_mat(E0, offsets, grid, removal)
    fine = np.geomspace(E_min, E0 * (1 - 1e-12), args.fine + 1)
    mids = np.sqrt(fine[:-1] * fine[1:])

    N_smc = int(args.smc_histories)
    model = Model(MATERIALS[args.material], E0, sub, capacity=2 * max(N, N_smc) + 16,
                  smc_histories=N_smc)
    particles = np.empty((2 * max(N, N_smc) + 16, 2))

    c = np.zeros((G, order + 1))
    A1 = 0.0
    # Warm-up (compilation)
    sample_continuum(10, fine, np.ones(len(mids)), edges, c, kind, variable, A0, E0, A1, xs,
                     1, particles)
    model.transport(particles, 10, 1)

    def correction(c, A1, seed):
        t = time.perf_counter()
        r = residual_on(mids, edges, c, kind, variable, A0, E0, A1, xs)
        r_abs = np.abs(r) * np.diff(fine)
        r1 = line_residual(edges, c, kind, variable, A0, E0, A1, xs)
        t_eval = time.perf_counter() - t
        cont_mass = r_abs.sum()
        lethargy = np.diff(np.log(fine))
        mass = 0.9 * r_abs / cont_mass + 0.1 * lethargy / lethargy.sum()
        N_line = int(round(N * abs(r1) / (abs(r1) + cont_mass)))
        N_line = min(max(N_line, 1 if r1 != 0.0 else 0), N - 1)
        N_cont = N - N_line
        t = time.perf_counter()
        sample_continuum(N_cont, fine, mass, edges, c, kind, variable, A0, E0, A1, xs, seed,
                         particles)
        particles[N_cont:N, 0] = ELECTRON_MASS
        particles[N_cont:N, 1] = r1 / max(N_line, 1)
        t_sample = time.perf_counter() - t
        t = time.perf_counter()
        values, _ = model.transport(particles, N, seed)
        t_transport = time.perf_counter() - t
        T, line, _ = split_tally(values, sub, model.edges_tally, E0)
        return (T.reshape(G, S), line, cont_mass + abs(r1),
                dict(eval=t_eval, sample=t_sample, transport=t_transport))

    # The 511 keV line has its own unknown; its Compton continuum is part of the bins
    history, t_total = [], 0.0
    for n in range(args.iterations):
        T, eps1, rmass, t = correction(c, A1, 100 + n)
        t_total += sum(t.values())
        dc = project(P, T)
        c = c + dc
        A1 = A1 + eps1
        size = np.sum(np.abs(B.sum(axis=1) * c).sum(axis=1)) + abs(A1)
        norm = np.sum(np.abs(T)) + abs(eps1)
        history.append(dict(iteration=n, residual_mass=rmass, rel=norm / size, **t))
        print(f"iter {n}: ||r||_1 = {rmass:.4e}  ||eps||/||phi|| = {norm / size:.3e}  "
              f"A1 = {A1:.5e}  (eval {t['eval']:.2f}s, sample {t['sample']:.2f}s, "
              f"transport {t['transport']:.2f}s)", flush=True)

    # Correction passes at the frozen trial: answer = trial bin integrals + correction
    trial_bins = (B.sum(axis=1) * c).sum(axis=1)  # int over each bin of the continuum trial
    passes, passes1 = [], []
    for k in range(args.passes):
        T, eps1, rmass, t = correction(c, A1, 10000 + k)
        t_total += sum(t.values())
        passes.append(T.sum(axis=1))
        passes1.append(eps1)
    passes = np.array(passes)
    rmc = (trial_bins + passes.mean(axis=0)) / np.diff(edges)
    rmc_sd = passes.std(axis=0, ddof=1) / math.sqrt(len(passes)) / np.diff(edges)
    rmc_A1 = A1 + np.mean(passes1)
    rmc_A1_sd = np.std(passes1, ddof=1) / math.sqrt(len(passes1))
    print(f"RMC total time {t_total:.1f}s; A1 = {rmc_A1:.6e} +- {rmc_A1_sd:.1e}", flush=True)

    # SMC through the same program; history errors
    smc_runs, smc_var, t_smc = [], [], 0.0
    for k in range(args.smc_replicas):
        particles[:N_smc, 0] = E0
        particles[:N_smc, 1] = 1.0 / N_smc
        t = time.perf_counter()
        values, errors = model.transport(particles, N_smc, 50000 + k)
        t_smc += time.perf_counter() - t
        T, line, _ = split_tally(values, sub, model.edges_tally, E0)
        V, v_line, _ = split_tally(errors**2, sub, model.edges_tally, E0)
        smc_runs.append(np.concatenate([T.reshape(G, S).sum(axis=1) / np.diff(edges), [line]]))
        smc_var.append(np.concatenate([V.reshape(G, S).sum(axis=1) / np.diff(edges) ** 2,
                                       [v_line]]))
    smc_runs = np.array(smc_runs)
    smc = smc_runs.mean(axis=0)
    smc_sd = np.sqrt(np.sum(smc_var, axis=0)) / len(smc_runs)

    # Deterministic reference (independent check of both)
    nodes, phi, _, A1_ref = reference(E0, E_min, xs, N=20000)
    ref = reference_sub_integrals(nodes, phi, edges) / np.diff(edges)
    M = collisions(nodes, phi, A0, E0, A1_ref, xs)

    ok = (smc[:-1] >= 1.0e-3 * smc[:-1].max()) & (rmc_sd > 0)
    z = (rmc - smc[:-1]) / np.hypot(rmc_sd, smc_sd[:-1])
    z_ref = (rmc - ref) / rmc_sd
    rel_rmc = np.sqrt(np.mean((rmc_sd[ok] / rmc[ok]) ** 2))
    rel_smc = np.sqrt(np.mean((smc_sd[:-1][ok] / smc[:-1][ok]) ** 2))
    fom = (1.0 / (rel_rmc**2 * t_total)) / (1.0 / (rel_smc**2 * t_smc))
    floor = history[-1]["residual_mass"]
    t_it = np.mean([[h["eval"], h["sample"], h["transport"]] for h in history[1:]], axis=0)
    print(f"M = {M:.3f}; floor ||r||_1 = {floor:.4e}; eps = {floor / M:.3e}")
    print(f"A1: RMC {rmc_A1:.6e} +- {rmc_A1_sd:.1e}, SMC {smc[-1]:.5e} +- {smc_sd[-1]:.1e}, ref {A1_ref:.6e}")
    print(f"vs SMC: rms z {np.sqrt(np.mean(z[ok] ** 2)):.2f}, max |z| {np.abs(z[ok]).max():.2f} "
          f"({ok.sum()} bins); vs reference: rms z {np.sqrt(np.mean(z_ref[ok] ** 2)):.2f}, "
          f"max |z| {np.abs(z_ref[ok]).max():.2f}")
    print(f"rms rel error RMC {rel_rmc:.2e} ({t_total:.1f}s) SMC {rel_smc:.2e} ({t_smc:.1f}s); "
          f"FOM RMC/SMC = {fom:.1f}; per iteration eval/sample/transport {np.round(t_it, 2)} s")
    with open(f"{args.name}.json", "w") as f:
        json.dump(dict(args=vars(args), edges=edges.tolist(), history=history, M=M,
                       floor=floor, eps=floor / M, rmc=rmc.tolist(), rmc_sd=rmc_sd.tolist(),
                       A1=rmc_A1, A1_sd=rmc_A1_sd, A1_ref=A1_ref, smc=smc.tolist(),
                       smc_sd=smc_sd.tolist(), ref=ref.tolist(), z=z.tolist(),
                       z_ref=z_ref.tolist(), metric_bins=ok.tolist(), t_rmc=t_total,
                       t_smc=t_smc, rel_rmc=rel_rmc, rel_smc=rel_smc, fom_ratio=fom,
                       t_iteration=t_it.tolist()), f, indent=1, default=float)


if __name__ == "__main__":
    main()
