"""
Iterative RMC with the SX trial for the photon slab (writeups/photon/photon_slab_sx.tex):

    MCDC_LIB=<hdf5lib-electrons> python rmc_slab.py --thickness 12 --cells 10 --order 3 \
        --histories 2e4 --iterations 6 --passes 12 --reference results/smc_T12

Each iteration samples the exact pointwise residual r = K' psi~ - Q~ (plus the coherent E0
line), transports it with MC/DC unchanged (source bank, signed weights), tallies the
correction eps~ on the fine (z, E, mu) grid and updates
Q~ <- Pi K'(psi~ + eps~) = Q~ + Pi r + Pi K' eps~, with Pi r by tensor Gauss-Legendre
quadrature of the pointwise residual and Pi K' eps~ from the fine-bin tallies. Then
correction passes at a frozen trial are averaged. Responses: collided flux per fine z cell
and per fine energy bin, and the transmitted collided current, compared with the SMC
reference.
"""

import argparse
import json
import math
import os
import time

import h5py
import numpy as np
from numba import njit

import mcdc.numba_types as type_
import mcdc.transport.particle_bank as particle_bank_module
import mcdc.transport.simulation as simulation_module
import mcdc.transport.tally as tally_module
from mcdc.constant import PARTICLE_PHOTON
from mcdc.main import prepare

from model import E_MIN, build, grids
from physics import Data
from projection import Projector
from physics import ELECTRON_MASS
from sx import coef_at, line_many, psi_c, psi_c_bins, residual_many, residual_moments
from integrated import (N_NODE, h_table, m_table, residual_point_many,
                        residual_point_moments, sample_integrated)

GL_M_X, GL_M_W = np.polynomial.legendre.leggauss(32)


@njit(cache=True)
def _splitmix(z):
    z = (z + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def fill_bank(particles, n, seed, program):
    """Bank n photons (z, E, mu, w): lateral position and azimuth uniform."""
    np.random.seed(seed)
    container = np.zeros(1, type_.particle_data)
    particle = container[0]
    for i in range(n):
        particle["x"] = np.random.random()
        particle["y"] = np.random.random()
        particle["z"] = particles[i, 0]
        particle["t"] = 0.0
        mu = particles[i, 2]
        phi = 2.0 * math.pi * np.random.random()
        s = math.sqrt(max(1.0 - mu * mu, 0.0))
        particle["ux"] = s * math.cos(phi)
        particle["uy"] = s * math.sin(phi)
        particle["uz"] = mu
        particle["E"] = particles[i, 1]
        particle["w"] = particles[i, 3]
        particle["particle_type"] = PARTICLE_PHOTON
        particle["rng_seed"] = _splitmix(np.uint64(seed) * np.uint64(1000003) + np.uint64(i))
        particle_bank_module.bank_source_particle(container, program)


class Transport:
    def __init__(self, T, E0, capacity):
        simulation, tallies = build(T, E0, capacity // 2, "results/rmc_tmp", use_source_bank=True)
        self.tallies = {t.name: t for t in tallies}
        simulation.compile()
        self.container, self.data = prepare(simulation)
        self.program = self.container[0]

    def run(self, particles, n, seed):
        program, data = self.program, self.data
        particle_bank_module.set_bank_size(program["bank_source"], 0)
        fill_bank(particles, n, seed, program)
        program["settings"]["N_particle"] = n
        tally_module.closeout.reset_statistics(program, data)
        simulation_module.fixed_source_simulation(self.container, data)
        out = {}
        for name, tally in self.tallies.items():
            record = program["tallies"][tally.ID]
            off = record["bin_mean_offset"]
            out[name] = data[off:off + record["bin_length"]].copy() * n
        return out


class Strata:
    """Proposal over (z cell, energy bin, mu half): uniform within a stratum in (z, ln E, mu)."""

    def __init__(self, T, E0, K, G):
        self.T, self.E0, self.K, self.G = T, E0, K, G
        self.span = math.log(E0 / E_MIN)
        self.mass = np.ones((K, G, 2))

    def sample(self, N, rng):
        p = self.mass.ravel() / self.mass.sum()
        p = 0.5 * p + 0.5 / p.size  # defensive mixture: every stratum keeps support
        idx = rng.choice(p.size, size=N, p=p)
        k, g, h = np.unravel_index(idx, self.mass.shape)
        u = rng.random((N, 3))
        z = (k + u[:, 0]) * self.T / self.K
        lnE = (g + u[:, 1]) * self.span / self.G
        E = E_MIN * np.exp(lnE)
        mu = (h + u[:, 2]) - 1.0  # h = 0: [-1, 0), h = 1: [0, 1)
        # density per (z, E, mu): p_stratum / (stratum volume in z, E, mu)
        dens = p[idx] / ((self.T / self.K) * (self.span / self.G) * E * 1.0)
        return np.column_stack([z, E, mu]), dens, (k, g, h)

    def update(self, idx, values, dens):
        """Stratum masses from the last sample: mean |r|/dens * p (any positive guess works)."""
        k, g, h = idx
        acc = np.zeros_like(self.mass)
        cnt = np.zeros_like(self.mass)
        np.add.at(acc, (k, g, h), np.abs(values) / dens)
        np.add.at(cnt, (k, g, h), 1.0)
        est = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
        self.mass = np.maximum(est, 1.0e-3 * est.max() if est.max() > 0 else 1.0)


def trial_transmitted(coef, zed, eg, L, T, tabs):
    """Collided transmitted current of psi~_c per energy bin: int_g int_0^1 mu psi_c(T)."""
    from physics import sigma_prime

    xe, we = np.polynomial.legendre.leggauss(4)
    out = np.zeros(len(eg) - 1)
    P = np.empty(17)
    mu = 0.5 * (GL_M_X + 1.0)
    wm = 0.5 * GL_M_W
    cbuf = np.empty((coef.shape[2], coef.shape[3], coef.shape[4]))
    for g in range(len(eg) - 1):
        for xi, wi in zip(xe, we):
            E = 0.5 * (eg[g] + eg[g + 1]) + 0.5 * (eg[g + 1] - eg[g]) * xi
            coef_at(E, coef, eg, cbuf)
            sig = sigma_prime(E, *tabs[:7])
            v = np.array([psi_c(T * (1 - 1e-12), m, sig, cbuf, zed, L, P) for m in mu])
            out[g] += 0.5 * wi * (eg[g + 1] - eg[g]) * np.sum(wm * mu * v)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--thickness", type=float, required=True)
    parser.add_argument("--energy", type=float, default=1.0e6)
    parser.add_argument("--cells", type=int, default=10)
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--G", type=int, default=20)
    parser.add_argument("--histories", type=float, default=2.0e4)
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--passes", type=int, default=12)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--name", default=None)
    parser.add_argument("--energy-order", type=int, default=0, help="Legendre order in E per bin")
    parser.add_argument("--align", type=int, default=0, help="1: an edge on the E0 Compton edge")
    parser.add_argument("--space-order", type=int, default=0, help="Legendre order in z per cell")
    parser.add_argument("--sampler", default="pointwise", choices=["pointwise", "integrated"])
    parser.add_argument("--alpha", type=float, default=0.8, help="integrated: weight of f in q_out")
    args, _ = parser.parse_known_args()
    T, E0, N = args.thickness, args.energy, int(args.histories)
    K, L = args.cells, args.order
    name = args.name or f"results/rmc_T{T:g}_K{K}_L{L}"
    zf, ef, mf = grids(T, E0)
    A = args.energy_order + 1
    eg = np.geomspace(E_MIN, ef[-1], args.G + 1)
    if args.align:
        edge = E0 / (1.0 + 2.0 * E0 / ELECTRON_MASS)
        k = np.argmin(np.abs(np.log(eg[1:-1] / edge))) + 1
        eg[k] = edge
    zed = zf[:: (len(zf) - 1) // K]
    tabs = Data().arrays()
    B = args.space_order + 1
    proj = Projector(zf, ef, mf, zed, eg, L, E0, tabs, A=A, B=B)
    gl = lambda n: np.polynomial.legendre.leggauss(n)
    nodes_bins2 = (*gl(2), *gl(2), *gl(2))
    nodes_bins3 = (*gl(3), *gl(3), *gl(3))
    nodes_res = (*gl(B + 2), *gl(A + 3), *gl(8))
    rng = np.random.default_rng(20261028)

    transport = Transport(T, E0, 2 * N + 16)
    particles = np.empty((2 * N + 16, 4))
    # Warm-up compiles transport and the residual kernels
    coef = np.zeros((len(eg) - 1, A, K, B, L + 1))
    pts = np.array([[0.5 * T, 0.5 * E0, 0.3]])
    tmp = np.empty(1)
    residual_many(pts, coef, zed, eg, L, E0, tabs, tmp)
    line_many(pts, E0, tabs, tmp)
    particles[0] = [0.5 * T, 0.5 * E0, 0.3, 1e-9]
    transport.run(particles, 1, 1)
    strata = Strata(T, E0, K, len(eg) - 1)
    integrated = args.sampler == "integrated"
    if integrated:
        hg, ht = h_table(E_MIN, ef[-1], eg, L, A)
        strata_s = Strata(T, E0, K, len(eg) - 1)
        state = dict(m=np.zeros((K, N_NODE, len(eg) - 1, A, L + 1)), share=0.5)
        # Warm-up of the integrated kernels
        m_table(coef, zed, eg, L, tabs, hg, ht, 2, 2, 1, state["m"])
        out_s = np.empty((1, 4))
        sample_integrated(pts, np.ones(1), 1, coef, zed, eg, L, tabs, hg, ht, args.alpha, 1, out_s)
        residual_point_many(pts, coef, zed, eg, L, E0, tabs, state["m"], tmp)

    def correction_integrated(coef, seed):
        """Residual photons of r_s (integrand-level cancellation) and r_p (pointwise)."""
        t = time.perf_counter()
        m = np.zeros_like(state["m"])
        m_table(coef, zed, eg, L, tabs, hg, ht, 200, 32, 7919 * seed, m)
        state["m"] = m
        N_s = int(round(N * min(max(state["share"], 0.1), 0.9)))
        N_p = N - N_s
        ipts, idens, iidx = strata_s.sample(N_s, rng)
        out_s = np.empty((N_s, 4))
        mass_s = sample_integrated(ipts, idens, N_s, coef, zed, eg, L, tabs, hg, ht,
                                   args.alpha, seed, out_s)
        strata_s.update(iidx, out_s[:, 3] * idens * N_s, idens)
        pts, dens, idx = strata.sample(N_p, rng)
        r = np.empty(N_p)
        residual_point_many(pts, coef, zed, eg, L, E0, tabs, m, r)
        strata.update(idx, r, dens)
        mass_p = float(np.mean(np.abs(r) / dens))
        state["share"] = mass_s / (mass_s + mass_p) if mass_s + mass_p > 0 else 0.5
        N_line = max(N // 200, 8)
        u = rng.random((N_line, 2))
        lpts = np.column_stack([u[:, 0] * T, np.full(N_line, E0), 2 * u[:, 1] - 1])
        lw = np.empty(N_line)
        line_many(lpts, E0, tabs, lw)
        t_res = time.perf_counter() - t
        n = N + N_line
        particles[:N_s, :3] = out_s[:, :3]
        particles[:N_s, 3] = out_s[:, 3]
        particles[N_s:N, :3] = pts
        particles[N_s:N, 3] = r / (dens * N_p)
        particles[N:n, :3] = lpts
        particles[N:n, 3] = lw * (2.0 * T) / N_line
        t = time.perf_counter()
        out = transport.run(particles, n, seed)
        t_tr = time.perf_counter() - t
        fine = np.transpose(out["fine"].reshape(len(mf) - 1, len(ef), len(zf) - 1)[:, :-1, :],
                            (2, 1, 0))
        resp = dict(z=out["zflux"], e=out["espec"], tr=float(out["trans_total"][0]))
        print(f"    integrated: N_s {N_s}, sum|w_s| {mass_s:.4e}, ||r_p||_1 {mass_p:.4e}",
              flush=True)
        return fine, resp, mass_s + mass_p, t_res, t_tr

    def correction(coef, seed):
        if integrated:
            return correction_integrated(coef, seed)
        t = time.perf_counter()
        pts, dens, idx = strata.sample(N, rng)
        r = np.empty(N)
        residual_many(pts, coef, zed, eg, L, E0, tabs, r)
        # E0 line (coherent emission of the uncollided flux): fixed small budget
        N_line = max(N // 200, 8)
        u = rng.random((N_line, 2))
        lpts = np.column_stack([u[:, 0] * T, np.full(N_line, E0), 2 * u[:, 1] - 1])
        lw = np.empty(N_line)
        line_many(lpts, E0, tabs, lw)
        t_res = time.perf_counter() - t
        n = N + N_line
        particles[:N, :3] = pts
        particles[:N, 3] = r / (dens * N)
        particles[N:n, :3] = lpts
        particles[N:n, 3] = lw * (2.0 * T) / N_line
        strata.update(idx, r, dens)
        rmass = float(np.mean(np.abs(r) / dens))
        t = time.perf_counter()
        out = transport.run(particles, n, seed)
        t_tr = time.perf_counter() - t
        fine = np.transpose(out["fine"].reshape(len(mf) - 1, len(ef), len(zf) - 1)[:, :-1, :],
                            (2, 1, 0))
        resp = dict(z=out["zflux"], e=out["espec"], tr=float(out["trans_total"][0]))
        return fine, resp, rmass, t_res, t_tr

    history, t_res_total, t_tr_total = [], 0.0, 0.0
    t_update = 0.0
    for it in range(args.iterations):
        eps, _, rmass, t_res, t_tr = correction(coef, 100 + it)
        t_res_total += t_res
        t_tr_total += t_tr
        t = time.perf_counter()
        Mr = np.zeros_like(coef)
        if integrated:
            # Pi r ~ Pi r_p: Pi r_s is the interpolation and sampling error of the m table
            residual_point_moments(coef, zed, eg, L, E0, tabs, state["m"], *nodes_res, Mr)
        else:
            residual_moments(coef, zed, eg, L, E0, tabs, *nodes_res, Mr)
        coef_new = (coef + proj.coefficients(Mr)
                     + proj.coefficients(proj.moments(eps, uncollided=False)))
        trial = np.zeros_like(eps)
        psi_c_bins(coef, zed, eg, L, zf, ef, mf, tabs, *nodes_bins2, trial)
        t_update += time.perf_counter() - t
        change = np.abs(eps).sum() / max(np.abs(trial + eps).sum(), 1e-300)
        history.append(dict(iteration=it, residual_mass=rmass, eps_rel=change, t_res=t_res,
                            t_transport=t_tr))
        print(f"iter {it}: ||r||_1 = {rmass:.4e}  ||eps||_1/||psi_c||_1 = {change:.3e}  "
              f"(residual {t_res:.1f}s, transport {t_tr:.1f}s)", flush=True)
        coef = coef_new

    # Correction passes at the frozen trial
    t = time.perf_counter()
    trial = np.zeros((len(zf) - 1, len(ef) - 1, len(mf) - 1))
    psi_c_bins(coef, zed, eg, L, zf, ef, mf, tabs, *nodes_bins3, trial)
    trial_tr = trial_transmitted(coef, zed, eg, L, T, tabs)
    t_update += time.perf_counter() - t
    passes, masses = [], []
    for p in range(args.passes):
        eps, resp, rmass, t_res, t_tr = correction(coef, 10000 + p)
        t_res_total += t_res
        t_tr_total += t_tr
        passes.append(resp)
        masses.append(rmass)
    # Exact pointwise ||r||_1 of the final trial (for comparison with sum |w|)
    cpts, cdens, _ = strata.sample(4000, rng)
    cr = np.empty(len(cpts))
    residual_many(cpts, coef, zed, eg, L, E0, tabs, cr)
    r_exact = float(np.mean(np.abs(cr) / cdens))
    print(f"exact pointwise ||r||_1 of the final trial: {r_exact:.4e}; mean sum|w| of passes "
          f"{np.mean(masses):.4e}", flush=True)
    pz = np.array([p["z"] for p in passes])
    pe = np.array([p["e"] for p in passes])
    ptr = np.array([p["tr"] for p in passes])
    R = len(passes)
    est_z = trial.sum(axis=(1, 2)) + pz.mean(axis=0)
    sd_z = pz.std(axis=0, ddof=1) / math.sqrt(R)
    est_e = trial.sum(axis=(0, 2)) + pe.mean(axis=0)
    sd_e = pe.std(axis=0, ddof=1) / math.sqrt(R)
    est_tr = trial_tr.sum() + ptr.mean()
    sd_tr = ptr.std(ddof=1) / math.sqrt(R)
    t_rmc = t_res_total * 2 + t_tr_total + t_update  # CPU seconds (2 threads for residuals)

    with h5py.File(f"{args.reference}.h5", "r") as f:
        has_responses = "zflux" in f["tallies"]
    if not has_responses:
        print(f"RMC: CPU {t_rmc:.1f}s (residual {t_res_total:.1f}s x2 threads, transport "
              f"{t_tr_total:.1f}s, update {t_update:.1f}s); floor ||r||_1 = {np.mean(masses):.4e}; "
              "reference has no response tallies (no agreement check)")
        with open(f"{name}.json", "w") as f:
            json.dump(dict(args=vars(args), history=history, floor=float(np.mean(masses)),
                           t_rmc=t_rmc, t_res=t_res_total, t_transport=t_tr_total,
                           t_update=t_update, est_z=est_z.tolist(), sd_z=sd_z.tolist(),
                           est_tr=est_tr, sd_tr=sd_tr, N=N), f, indent=1, default=float)
        return
    with h5py.File(f"{args.reference}.h5", "r") as f:
        ref_z = np.squeeze(f["tallies/zflux/flux/mean"][()])
        sdz_ref = np.squeeze(f["tallies/zflux/flux/sdev"][()])
        ref_e = np.squeeze(f["tallies/espec/flux/mean"][()])
        sde_ref = np.squeeze(f["tallies/espec/flux/sdev"][()])
        ref_tr = float(np.squeeze(f["tallies/trans_total/current-net/mean"][()]))
        sdtr_ref = float(np.squeeze(f["tallies/trans_total/current-net/sdev"][()]))
        N_ref = int(f["settings/N_particle"][()]) if "settings/N_particle" in f else None
    z_z = (est_z - ref_z) / np.hypot(sd_z, sdz_ref)
    ok_e = ref_e > 1e-3 * ref_e.max()
    z_e = (est_e - ref_e)[ok_e] / np.hypot(sd_e, sde_ref)[ok_e]
    z_tr = (est_tr - ref_tr) / math.hypot(sd_tr, sdtr_ref)
    print(f"RMC: CPU {t_rmc:.1f}s (residual {t_res_total:.1f}s x2 threads, transport "
          f"{t_tr_total:.1f}s, update {t_update:.1f}s); floor ||r||_1 = {np.mean(masses):.4e}")
    print(f"agreement: z (cells) max {np.max(np.abs(z_z)):.2f} rms {np.sqrt(np.mean(z_z**2)):.2f}; "
          f"z (energy) max {np.max(np.abs(z_e)):.2f} rms {np.sqrt(np.mean(z_e**2)):.2f}; "
          f"transmitted {est_tr:.5e} +- {sd_tr:.1e} vs SMC {ref_tr:.5e} +- {sdtr_ref:.1e} (z {z_tr:+.2f})")
    out = dict(args=vars(args), history=history, floor=float(np.mean(masses)),
               r_exact=r_exact,
               t_rmc=t_rmc, t_res=t_res_total, t_transport=t_tr_total, t_update=t_update,
               est_z=est_z.tolist(), sd_z=sd_z.tolist(), ref_z=ref_z.tolist(),
               sdz_ref=sdz_ref.tolist(), est_e=est_e.tolist(), sd_e=sd_e.tolist(),
               ref_e=ref_e.tolist(), sde_ref=sde_ref.tolist(), est_tr=est_tr, sd_tr=sd_tr,
               ref_tr=ref_tr, sdtr_ref=sdtr_ref, N=N, N_ref=N_ref)
    with open(f"{name}.json", "w") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
