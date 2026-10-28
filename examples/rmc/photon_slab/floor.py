"""
Residual floor of the SX trial built from the projected emission density of an SMC
reference (writeups/photon/photon_slab_sx.tex, Sec. "Floor"):

    MCDC_LIB=<hdf5lib-electrons> python floor.py results/smc_T12 --cells 5 10 20 40 --orders 0 1 3 7

For each (cells K, Legendre order L): Q~ = Pi K' psi_SMC, then ||r||_1 of r = K' psi~ - Q~
by scrambled Sobol sampling of (z, ln E, mu) over [0, T] x [E_min, E0) x [-1, 1], plus the
coherent E0-line emission (a residual delta at E0, outside the continuum trial).
eps = ||r||_1 / M with M the collisions per incident photon (uncollided + in-window).
"""

import argparse
import json
import math
import time

import h5py
import numpy as np
from scipy.stats import qmc

from model import E_MIN, grids
from physics import Data, sigma_prime
from projection import Projector
from sx import line_many, residual_many


def load(name):
    with h5py.File(f"{name}.h5", "r") as f:
        g = f["tallies/fine"]
        mean = g["flux/mean"][()]  # (mu, energy, z), last energy bin = E0 line
        sd = g["flux/sdev"][()]
        zf = g["grid/z"][()]
        T = zf[-1]
        E_edges = g["grid/energy"][()]
        tr = f["tallies/transmitted/current-net/mean"][()]
        rf = f["tallies/reflected/current-net/mean"][()]
    E0 = E_edges[-1] / (1.0 + 1.0e-7)
    fine = np.transpose(mean[:, :-1, :], (2, 1, 0))  # [z, e, mu]
    fine_sd = np.transpose(sd[:, :-1, :], (2, 1, 0))
    return T, E0, fine, fine_sd, tr, rf


def collisions(T, E0, fine, ef, tabs):
    """Collisions per incident photon: uncollided (1 - transmission) + in-window collided."""
    grid, inc, pe, pp, coh, E_tab, Pf, mu_q, u_w = tabs
    s0 = sigma_prime(E0, *tabs[:7])
    x, w = np.polynomial.legendre.leggauss(64)
    mu = 0.5 * (x + 1.0)
    trans = np.sum(0.5 * w * 2.0 * mu * np.exp(-s0 * T / mu))
    centres = np.sqrt(ef[:-1] * ef[1:])
    sig = np.array([sigma_prime(E, *tabs[:7]) for E in centres])
    return 1.0 - trans, float(np.einsum("zej,e->", fine, sig))


def floor_norm(coef, zed, eg, L, E0, T, tabs, N_power, R, seed):
    """||r||_1 (continuum) and the E0-line mass, mean and standard error over R scrambles."""
    span = math.log(E0 / E_MIN)
    cont, line = [], []
    for r in range(R):
        u = qmc.Sobol(3, scramble=True, seed=seed + r).random_base2(N_power)
        pts = np.empty_like(u)
        pts[:, 0] = u[:, 0] * T
        pts[:, 1] = E_MIN * np.exp(u[:, 1] * span)
        pts[:, 2] = 2.0 * u[:, 2] - 1.0
        out = np.empty(len(pts))
        residual_many(pts, coef, zed, eg, L, E0, tabs, out)
        # density of the point: 1 / (T * 2 * E * span)
        cont.append(np.mean(np.abs(out) * T * 2.0 * pts[:, 1] * span))
        out2 = np.empty(len(pts))
        line_many(pts, E0, tabs, out2)
        line.append(np.mean(np.abs(out2)) * T * 2.0)
    cont, line = np.array(cont), np.array(line)
    return (cont.mean(), cont.std(ddof=1) / math.sqrt(R), line.mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="+", help="SMC reference(s); several are averaged")
    parser.add_argument("--tag", default="")
    parser.add_argument("--cells", type=int, nargs="+", default=[5, 10, 20, 40])
    parser.add_argument("--orders", type=int, nargs="+", default=[0, 1, 3, 7])
    parser.add_argument("--G", type=int, default=20)
    parser.add_argument("--N-power", type=int, default=11)
    parser.add_argument("--R", type=int, default=4)
    args = parser.parse_args()

    loaded = [load(n) for n in args.name]
    T, E0 = loaded[0][0], loaded[0][1]
    fine = np.mean([d[2] for d in loaded], axis=0)
    zf, ef, mf = grids(T, E0)
    tabs = Data().arrays()
    stride = (len(ef) - 1) // args.G
    eg = ef[::stride]
    M_unc, M_col = collisions(T, E0, fine, ef, tabs)
    M = M_unc + M_col
    print(f"T = {T:g} cm, E0 = {E0:.4g} eV, M = {M:.4f} (uncollided {M_unc:.4f}, "
          f"collided in window {M_col:.4f})", flush=True)
    rows = []
    for K in args.cells:
        zed = zf[:: (len(zf) - 1) // K]
        for L in args.orders:
            proj = Projector(zf, ef, mf, zed, eg, L, E0, tabs)
            coef = proj.coefficients(proj.moments(fine))
            t = time.perf_counter()
            r1, r1_sd, line = floor_norm(coef, zed, eg, L, E0, T, tabs, args.N_power, args.R, 7)
            dt = time.perf_counter() - t
            q1 = float(np.sum(np.abs(proj.moments(fine)[:, :, 0])))  # emission into window
            rows.append(dict(K=K, L=L, G=args.G, r1=r1, r1_sd=r1_sd, line=line, M=M,
                             eps=(r1 + line) / M, Q1=q1, time=dt))
            print(f"K={K:3d} L={L:2d}: ||r||_1 = {r1:.4e} +- {r1_sd:.1e} (+ E0 line {line:.1e}); "
                  f"eps = {(r1 + line) / M:.4f}; ||Q||_1 = {q1:.4e}  [{dt:.1f}s]", flush=True)
    with open(f"{args.name[0]}_floor_G{args.G}{args.tag}.json", "w") as f:
        json.dump(dict(T=T, E0=E0, M=M, M_uncollided=M_unc, M_collided=M_col, rows=rows), f,
                  indent=1)


if __name__ == "__main__":
    main()
