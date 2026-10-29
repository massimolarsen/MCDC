"""
Iterative RMC with a neural emission-density trial on the 0D resonance test
(examples/rmc/analytic_resonance: A = 1, sigma_s = 1, Breit-Wigner absorption at 30 eV,
unit source uniform on [E0 - delta, E0], window [1, E0]), with MC/DC as the transport
operator. Compared with the exact bin-averaged reference, the piecewise-constant RMC runs
and SMC stored in analytic_resonance/output.h5.

Trial (0D streaming-exact form): emission density Q~(E) = g_theta(u) / E with g_theta a
small MLP in lethargy u = ln(E0 / E); flux phi~ = (S + Q~) / Sigma_t. The trial actually
used is the piecewise-linear interpolant of the network on a fine node set (any trial is
valid; this one is evaluated exactly).
Residual (A = 1 isotropic COM elastic: f(E | E') = 1 / E' on [0, E']):
    r(E) = int_E^E0 phi~(E') / E' dE' - Q~(E)        (the source cancels exactly)
Iteration: sample r -> MC/DC transport -> tallied eps~ -> train g_theta on the target
K(phi~ + eps~) (least squares: the neural "projection") -> repeat. Then correction passes
at the frozen trial are averaged: phi^ = bin averages of phi~ + eps~ (unbiased).

    python rmc_neural.py --histories 2020 --iterations 30 --passes 20 --mode=numba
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
CASE = os.path.join(HERE, "..", "analytic_resonance")
sys.path.insert(0, CASE)
sys.path.insert(0, os.path.join(HERE, ".."))
import common  # noqa: E402
import input as case  # noqa: E402  (analytic_resonance/input.py)

E0, DELTA, E_MIN = case.E0, case.DELTA, case.E_MIN
SIGMA_A = case.sigma_a(case.DATA_ENERGY)  # MC/DC interpolates the table linearly

# ======================================================================================
# Fine node set, cross sections, exact residual of a piecewise-linear trial
# ======================================================================================


def nodes(N=20000, N_source=200):
    inside = case.DATA_ENERGY[(case.DATA_ENERGY > E_MIN) & (case.DATA_ENERGY < E0 - DELTA)]
    E = np.unique(np.concatenate([np.geomspace(E_MIN, E0 - DELTA, N),
                                  np.linspace(E0 - DELTA, E0, N_source), inside]))
    return E


GL_X, GL_W = np.polynomial.legendre.leggauss(4)


@njit(cache=True)
def _interp(x, xs, ys):
    i = min(max(np.searchsorted(xs, x, side="right") - 1, 0), xs.shape[0] - 2)
    t = (x - xs[i]) / (xs[i + 1] - xs[i])
    return ys[i] + t * (ys[i + 1] - ys[i])


@njit(cache=True)
def _g(E, En, Qn, data_E, data_sa):
    """phi~(E) = (S + Q~) / Sigma_t."""
    S = 1.0 / DELTA if E >= E0 - DELTA else 0.0
    sig = 1.0 + _interp(E, data_E, data_sa)
    return (S + _interp(E, En, Qn)) / sig


@njit(cache=True)
def _segment(a, b, En, Qn, data_E, data_sa):
    """int_a^b phi~(E') / E' dE' (4-point Gauss-Legendre; integrand smooth on a node interval)."""
    h = 0.5 * (b - a)
    m = 0.5 * (a + b)
    s = 0.0
    for q in range(4):
        x = m + h * GL_X[q]
        s += GL_W[q] * _g(x, En, Qn, data_E, data_sa) / x
    return h * s


@njit(cache=True)
def cumulative(En, Qn, data_E, data_sa):
    """C[i] = int_{E_i}^{E0} phi~ / E' dE' at the nodes."""
    n = En.shape[0]
    C = np.zeros(n)
    for i in range(n - 2, -1, -1):
        # split at the source edge so the integrand is smooth on every piece
        a, b = En[i], En[i + 1]
        if a < E0 - DELTA < b:
            C[i] = C[i + 1] + _segment(a, E0 - DELTA, En, Qn, data_E, data_sa) + _segment(
                E0 - DELTA, b, En, Qn, data_E, data_sa)
        else:
            C[i] = C[i + 1] + _segment(a, b, En, Qn, data_E, data_sa)
    return C


@njit(cache=True)
def residual_at(E, En, Qn, C, data_E, data_sa):
    i = min(max(np.searchsorted(En, E, side="right") - 1, 0), En.shape[0] - 2)
    return C[i + 1] + _segment(E, En[i + 1], En, Qn, data_E, data_sa) - _interp(E, En, Qn)


@njit(cache=True)
def sample_residual(N, En, Qn, C, mass, data_E, data_sa, seed, out):
    """N residual neutrons (E, w): interval ~ mass, E uniform in it, w = r / (N p)."""
    np.random.seed(seed)
    cdf = np.cumsum(mass)
    total = cdf[-1]
    for k in range(N):
        i = min(np.searchsorted(cdf, np.random.random() * total, side="right"), mass.shape[0] - 1)
        E = En[i] + np.random.random() * (En[i + 1] - En[i])
        p = mass[i] / total / (En[i + 1] - En[i])
        out[k, 0] = E
        out[k, 1] = residual_at(E, En, Qn, C, data_E, data_sa) / (N * p)


# ======================================================================================
# Small MLP in numpy (tanh, Adam): g_theta(u)
# ======================================================================================


class MLP:
    def __init__(self, width=32, n_fourier=4, seed=0):
        rng = np.random.default_rng(seed)
        self.K = n_fourier
        d_in = 1 + 2 * n_fourier
        self.p = [rng.normal(0, 1 / math.sqrt(d_in), (d_in, width)), np.zeros(width),
                  rng.normal(0, 1 / math.sqrt(width), (width, width)), np.zeros(width),
                  rng.normal(0, 1 / math.sqrt(width), (width, 1)), np.zeros(1)]
        self.m = [np.zeros_like(a) for a in self.p]
        self.v = [np.zeros_like(a) for a in self.p]
        self.t = 0
        self.scale = 1.0

    def features(self, x):
        k = np.arange(1, self.K + 1)
        return np.concatenate([x[:, None], np.sin(np.pi * k * x[:, None]),
                               np.cos(np.pi * k * x[:, None])], axis=1)

    def forward(self, x):
        W1, b1, W2, b2, W3, b3 = self.p
        f = self.features(x)
        h1 = np.tanh(f @ W1 + b1)
        h2 = np.tanh(h1 @ W2 + b2)
        return (h2 @ W3 + b3)[:, 0] * self.scale, (f, h1, h2)

    def train(self, x, y, steps=1500, lr=3e-3):
        """Least squares fit of g(x) to y (Adam, full batch)."""
        self.scale = max(float(np.max(np.abs(y))), 1e-300)
        yn = y / self.scale
        for s in range(steps):
            W1, b1, W2, b2, W3, b3 = self.p
            out, (f, h1, h2) = self.forward(x)
            d = 2.0 * (out / self.scale - yn) / len(x)
            gW3 = h2.T @ d[:, None]
            gb3 = np.array([d.sum()])
            dh2 = (d[:, None] @ W3.T) * (1 - h2 ** 2)
            gW2 = h1.T @ dh2
            gb2 = dh2.sum(axis=0)
            dh1 = (dh2 @ W2.T) * (1 - h1 ** 2)
            gW1 = f.T @ dh1
            gb1 = dh1.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2, gW3, gb3]
            self.t += 1
            rate = lr * (0.3 ** (s / steps))
            for i, g in enumerate(grads):
                self.m[i] = 0.9 * self.m[i] + 0.1 * g
                self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
                mh = self.m[i] / (1 - 0.9 ** self.t)
                vh = self.v[i] / (1 - 0.999 ** self.t)
                self.p[i] -= rate * mh / (np.sqrt(vh) + 1e-12)
        out, _ = self.forward(x)
        return float(np.sqrt(np.mean((out - y) ** 2)) / self.scale)


# ======================================================================================
# MC/DC transport of banked residual neutrons
# ======================================================================================


@njit(cache=True)
def _splitmix(z):
    z = (z + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return z ^ (z >> np.uint64(31))


def make_fill_bank():
    import mcdc.numba_types as type_
    import mcdc.transport.particle_bank as particle_bank_module

    @njit
    def fill_bank(particles, n, seed, program):
        np.random.seed(seed)
        container = np.zeros(1, type_.particle_data)
        particle = container[0]
        for i in range(n):
            particle["x"] = np.random.random() - 0.5
            particle["y"] = np.random.random() - 0.5
            particle["z"] = np.random.random()
            particle["t"] = 0.0
            mu = 2.0 * np.random.random() - 1.0
            phi = 2.0 * math.pi * np.random.random()
            s = math.sqrt(1.0 - mu * mu)
            particle["ux"] = s * math.cos(phi)
            particle["uy"] = s * math.sin(phi)
            particle["uz"] = mu
            particle["E"] = particles[i, 0]
            particle["w"] = particles[i, 1]
            particle["particle_type"] = 0
            particle["rng_seed"] = _splitmix(np.uint64(seed) * np.uint64(1000003) + np.uint64(i))
            particle_bank_module.bank_source_particle(container, program)

    return fill_bank


class Transport:
    def __init__(self, capacity, edges_fine, edges_ref):
        import mcdc
        from mcdc.main import prepare

        simulation, _ = case.make_model()
        s = simulation.settings
        s.N_particle = capacity // 2
        s.N_batch = 1
        s.use_source_bank = True
        s.use_neutron_energy_window = True
        s.neutron_energy_min = E_MIN
        s.neutron_energy_max = E0
        s.use_progress_bar = False
        s.output_name = os.path.join(HERE, "results", "tmp")
        self.t_fine = mcdc.Tally(name="fine", scores=["flux"], energy=edges_fine)
        self.t_ref = mcdc.Tally(name="ref", scores=["flux"], energy=edges_ref)
        simulation.set_tallies([self.t_fine, self.t_ref])
        simulation.compile()
        self.container, self.data = prepare(simulation)
        self.program = self.container[0]
        self.fill_bank = make_fill_bank()

    def run(self, particles, n, seed):
        import mcdc.transport.particle_bank as particle_bank_module
        import mcdc.transport.simulation as simulation_module
        import mcdc.transport.tally as tally_module

        program, data = self.program, self.data
        particle_bank_module.set_bank_size(program["bank_source"], 0)
        self.fill_bank(particles, n, seed, program)
        program["settings"]["N_particle"] = n
        tally_module.closeout.reset_statistics(program, data)
        simulation_module.fixed_source_simulation(self.container, data)
        out = []
        for t in (self.t_fine, self.t_ref):
            rec = program["tallies"][t.ID]
            off = rec["bin_mean_offset"]
            out.append(data[off:off + rec["bin_length"]].copy() * n)
        return out


# ======================================================================================
# Driver
# ======================================================================================


def bin_averages(edges, En, Qn, data_E, data_sa):
    """Exact bin averages of phi~ (piecewise on the nodes; 4-point GL per node interval)."""
    out = np.zeros(len(edges) - 1)
    for g in range(len(edges) - 1):
        a, b = edges[g], edges[g + 1]
        pts = np.unique(np.concatenate([[a, b], En[(En > a) & (En < b)]]))
        s = 0.0
        for lo, hi in zip(pts[:-1], pts[1:]):
            x = 0.5 * (lo + hi) + 0.5 * (hi - lo) * GL_X
            s += 0.5 * (hi - lo) * np.sum(GL_W * np.array([_g(e, En, Qn, data_E, data_sa) for e in x]))
        out[g] = s / (b - a)
    return out


def bin_fit(edges, En, target, order):
    """L2(dE) projection of the target onto Legendre polynomials of order <= `order` per bin."""
    Q = np.zeros_like(target)
    g = np.clip(np.searchsorted(edges, En, side="right") - 1, 0, len(edges) - 2)
    w = np.gradient(En)  # node weights ~ dE
    resid = 0.0
    for b in range(len(edges) - 1):
        k = g == b
        if k.sum() <= order:
            continue
        x = (2 * En[k] - edges[b] - edges[b + 1]) / (edges[b + 1] - edges[b])
        V = np.polynomial.legendre.legvander(x, order)
        sw = np.sqrt(w[k])
        c, *_ = np.linalg.lstsq(V * sw[:, None], target[k] * sw, rcond=None)
        Q[k] = V @ c
    rel = float(np.sqrt(np.sum(w * (Q - target) ** 2) / np.sum(w * target ** 2)))
    return Q, rel


def k_of_binned(edges, eps, En):
    """K eps at the nodes for eps piecewise constant on edges: int_E^E0 eps / E' dE'."""
    seg = eps * np.log(edges[1:] / edges[:-1])  # full-bin integrals of eps / E'
    tail = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])  # from edge g to E0
    g = np.clip(np.searchsorted(edges, En, side="right") - 1, 0, len(eps) - 1)
    return tail[g + 1] + eps[g] * np.log(edges[g + 1] / np.maximum(En, edges[g]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--histories", type=int, default=2020)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--passes", type=int, default=20)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--basis", default="neural", choices=["neural", "flat", "quadratic"],
                        help="trial emission density: MLP, or per-bin polynomial (order 0 / 2) on G=100")
    parser.add_argument("--name", default="results/neural_G100")
    args, _ = parser.parse_known_args()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    common.use_library(os.path.join(CASE, "data"))

    En = nodes()
    U = math.log(E0 / E_MIN)
    u_nodes = np.log(E0 / En)
    x_nodes = 2.0 * u_nodes / U - 1.0
    data_E, data_sa = case.DATA_ENERGY.astype(float), SIGMA_A.astype(float)
    edges_ref = common.narrow_source_grid(E_MIN, E0, DELTA, 100)
    edges_fine = common.narrow_source_grid(E_MIN, E0, DELTA, 400)
    with h5py.File(os.path.join(CASE, "output.h5"), "r") as f:
        ref = f["reference/G100"][()]
        prev = {P: common.scalar_flux(f[f"rmc/G100_P{P}/psi_history"][()])[:, 0, :] for P in (20, 100)}
        prev_t = {P: f[f"rmc/G100_P{P}/time_iteration"][()] for P in (20, 100)}
        smc = {N: (common.scalar_flux(f[f"smc/G100_N{N}/psi"][()])[0],
                   common.scalar_flux(f[f"smc/G100_N{N}/psi_sdev"][()] ** 2) [0] ** 0.5,
                   float(f[f"smc/G100_N{N}"].attrs["time"]))
               for N in (1000, 10000, 100000, 1000000)}
    collided = slice(0, 100)

    def errors(phi):
        rel = (phi[collided] - ref[collided]) / ref[collided]
        low = slice(0, 40)  # lowest 40% of the bins, as [N]
        return float(np.sqrt(np.mean(rel ** 2))), float(np.max(np.abs(rel[low])))

    N = args.histories
    transport = Transport(2 * N + 16, edges_fine, edges_ref)
    particles = np.empty((2 * N + 16, 2))
    net = MLP(width=args.width)
    Qn = np.zeros_like(En)
    lethargy = np.diff(np.log(En))

    # warm-up compile
    C = cumulative(En, Qn, data_E, data_sa)
    sample_residual(4, En, Qn, C, np.ones(len(En) - 1), data_E, data_sa, 1, particles)
    transport.run(particles, 4, 1)

    def correction(Qn, seed):
        t = time.perf_counter()
        C = cumulative(En, Qn, data_E, data_sa)
        r_nodes = C - Qn
        r_mid = 0.5 * np.abs(r_nodes[:-1] + r_nodes[1:]) * np.diff(En)
        rmass = float(r_mid.sum())
        mass = 0.9 * r_mid / max(rmass, 1e-300) + 0.1 * lethargy / lethargy.sum()
        sample_residual(N, En, Qn, C, mass, data_E, data_sa, seed, particles)
        t_res = time.perf_counter() - t
        t = time.perf_counter()
        fine, coarse = transport.run(particles, N, seed)
        t_tr = time.perf_counter() - t
        return C, fine / np.diff(edges_fine), coarse / np.diff(edges_ref), rmass, t_res, t_tr

    history, t_total = [], 0.0
    for n in range(args.iterations):
        C, eps_f, eps_r, rmass, t_res, t_tr = correction(Qn, 100 + n)
        estimate = bin_averages(edges_ref, En, Qn, data_E, data_sa) + eps_r
        t = time.perf_counter()
        # Target emission density K(phi~ + eps~) at the nodes; fit g = E Q on a subsample
        target = C + k_of_binned(edges_fine, eps_f, En)
        sub = np.unique(np.linspace(0, len(En) - 1, 3000).astype(int))
        if args.basis == "neural":
            fit = net.train(x_nodes[sub], (En * target)[sub], steps=1500 if n == 0 else 600)
            Qn = net.forward(x_nodes)[0] / En
        else:
            Qn, fit = bin_fit(edges_ref, En, target, 0 if args.basis == "flat" else 2)
        t_fit = time.perf_counter() - t
        t_total += t_res + t_tr + t_fit
        rms, linf = errors(estimate)
        history.append(dict(iteration=n, residual_mass=rmass, rms=rms, linf_low=linf,
                            fit=fit, t_res=t_res, t_transport=t_tr, t_fit=t_fit))
        print(f"iter {n:2d}: ||r||_1 {rmass:.3e}  estimate rms {rms:.2e} Linf(low40%) {linf:.2e}  "
              f"fit {fit:.1e}  (res {t_res:.2f}s, transport {t_tr:.2f}s, fit {t_fit:.2f}s)", flush=True)

    passes = []
    for k in range(args.passes):
        C, eps_f, eps_r, rmass, t_res, t_tr = correction(Qn, 10000 + k)
        t_total += t_res + t_tr
        passes.append(eps_r)
    passes = np.array(passes)
    trial = bin_averages(edges_ref, En, Qn, data_E, data_sa)
    final = trial + passes.mean(axis=0)
    final_sd = passes.std(axis=0, ddof=1) / math.sqrt(len(passes))
    rms, linf = errors(final)
    z = (final[collided] - ref[collided]) / final_sd[collided]
    print(f"neural final: rms {rms:.2e}, Linf(low40%) {linf:.2e}, z vs exact rms "
          f"{np.sqrt(np.mean(z ** 2)):.2f} max {np.max(np.abs(z)):.2f}; floor ||r||_1 {rmass:.3e}; "
          f"time {t_total:.1f}s, histories {N * (args.iterations + args.passes)}")
    for P in (20, 100):
        e = [errors(phi) for phi in prev[P]]
        print(f"previous RMC G100 P{P}: final rms {e[-1][0]:.2e} Linf(low40%) {e[-1][1]:.2e}; "
              f"best rms {min(x[0] for x in e):.2e}; iteration time {np.sum(prev_t[P]):.1f}s "
              f"(+ precompute), histories {P * 101 * len(prev[P])}")
    for Nh, (phi, sd, wall) in smc.items():
        print(f"SMC N={Nh:.0e}: rms {errors(phi)[0]:.2e} Linf(low40%) {errors(phi)[1]:.2e}  ({wall:.1f}s)")
    with open(os.path.join(HERE, f"{args.name}.json"), "w") as f:
        json.dump(dict(args=vars(args), history=history, final=final.tolist(),
                       final_sd=final_sd.tolist(), ref=ref.tolist(), t_total=t_total),
                  f, indent=1, default=float)


if __name__ == "__main__":
    main()
