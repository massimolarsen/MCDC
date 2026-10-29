"""
Does RMC help a thermal radiative transfer (TRT) solver that feeds a high-order finite-element
(FE) material/hydro field? 1D slab, gray, one linearized (IMC-like) time step:

    mu dI/dx + sigma_t I = c sigma_t phi / 2 + S(x) / 2,   phi = int_-1^1 I dmu,  vacuum ends,

with S(x) the emission of a temperature front T(x) (S = (1 - c) sigma_t T^4 so that the thick
equilibrium is phi = T^4). The quantities a high-order material update needs are the flux
moments per element, phi_k(e) = int_e phi P_k(xi) dx, k = 0..3.

  SMC: sample S, analog transport, exact track-length Legendre moments.
  RMC (exponentially convergent, ECMC-style): discontinuous trial I~ = sum c[e,h,k,l] P_k(xi)
       Q_l(2|mu| - 1) per element e and half-range h (order p in x, q in mu); residual
       r = S/2 + c sigma_t phi~/2 - mu dI~/dx - sigma_t I~ (volume) and mu [I~] (faces),
       sampled exactly (piecewise-constant proposal on sub-cells, weight r / pdf); the same
       transport and tallies give the correction; iterations project it onto the trial;
       final passes give phi_k = int_e phi~ P_k + tallied correction (unbiased).
       Initial guess: the local equilibrium I = S / (2 sigma_t (1 - c)) projected (the
       stand-in for the previous time step's solution).

Errors are from R independent replicates; FOM_k = 1 / (var_k * time), compared at equal time.

    python ho_rmc_1d.py
"""

import argparse
import math
import time

import numpy as np
from numba import njit

KMAX = 3  # flux moments reported, P_0..P_3


@njit(cache=True)
def leg(x, n, out):
    out[0] = 1.0
    if n >= 1:
        out[1] = x
    for k in range(2, n + 1):
        out[k] = ((2 * k - 1) * x * out[k - 1] - (k - 1) * out[k - 2]) / k


@njit(cache=True)
def leg_int(x, n, out, tmp):
    """out[k] = int_{-1}^{x} P_k(t) dt (antiderivatives with Pi_k(-1) = 0)."""
    leg(x, n + 1, tmp)
    out[0] = x + 1.0
    for k in range(1, n + 1):
        out[k] = (tmp[k + 1] - tmp[k - 1]) / (2 * k + 1)


@njit(cache=True)
def transport(P, n, X, Ne, sig, c, seed, M):
    """
    Analog transport of n particles P[i] = (x, mu, w); exact track-length tallies
    M[e, h, k, l] += w int P_k(xi) Q_l(2|mu| - 1) ds over each segment (mu fixed per flight).
    """
    np.random.seed(seed)
    h_e = X / Ne
    nk = M.shape[2]
    nl = M.shape[3]
    a0 = np.empty(nk + 2)
    a1 = np.empty(nk + 2)
    tmp = np.empty(nk + 3)
    Ql = np.empty(nl + 1)
    for i in range(n):
        x, mu, w = P[i, 0], P[i, 1], P[i, 2]
        while True:
            d = -math.log(np.random.random()) / sig
            leg(2.0 * abs(mu) - 1.0, nl - 1, Ql)
            hh = 0 if mu > 0 else 1
            # fly distance d, crossing elements
            rem = d
            while rem > 0.0:
                e = min(max(int(x / h_e), 0), Ne - 1)
                if mu > 0:
                    xb = (e + 1) * h_e
                else:
                    xb = e * h_e
                    if x - xb < 1e-14 and e > 0:  # sitting on the lower face moving left
                        e -= 1
                        xb = e * h_e
                if mu > 0 and xb - x < 1e-14 and e < Ne - 1:
                    e += 1
                    xb = (e + 1) * h_e
                sb = (xb - x) / mu
                s = min(rem, sb)
                x1 = x + s * mu
                lo = e * h_e
                xi0 = 2.0 * (x - lo) / h_e - 1.0
                xi1 = 2.0 * (x1 - lo) / h_e - 1.0
                if abs(x1 - x) > 1e-13:
                    leg_int(xi0, nk - 1, a0, tmp)
                    leg_int(xi1, nk - 1, a1, tmp)
                    f = 0.5 * h_e / mu  # ds = dx / mu, dx = h/2 dxi
                    for k in range(nk):
                        ik = (a1[k] - a0[k]) * f
                        for l in range(nl):
                            M[e, hh, k, l] += w * ik * Ql[l]
                else:
                    leg(0.5 * (xi0 + xi1), nk - 1, tmp)
                    for k in range(nk):
                        for l in range(nl):
                            M[e, hh, k, l] += w * s * tmp[k] * Ql[l]
                x = x1
                rem -= s
                if rem > 0.0:
                    if (mu > 0 and x >= X - 1e-14) or (mu < 0 and x <= 1e-14):
                        rem = -1.0  # leaked
                        break
            if rem < -0.5:
                break
            if np.random.random() < c:
                mu = 2.0 * np.random.random() - 1.0
            else:
                break


@njit(cache=True)
def trial_val(coef, e, hh, xi, mu, p, q, Pk, Ql, dPk):
    """I~ and dI~/dxi at (xi, mu) in element e, half-range hh."""
    leg(xi, p, Pk)
    leg(2.0 * abs(mu) - 1.0, q, Ql)
    # derivative of Legendre: P'_k via recurrence
    dPk[0] = 0.0
    for k in range(1, p + 1):
        dPk[k] = k * Pk[k - 1] + xi * dPk[k - 1]
    v = 0.0
    dv = 0.0
    for k in range(p + 1):
        for l in range(q + 1):
            v += coef[e, hh, k, l] * Pk[k] * Ql[l]
            dv += coef[e, hh, k, l] * dPk[k] * Ql[l]
    return v, dv


@njit(cache=True)
def phi_trial(coef, e, xi, p, Pk):
    leg(xi, p, Pk)
    s = 0.0
    for hh in range(2):
        for k in range(p + 1):
            s += coef[e, hh, k, 0] * Pk[k]  # int over a half-range of Q_l = delta_l0
    return s


@njit(cache=True)
def vol_residual(coef, x, mu, X, Ne, sig, c, Tf, Tw, Tc, p, q, Pk, Ql, dPk):
    h_e = X / Ne
    e = min(max(int(x / h_e), 0), Ne - 1)
    xi = 2.0 * (x - e * h_e) / h_e - 1.0
    hh = 0 if mu > 0 else 1
    v, dv = trial_val(coef, e, hh, xi, mu, p, q, Pk, Ql, dPk)
    ph = phi_trial(coef, e, xi, p, Pk)
    S = source(x, sig, c, Tf, Tw, Tc)
    return 0.5 * S + 0.5 * c * sig * ph - mu * dv * 2.0 / h_e - sig * v


@njit(cache=True)
def source(x, sig, c, Tf, Tw, Tc):
    T = Tc + (1.0 - Tc) * 0.5 * (1.0 - math.tanh((x - Tf) / Tw))
    return (1.0 - c) * sig * T ** 4


@njit(cache=True)
def face_jump(coef, j, mu, Ne, p, q, Pk, Ql, dPk):
    """mu (I~_upwind - I~_downwind) at face j (x = j h), for direction mu."""
    if mu > 0:
        up = j - 1
        dn = j
    else:
        up = j
        dn = j - 1
    hh = 0 if mu > 0 else 1
    vu = 0.0
    if 0 <= up < Ne:
        vu, _ = trial_val(coef, up, hh, 1.0 if mu > 0 else -1.0, mu, p, q, Pk, Ql, dPk)
    vd = 0.0
    if 0 <= dn < Ne:
        vd, _ = trial_val(coef, dn, hh, -1.0 if mu > 0 else 1.0, mu, p, q, Pk, Ql, dPk)
    else:
        return 0.0  # outflow boundary: no residual
    return abs(mu) * (vu - vd)


@njit(cache=True)
def residual_table(coef, X, Ne, sig, c, Tf, Tw, Tc, p, q, nsx, nsm, mass_v, mass_f):
    """|r| x measure at sub-cell centres: volume (e, hh, ix, im) and faces (j, hh, im)."""
    h_e = X / Ne
    Pk = np.empty(p + 2)
    Ql = np.empty(q + 2)
    dPk = np.empty(p + 2)
    for e in range(Ne):
        for hh in range(2):
            for ix in range(nsx):
                x = e * h_e + (ix + 0.5) * h_e / nsx
                for im in range(nsm):
                    m = (im + 0.5) / nsm
                    mu = m if hh == 0 else -m
                    r = vol_residual(coef, x, mu, X, Ne, sig, c, Tf, Tw, Tc, p, q, Pk, Ql, dPk)
                    mass_v[e, hh, ix, im] = abs(r) * (h_e / nsx) * (1.0 / nsm)
    for j in range(Ne + 1):
        for hh in range(2):
            for im in range(nsm):
                m = (im + 0.5) / nsm
                mu = m if hh == 0 else -m
                mass_f[j, hh, im] = abs(face_jump(coef, j, mu, Ne, p, q, Pk, Ql, dPk)) / nsm


@njit(cache=True)
def sample_residual(coef, X, Ne, sig, c, Tf, Tw, Tc, p, q, nsx, nsm, cdf, nv, N, seed, P):
    """
    Draw N residual particles from the defensive sub-cell proposal (cdf over volume then face
    sub-cells, nv volume sub-cells); weight = r(point) / (pdf(point) N). Returns sum |w|.
    """
    np.random.seed(seed)
    h_e = X / Ne
    Pk = np.empty(p + 2)
    Ql = np.empty(q + 2)
    dPk = np.empty(p + 2)
    tot = cdf.shape[0]
    probs = np.empty(tot)
    probs[0] = cdf[0]
    for i in range(1, tot):
        probs[i] = cdf[i] - cdf[i - 1]
    for n in range(N):
        u = np.random.random()
        idx = np.searchsorted(cdf, u)
        idx = min(idx, tot - 1)
        pr = probs[idx]
        if idx < nv:
            e = idx // (2 * nsx * nsm)
            rr = idx % (2 * nsx * nsm)
            hh = rr // (nsx * nsm)
            rr = rr % (nsx * nsm)
            ix = rr // nsm
            im = rr % nsm
            x = e * h_e + (ix + np.random.random()) * h_e / nsx
            m = (im + np.random.random()) / nsm
            mu = m if hh == 0 else -m
            r = vol_residual(coef, x, mu, X, Ne, sig, c, Tf, Tw, Tc, p, q, Pk, Ql, dPk)
            pdf = pr / ((h_e / nsx) * (1.0 / nsm))
        else:
            k = idx - nv
            j = k // (2 * nsm)
            rr = k % (2 * nsm)
            hh = rr // nsm
            im = rr % nsm
            m = (im + np.random.random()) / nsm
            mu = m if hh == 0 else -m
            r = face_jump(coef, j, mu, Ne, p, q, Pk, Ql, dPk)
            pdf = pr / (1.0 / nsm)
            x = j * h_e + (1e-12 if mu > 0 else -1e-12)
        P[n, 0] = x
        P[n, 1] = mu
        P[n, 2] = r / (pdf * N)


@njit(cache=True)
def sample_source(N, X, sig, c, Tf, Tw, Tc, grid_cdf, grid_x, total, seed, P):
    np.random.seed(seed)
    dx = grid_x[1] - grid_x[0]
    for n in range(N):
        u = np.random.random()
        i = min(np.searchsorted(grid_cdf, u), grid_cdf.shape[0] - 1)
        x = grid_x[i] + np.random.random() * dx
        # exact weight: S(x) / pdf(x), pdf piecewise constant on the grid
        pr = grid_cdf[i] - (grid_cdf[i - 1] if i > 0 else 0.0)
        P[n, 0] = x
        P[n, 1] = 2.0 * np.random.random() - 1.0
        P[n, 2] = source(x, sig, c, Tf, Tw, Tc) / (pr / dx) / N


def project_equilibrium(X, Ne, sig, c, Tf, Tw, Tc, p, q):
    """Initial guess: L2 projection of I = S / (2 sigma_t (1 - c)) (isotropic) per element."""
    coef = np.zeros((Ne, 2, p + 1, q + 1))
    h_e = X / Ne
    xg, wg = np.polynomial.legendre.leggauss(16)
    for e in range(Ne):
        x = e * h_e + 0.5 * (xg + 1) * h_e
        f = np.array([source(xx, sig, c, Tf, Tw, Tc) for xx in x]) / (2 * sig * (1 - c))
        for k in range(p + 1):
            Pk = np.polynomial.legendre.legval(xg, np.eye(p + 1)[k])
            ck = (2 * k + 1) / 2 * np.sum(wg * f * Pk)
            coef[e, :, k, 0] = ck
    return coef


def run_smc(N, args, seed, grid):
    P = np.empty((N, 3))
    sample_source(N, args.X, args.sig, args.c, args.Tf, args.Tw, args.Tc, *grid, seed, P)
    M = np.zeros((args.Ne, 2, KMAX + 1, 1))
    transport(P, N, args.X, args.Ne, args.sig, args.c, seed + 1, M)
    return M[:, :, :, 0].sum(1)  # phi_k per element


def run_rmc(N_it, N_pass, n_it, args, seed):
    p, q, Ne = args.p, args.q, args.Ne
    coef = project_equilibrium(args.X, Ne, args.sig, args.c, args.Tf, args.Tw, args.Tc, p, q)
    nsx, nsm = args.nsx, args.nsm
    mass_v = np.zeros((Ne, 2, nsx, nsm))
    mass_f = np.zeros((Ne + 1, 2, nsm))
    h_e = args.X / Ne
    norm = ((2 * np.arange(p + 1) + 1)[:, None] * (2 * np.arange(q + 1) + 1)[None, :]) / h_e
    masses = []
    geo = (args.X, Ne, args.sig, args.c, args.Tf, args.Tw, args.Tc, p, q)

    def proposal():
        residual_table(coef, *geo, nsx, nsm, mass_v, mass_f)
        m = np.concatenate([mass_v.ravel(), mass_f.ravel()])
        tot = m.sum()
        pr = 0.5 * m / tot + 0.5 * (m > 0) / max((m > 0).sum(), 1)
        return np.cumsum(pr), mass_v.size, tot

    for it in range(n_it):
        cdf, nv, tot = proposal()
        masses.append(tot)
        P = np.empty((N_it, 3))
        sample_residual(coef, *geo, nsx, nsm, cdf, nv, N_it, seed + 17 * it, P)
        M = np.zeros((Ne, 2, max(p, KMAX) + 1, q + 1))
        transport(P, N_it, args.X, Ne, args.sig, args.c, seed + 17 * it + 1, M)
        coef = coef + M[:, :, :p + 1, :] * norm[None, None]
    cdf, nv, tot = proposal()
    masses.append(tot)
    P = np.empty((N_pass, 3))
    sample_residual(coef, *geo, nsx, nsm, cdf, nv, N_pass, seed + 999, P)
    M = np.zeros((Ne, 2, KMAX + 1, 1))
    transport(P, N_pass, args.X, Ne, args.sig, args.c, seed + 1000, M)
    corr = M[:, :, :, 0].sum(1)
    trial = np.zeros((Ne, KMAX + 1))
    for k in range(min(p, KMAX) + 1):
        trial[:, k] = coef[:, :, k, 0].sum(1) * h_e / (2 * k + 1)
    return trial + corr, masses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--X", type=float, default=1.0)
    ap.add_argument("--Ne", type=int, default=10)
    ap.add_argument("--sig", type=float, default=10.0, help="total (incl. time absorption)")
    ap.add_argument("--c", type=float, default=0.9, help="effective scattering ratio")
    ap.add_argument("--Tf", type=float, default=0.5, help="front position")
    ap.add_argument("--Tw", type=float, default=0.2, help="front width")
    ap.add_argument("--Tc", type=float, default=0.1, help="cold temperature")
    ap.add_argument("--p", type=int, default=2)
    ap.add_argument("--q", type=int, default=1)
    ap.add_argument("--nsx", type=int, default=16)
    ap.add_argument("--nsm", type=int, default=16)
    ap.add_argument("--N", type=int, default=20000, help="SMC histories per replicate")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--reps", type=int, default=24)
    args = ap.parse_args()

    grid_x = np.linspace(0, args.X, 4001)[:-1]
    Sg = np.array([source(x + 0.5 * (grid_x[1] - grid_x[0]), args.sig, args.c, args.Tf, args.Tw,
                          args.Tc) for x in grid_x])
    pr = Sg / Sg.sum()
    grid = (np.cumsum(pr), grid_x, None)
    grid = (grid[0], grid[1], 0.0)

    # warm-up compile
    run_smc(100, args, 1, grid)
    run_rmc(100, 100, 1, args, 1)

    # SMC replicates
    t = time.perf_counter()
    smc = np.array([run_smc(args.N, args, 1000 + 7 * r, grid) for r in range(args.reps)])
    t_smc = (time.perf_counter() - t) / args.reps
    # RMC replicates at about equal time: split histories between iterations and the pass
    N_it = max(args.N // (2 * max(args.iters, 1)), 500)
    N_pass = args.N // 2
    t = time.perf_counter()
    out = [run_rmc(N_it, N_pass, args.iters, args, 50000 + 101 * r) for r in range(args.reps)]
    t_rmc = (time.perf_counter() - t) / args.reps
    rmc = np.array([o[0] for o in out])
    masses = np.mean([o[1] for o in out], axis=0)

    ms, mr = smc.mean(0), rmc.mean(0)
    vs, vr = smc.var(0, ddof=1), rmc.var(0, ddof=1)
    z = (mr - ms) / np.sqrt(vs / args.reps + vr / args.reps)
    print(f"sig {args.sig} (element {args.sig * args.X / args.Ne:.1f} mfp), c {args.c}, front width "
          f"{args.Tw} (element {args.X / args.Ne}), trial p={args.p} q={args.q}")
    print(f"  residual mass by iteration (source mass {Sg.sum() * (grid_x[1] - grid_x[0]):.3g}): "
          + " ".join(f"{m:.3g}" for m in masses))
    print(f"  time per replicate: SMC {t_smc * 1e3:.1f} ms, RMC {t_rmc * 1e3:.1f} ms; "
          f"agreement rms z {np.sqrt(np.mean(z ** 2)):.2f}, max {np.abs(z).max():.2f}")
    for k in range(KMAX + 1):
        ok = np.abs(ms[:, k]) > 1e-8 * np.abs(ms[:, 0]).max()
        gain = (vs[ok, k] * t_smc) / (vr[ok, k] * t_rmc)
        print(f"  k={k}: FOM_RMC/FOM_SMC median {np.median(gain):9.2f} "
              f"[min {gain.min():8.2f}, max {gain.max():9.2f}] over {ok.sum()} elements; "
              f"SMC rel sd median {np.median(np.sqrt(vs[ok, k]) / np.abs(ms[ok, k])):.2e}")


if __name__ == "__main__":
    main()
