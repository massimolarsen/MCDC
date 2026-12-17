"""
Screen of trial spaces for 3D RMC in 2D one-group "flatland" transport (directions on the
unit circle, isotropic scattering): the floor r/q of the ideal projection of a reference
solution onto each trial space, split into volume and face-jump parts, and M.

   floor r/q = ||q + K psi~ - L psi~||_1 / ||q||_1,  psi~ = Pi psi_ref,
   L = Omega . grad + Sigma_t,  K psi = c Sigma_t phi / (2 pi),  phi = int psi dtheta.

Predicted FOM vs SMC (NOTES.md secs. 17-19): 0.35 (q/r)^2 / (cost per residual particle /
cost per SMC history); local trials ~1.5, streaming-exact with inner rays 160-330.

Trial spaces, per trial cell and discrete direction (coefficients fitted by least squares):
  DGp     total-degree-p polynomial in the cell
  ENRp    DGp + exp(-Sigma s), s = distance to the cell's inflow boundary along -Omega
  LCp     local exact solutions: inflow modes P_m(t) exp(-Sigma s), m <= p, on each inflow
          face (t = entry point along the face), plus the exact particular solutions for
          sources of total degree <= p (Trefftz + particular; p = 1 is the linear-
          characteristic cell solution)
  SHAPE   one function: the exact cell solution with the inflow and flat source of a cheap
          coarse solve on the trial mesh (diamond difference), the coefficient left free
  SHAPE+DG0  that plus a constant
  SXp     (hybrid, global) psi~ = T^-1 (q + Q~), Q~ = Pi_p (K psi_ref) per trial cell,
          T^-1 by a fine sweep: only a volume residual K psi~ - Q~

    python screen2d.py [--fine 192] [--dirs 32]
"""

import argparse
import json
import math
import os
import time

import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
RCOND = None  # least-squares cutoff (truncated SVD); --rcond
QUAD = None  # --quad L: coefficients shared by the directions of a quadrant, times P_l(t), l <= L,
#              t in [-1, 1] the angle within the quadrant (the 3D code's per-octant coefficients)
MODES = None  # --modes r: coefficients shared by all directions, times r global angular modes
#               V_k(Omega) (left singular vectors of the reference psi[d, x]): low-rank trial
FACE_LOG = []  # (contribution, axis, direction, i, j) of the last floor_local call

# ======================================================================================
# Problems: material maps on [0, L]^2, aligned with an 8 x 8 trial mesh
# ======================================================================================


def problem(name, N):
    """(L, sigma_t[N, N], c[N, N], q[N, N], boundary) with q per unit area (isotropic)."""
    if name == "pin":
        L = 4.0
        x = (np.arange(N) + 0.5) * L / N
        X, Y = np.meshgrid(x, x, indexing="ij")
        fuel = (X > 1) & (X < 3) & (Y > 1) & (Y < 3)
        sig = np.where(fuel, 1.0, 1.5)
        c = np.where(fuel, 0.6, 0.95)
        q = np.where(fuel, 1.0, 0.0)
        return L, sig, c, q, "reflective"
    if name == "duct":
        L = 8.0
        x = (np.arange(N) + 0.5) * L / N
        X, Y = np.meshgrid(x, x, indexing="ij")
        src = (X < 1) & (Y < 1)
        duct = ((X > 1) & (X < 2) & (Y < 6)) | ((Y > 5) & (Y < 6) & (X > 1))
        sig = np.where(duct, 0.05, 2.0)
        sig = np.where(src, 1.0, sig)
        c = np.where(duct, 0.5, 0.8)
        c = np.where(src, 0.5, c)
        q = np.where(src, 1.0, 0.0)
        return L, sig, c, q, "vacuum"
    if name == "thick":
        L = 6.0
        sig = np.ones((N, N))
        c = np.full((N, N), 0.9)
        q = np.ones((N, N))
        return L, sig, c, q, "vacuum"
    raise ValueError(name)


def directions(n):
    theta = (np.arange(n) + 0.5) * 2 * math.pi / n
    return np.cos(theta), np.sin(theta), np.full(n, 2 * math.pi / n)


def mirror_index(ux, uy):
    """Index of the direction reflected in x (flip ux) and in y (flip uy)."""
    n = len(ux)
    fx = np.array([np.argmin((ux + ux[d]) ** 2 + (uy - uy[d]) ** 2) for d in range(n)])
    fy = np.array([np.argmin((ux - ux[d]) ** 2 + (uy + uy[d]) ** 2) for d in range(n)])
    return fx, fy


# ======================================================================================
# Diamond-difference sweeps (reference and cheap solve)
# ======================================================================================


@njit(cache=True)
def sweep(ux, uy, h, sig, src, bx, by, psi, ox, oy):
    """
    One DD sweep of every direction with source src[d, i, j] (per unit angle) and incoming
    boundary face fluxes bx[d, j] (x faces) and by[d, i] (y faces). Returns cell averages
    psi[d, i, j] and outgoing boundary fluxes ox[d, j], oy[d, i].
    """
    nd = ux.shape[0]
    N = sig.shape[0]
    for d in range(nd):
        ax = 2.0 * abs(ux[d]) / h
        ay = 2.0 * abs(uy[d]) / h
        irange = range(N) if ux[d] > 0 else range(N - 1, -1, -1)
        jrange = range(N) if uy[d] > 0 else range(N - 1, -1, -1)
        fy = np.empty(N)
        for i in range(N):
            fy[i] = by[d, i]
        for j in jrange:
            fx = bx[d, j]
            for i in irange:
                pc = (src[d, i, j] + ax * fx + ay * fy[i]) / (sig[i, j] + ax + ay)
                if pc < 0.0:
                    pc = 0.0
                fx_out = 2.0 * pc - fx
                fy_out = 2.0 * pc - fy[i]
                fx = fx_out if fx_out > 0.0 else 0.0
                fy[i] = fy_out if fy_out > 0.0 else 0.0
                psi[d, i, j] = pc
            ox[d, j] = fx
        for i in range(N):
            oy[d, i] = fy[i]


def solve_sn(L, sig, c, q, boundary, ux, uy, w, extra=None, tol=1e-10, max_it=5000):
    """Source iteration: psi[d, i, j]; `extra` an additional fixed source per unit angle."""
    N = sig.shape[0]
    nd = len(ux)
    h = L / N
    psi = np.zeros((nd, N, N))
    phi = np.zeros((N, N))
    bx = np.zeros((nd, N))
    by = np.zeros((nd, N))
    ox = np.zeros((nd, N))
    oy = np.zeros((nd, N))
    fx, fy = mirror_index(ux, uy)
    for it in range(max_it):
        src = np.broadcast_to((c * sig * phi + q) / (2 * math.pi), (nd, N, N)).copy()
        if extra is not None:
            src += extra
        sweep(ux, uy, h, sig, src, bx, by, psi, ox, oy)
        new = np.tensordot(w, psi, axes=1)
        if boundary == "reflective":
            bx = ox[fx].copy()
            by = oy[fy].copy()
        change = np.max(np.abs(new - phi)) / max(np.max(np.abs(new)), 1e-300)
        phi = new
        if change < tol:
            break
    return psi, phi, it


# ======================================================================================
# Trial-space basis functions on a trial cell, for one direction
# ======================================================================================


def leg(n, x):
    return [np.ones_like(x), x, 1.5 * x * x - 0.5][n]


def monomials(p):
    return [(a, b) for a in range(p + 1) for b in range(p + 1 - a)]


def J(n_max, s, sig):
    """J_n(s) = int_0^s t^n e^{-sig t} dt (vectorized; series for small sig s)."""
    out = []
    x = sig * s
    small = x < 0.5
    e = np.exp(-x)
    J0 = np.where(small, 0.0, -np.expm1(-x) / np.where(small, 1.0, sig))
    Jn = [J0]
    for n in range(1, n_max + 1):
        Jn.append(np.where(small, 0.0, (n * Jn[-1] - s ** n * e) / np.where(small, 1.0, sig)))
    for n in range(n_max + 1):
        series = np.zeros_like(s)
        term = np.ones_like(s)
        for m in range(30):
            if m > 0:
                term = term * (-x) / m
            series = series + term / (n + m + 1)
        out.append(np.where(small, s ** (n + 1) * series, Jn[n]))
    return out


def cell_geometry(X, Y, x0, x1, y0, y1, ux, uy):
    """s (distance back to the inflow boundary), entry face (0: x face, 1: y face), t."""
    sx = (X - x0) / ux if ux > 0 else (x1 - X) / (-ux)
    sy = (Y - y0) / uy if uy > 0 else (y1 - Y) / (-uy)
    face = np.where(sx < sy, 0, 1)
    s = np.minimum(sx, sy)
    ye = Y - uy * s  # entry point
    xe = X - ux * s
    t = np.where(face == 0, (2 * ye - y0 - y1) / (y1 - y0), (2 * xe - x0 - x1) / (x1 - x0))
    return s, face, t


def basis(kind, p, X, Y, x0, x1, y0, y1, ux, uy, sig, shape=None):
    """
    (B[k, n], LB[k, n]): basis functions and L applied to them at the points X, Y (n points),
    L = Omega . grad + sig.
    """
    xi = (2 * X - x0 - x1) / (x1 - x0)
    eta = (2 * Y - y0 - y1) / (y1 - y0)
    ax, ay = 2 * ux / (x1 - x0), 2 * uy / (y1 - y0)
    B, LB = [], []
    if kind in ("DG", "ENR"):
        for a, b in monomials(p):
            f = xi ** a * eta ** b
            df = (a * xi ** max(a - 1, 0) * eta ** b * ax if a else 0) + \
                 (b * xi ** a * eta ** max(b - 1, 0) * ay if b else 0)
            B.append(f)
            LB.append(df + sig * f)
    if kind in ("ENR", "LC"):
        s, face, t = cell_geometry(X, Y, x0, x1, y0, y1, ux, uy)
        e = np.exp(-sig * s)
        if kind == "ENR":
            B.append(e)
            LB.append(np.zeros_like(e))
        else:
            for f in (0, 1):
                for m in range(p + 1):
                    B.append(np.where(face == f, leg(m, t) * e, 0.0))
                    LB.append(np.zeros_like(e))
            # particular solutions for sources xi^a eta^b (zero inflow): L psi_p = source
            s_ = s
            Jn = J(2, s_, sig)
            for a, b in monomials(p):
                # xi(x - s' Omega) = xi - ax s', eta(x - s' Omega) = eta - ay s'
                coeff = {}
                for i in range(a + 1):
                    for j in range(b + 1):
                        c_ = (math.comb(a, i) * math.comb(b, j) * xi ** (a - i) * (-ax) ** i
                              * eta ** (b - j) * (-ay) ** j)
                        coeff[i + j] = coeff.get(i + j, 0.0) + c_
                val = sum(cf * Jn[n] for n, cf in coeff.items())
                B.append(val)
                LB.append(xi ** a * eta ** b)
    if kind in ("SHAPE", "SHAPE0"):
        s, face, t = cell_geometry(X, Y, x0, x1, y0, y1, ux, uy)
        e = np.exp(-sig * s)
        inflow_x, inflow_y, S = shape  # face-average inflows and flat source per unit angle
        inflow = np.where(face == 0, inflow_x, inflow_y)
        B.append(inflow * e + S / sig * (1 - e))
        LB.append(np.full_like(e, S))
        if kind == "SHAPE0":
            B.append(np.ones_like(e))
            LB.append(np.full_like(e, sig))
    return np.array(B), np.array(LB)


# ======================================================================================
# Floor of the ideal projection
# ======================================================================================


def floor_local(kind, p, prob, ref, K, ux, uy, w, coarse=None):
    """Volume and face residual masses / ||q||, and the number of basis functions."""
    L, sig, c, q, boundary = prob
    psi, phi = ref
    N = sig.shape[0]
    nf = N // K
    h = L / N
    H = L / K
    nd = len(ux)
    xc = (np.arange(N) + 0.5) * h
    coefs = {}
    trial = np.zeros_like(psi)
    Lpsi = np.zeros_like(psi)
    nb = 0
    face_pts = (np.arange(nf) + 0.5) / nf  # along a trial face, fraction of H
    # Store per-cell coefficient fits and evaluate on faces
    fits = {}
    for I in range(K):
        for Jc in range(K):
            sl = (slice(I * nf, (I + 1) * nf), slice(Jc * nf, (Jc + 1) * nf))
            X, Y = np.meshgrid(xc[sl[0]], xc[sl[1]], indexing="ij")
            x0, x1, y0, y1 = I * H, (I + 1) * H, Jc * H, (Jc + 1) * H
            s_cell = sig[I * nf, Jc * nf]
            if QUAD is not None or MODES is not None:
                if MODES is not None:
                    groups = [np.arange(nd)]

                    def afac(d):
                        return list(MODES[d])
                else:
                    th = np.arctan2(uy, ux)
                    quad = np.floor((th + math.pi) / (0.5 * math.pi)).astype(int).clip(0, 3)
                    tq = 2.0 * ((th + math.pi) / (0.5 * math.pi) - quad) - 1.0
                    groups = [np.nonzero(quad == qd)[0] for qd in range(4)]

                    def afac(d):
                        return [leg(l, tq[d]) for l in range(QUAD + 1)]
                for ds in groups:
                    rows_B, rows_L, tgt = [], [], []
                    for d in ds:
                        Bf, LBf = basis(kind, p, X.ravel(), Y.ravel(), x0, x1, y0, y1, ux[d],
                                        uy[d], s_cell, None)
                        Pl = afac(d)
                        rows_B.append(np.concatenate([Pl[l] * Bf for l in range(len(Pl))]))
                        rows_L.append(np.concatenate([Pl[l] * LBf for l in range(len(Pl))]))
                        tgt.append(psi[d][sl].ravel())
                    Bq = np.concatenate(rows_B, axis=1)  # (nb (L+1), points x dirs)
                    coef, *_ = np.linalg.lstsq(Bq.T, np.concatenate(tgt), rcond=RCOND)
                    for n_, d in enumerate(ds):
                        trial[d][sl] = (coef @ rows_B[n_]).reshape(nf, nf)
                        Lpsi[d][sl] = (coef @ rows_L[n_]).reshape(nf, nf)
                        fits[(I, Jc, d)] = ("quad", coef, afac(d))
                    nb = Bq.shape[0]
                continue
            for d in range(nd):
                shape = None
                if coarse is not None:
                    shape = (coarse["bx"][d, I, Jc], coarse["by"][d, I, Jc], coarse["S"][d, I, Jc])
                Bf, LBf = basis(kind, p, X.ravel(), Y.ravel(), x0, x1, y0, y1, ux[d], uy[d],
                                s_cell, shape)
                target = psi[d][sl].ravel()
                coef, *_ = np.linalg.lstsq(Bf.T, target, rcond=RCOND)
                trial[d][sl] = (coef @ Bf).reshape(nf, nf)
                Lpsi[d][sl] = (coef @ LBf).reshape(nf, nf)
                fits[(I, Jc, d)] = (coef, shape)
                nb = Bf.shape[0]
    phit = np.tensordot(w, trial, axes=1)
    r_vol = q / (2 * math.pi) + c * sig * phit / (2 * math.pi) - Lpsi
    vol = float(np.sum(np.abs(r_vol) * w[:, None, None]) * h * h)

    def value(I, Jc, d, X, Y):
        x0, x1, y0, y1 = I * H, (I + 1) * H, Jc * H, (Jc + 1) * H
        if isinstance(fits[(I, Jc, d)][0], str):
            _, coef, Pl = fits[(I, Jc, d)]
            Bf, _ = basis(kind, p, X, Y, x0, x1, y0, y1, ux[d], uy[d], sig[I * nf, Jc * nf], None)
            return coef @ np.concatenate([Pl[l] * Bf for l in range(len(Pl))])
        coef, shape = fits[(I, Jc, d)]
        Bf, _ = basis(kind, p, X, Y, x0, x1, y0, y1, ux[d], uy[d], sig[I * nf, Jc * nf], shape)
        return coef @ Bf

    fx, fy = mirror_index(ux, uy)
    face = 0.0
    eps = 1e-9
    for d in range(nd):
        for I in range(K + 1):  # x faces at x = I H
            for Jc in range(K):
                Yp = Jc * H + face_pts * H
                Xp = np.full_like(Yp, I * H)
                up = I - 1 if ux[d] > 0 else I
                dn = I if ux[d] > 0 else I - 1
                if 0 <= dn < K:
                    vd = value(dn, Jc, d, Xp + (eps if ux[d] > 0 else -eps), Yp)
                else:
                    continue  # outflow boundary: no residual
                if 0 <= up < K:
                    vu = value(up, Jc, d, Xp - (eps if ux[d] > 0 else -eps), Yp)
                elif boundary == "reflective":
                    # incoming = outgoing of the mirrored direction at the same face
                    vu = value(dn, Jc, fx[d], Xp + (eps if ux[d] > 0 else -eps), Yp)
                else:
                    vu = 0.0
                val_ = float(np.sum(np.abs(vu - vd)) * abs(ux[d]) * (H / nf) * w[d])
                face += val_
                FACE_LOG.append((val_, 'x', d, I, Jc))
        for Jc in range(K + 1):  # y faces at y = J H
            for I in range(K):
                Xp = I * H + face_pts * H
                Yp = np.full_like(Xp, Jc * H)
                up = Jc - 1 if uy[d] > 0 else Jc
                dn = Jc if uy[d] > 0 else Jc - 1
                if 0 <= dn < K:
                    vd = value(I, dn, d, Xp, Yp + (eps if uy[d] > 0 else -eps))
                else:
                    continue
                if 0 <= up < K:
                    vu = value(I, up, d, Xp, Yp - (eps if uy[d] > 0 else -eps))
                elif boundary == "reflective":
                    vu = value(I, dn, fy[d], Xp, Yp + (eps if uy[d] > 0 else -eps))
                else:
                    vu = 0.0
                val_ = float(np.sum(np.abs(vu - vd)) * abs(uy[d]) * (H / nf) * w[d])
                face += val_
                FACE_LOG.append((val_, 'y', d, I, Jc))
    Q = float(np.sum(q) * h * h)
    return vol / Q, face / Q, nb


def coarse_shapes(prob, K, ux, uy, w):
    """Cheap coarse DD solve on the trial mesh: inflow face values and flat source per cell."""
    L, sig, c, q, boundary = prob
    N = sig.shape[0]
    nf = N // K
    sig_c = sig[::nf, ::nf].copy()
    c_c = c[::nf, ::nf].copy()
    q_c = q.reshape(K, nf, K, nf).mean(axis=(1, 3))
    psi_c, phi_c, it = solve_sn(L, sig_c, c_c, q_c, boundary, ux, uy, w, tol=1e-8)
    # DD face values from cell averages: inflow face = 2 psi - outflow; recover by a sweep
    #   approximation: use the upwind neighbour's average as the inflow value
    nd = len(ux)
    bx = np.zeros((nd, K, K))
    by = np.zeros((nd, K, K))
    S = (c_c * sig_c * phi_c + q_c) / (2 * math.pi)
    for d in range(nd):
        for I in range(K):
            for Jc in range(K):
                iu = I - 1 if ux[d] > 0 else I + 1
                ju = Jc - 1 if uy[d] > 0 else Jc + 1
                bx[d, I, Jc] = psi_c[d, iu, Jc] if 0 <= iu < K else (
                    psi_c[d, I, Jc] if boundary == "reflective" else 0.0)
                by[d, I, Jc] = psi_c[d, I, ju] if 0 <= ju < K else (
                    psi_c[d, I, Jc] if boundary == "reflective" else 0.0)
    return dict(bx=bx, by=by, S=np.broadcast_to(S, (nd, K, K)).copy(), iterations=it)


def floor_sx(prob, ref, K, p, ux, uy, w):
    """Hybrid streaming-exact trial with Q~ = Pi_p(K psi_ref): floor ||K psi~ - Q~||_1 / ||q||."""
    L, sig, c, q, boundary = prob
    psi, phi = ref
    N = sig.shape[0]
    nf = N // K
    h = L / N
    Kpsi = c * sig * phi / (2 * math.pi)  # isotropic emission density per unit angle
    # projection per trial cell onto total-degree-p polynomials
    xs = (np.arange(nf) + 0.5) / nf * 2 - 1
    Xi, Eta = np.meshgrid(xs, xs, indexing="ij")
    V = np.array([Xi.ravel() ** a * Eta.ravel() ** b for a, b in monomials(p)]).T
    Qt = np.zeros_like(Kpsi)
    for I in range(K):
        for Jc in range(K):
            sl = (slice(I * nf, (I + 1) * nf), slice(Jc * nf, (Jc + 1) * nf))
            coef, *_ = np.linalg.lstsq(V, Kpsi[sl].ravel(), rcond=None)
            Qt[sl] = (V @ coef).reshape(nf, nf)
    nd = len(ux)
    psi_t, phi_t, _ = solve_sn(L, sig, np.zeros_like(c), q, boundary, ux, uy, w,
                               extra=np.broadcast_to(Qt, (nd, N, N)).copy(), tol=1e-12,
                               max_it=3 if boundary == "vacuum" else 400)
    r = c * sig * phi_t / (2 * math.pi) - Qt
    vol = float(np.sum(np.abs(r)) * 2 * math.pi * h * h)
    Q = float(np.sum(q) * h * h)
    return vol / Q, len(monomials(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fine", type=int, default=192)
    ap.add_argument("--dirs", type=int, default=32)
    ap.add_argument("--problems", default="pin,duct,thick")
    ap.add_argument("--meshes", default="8,16,32")
    ap.add_argument("--rcond", type=float, default=None)
    ap.add_argument("--bases", default="DG0,DG1,DG2,ENR1,ENR2,LC1,LC2,SHAPE0,SHAPE00")
    ap.add_argument("--sx", type=int, default=1)
    ap.add_argument("--quad", type=int, default=None)
    ap.add_argument("--modes", type=int, default=None)
    ap.add_argument("--out", default="screen2d.json")
    args = ap.parse_args()
    global RCOND
    RCOND = args.rcond
    global QUAD
    QUAD = args.quad
    wanted = set(args.bases.split(","))
    ux, uy, w = directions(args.dirs)
    results = {}
    for name in args.problems.split(","):
        prob = problem(name, args.fine)
        L, sig, c, q, boundary = prob
        t = time.perf_counter()
        psi, phi, it = solve_sn(L, sig, c, q, boundary, ux, uy, w)
        global MODES
        if args.modes:
            U, sv, _ = np.linalg.svd(psi.reshape(len(ux), -1), full_matrices=False)
            MODES = U[:, :args.modes]
            print(f"  angular modes: {args.modes}; relative L2 error of the rank-{args.modes} "
                  f"reference {math.sqrt((sv[args.modes:] ** 2).sum() / (sv ** 2).sum()):.2e}",
                  flush=True)
        h = L / args.fine
        M = float(np.sum(sig * phi) * h * h / (np.sum(q) * h * h))
        print(f"== {name}: reference {it} source iterations ({time.perf_counter() - t:.1f}s), "
              f"M = {M:.2f} collisions per source particle", flush=True)
        rows = []
        for K in [int(k) for k in args.meshes.split(",")]:
            coarse = coarse_shapes(prob, K, ux, uy, w)
            for kind, p in (("DG", 0), ("DG", 1), ("DG", 2), ("ENR", 1), ("ENR", 2),
                            ("LC", 1), ("LC", 2), ("SHAPE", 0), ("SHAPE0", 0)):
                if f"{kind}{p}" not in wanted:
                    continue
                t = time.perf_counter()
                vol, face, nb = floor_local(kind, p, prob, (psi, phi), K, ux, uy, w,
                                            coarse if kind.startswith("SHAPE") else None)
                rq = vol + face
                fom = 0.35 / rq ** 2 / 1.5
                label = f"{kind}{p}" if not kind.startswith("SHAPE") else (
                    "SHAPE" if kind == "SHAPE" else "SHAPE+DG0")
                rows.append(dict(K=K, basis=label, nb=nb, vol=vol, face=face, rq=rq,
                                 fom_pred=fom))
                print(f"  K={K:2d} {label:10s} nb={nb:2d}  r/q {rq:.4f} (vol {vol:.4f}, face {face:.4f})"
                      f"  predicted FOM {fom:.2g}x  [{time.perf_counter() - t:.1f}s]", flush=True)
            for p in ((0, 1) if args.sx else ()):
                rq, nb = floor_sx(prob, (psi, phi), K, p, ux, uy, w)
                rows.append(dict(K=K, basis=f"SX{p}", nb=nb, vol=rq, face=0.0, rq=rq,
                                 fom_pred_160=0.35 / rq ** 2 / 160, fom_pred_330=0.35 / rq ** 2 / 330))
                print(f"  K={K:2d} SX{p} (hybrid) nb={nb:2d}  r/q {rq:.4f}  predicted FOM "
                      f"{0.35 / rq ** 2 / 330:.2g}-{0.35 / rq ** 2 / 160:.2g}x (cost 160-330)", flush=True)
        results[name] = dict(M=M, rows=rows)
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
