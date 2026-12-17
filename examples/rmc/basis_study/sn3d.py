"""
3D Cartesian multigroup discrete-ordinates (S_N) solver: the fine reference of the
basis study.

  - Diamond difference with set-to-zero negative-flux fixup and rebalance [1, Ch. 4].
  - Product quadrature: piecewise Gauss-Legendre in mu = Omega_z and in
    phi = atan2(Omega_y, Omega_x), aligned with the edges of the finest patch layout,
    so dOmega = dmu dphi is integrated by the weights and every patch holds whole
    quadrature cells.
  - Scattering in real spherical harmonics up to order L (addition theorem), from the
    Legendre transfer moments of data.py; downscatter only, so groups are solved from
    the highest energy down, each with a within-group source iteration.
  - Vacuum or reflective faces; reflective incoming fluxes are lagged one iteration.

[1] E. E. Lewis and W. F. Miller, Computational Methods of Neutron Transport, Wiley
    (1984).
"""

import math

import numpy as np
from numba import njit, prange
from scipy.special import lpmv, factorial

VACUUM, REFLECTIVE = 0, 1


# ======================================================================================
# Quadrature and spherical harmonics
# ======================================================================================


def product_quadrature(n_mu_intervals, n_phi_intervals, points=3):
    """(mu, phi, w): piecewise Gauss on equal mu and phi intervals; sum w = 4 pi."""
    x, w = np.polynomial.legendre.leggauss(points)
    mu_edges = np.linspace(-1.0, 1.0, n_mu_intervals + 1)
    phi_edges = np.linspace(-np.pi, np.pi, n_phi_intervals + 1)
    mu = (0.5 * (mu_edges[1:] + mu_edges[:-1])[:, None]
          + 0.5 * np.diff(mu_edges)[:, None] * x[None, :]).ravel()
    w_mu = (0.5 * np.diff(mu_edges)[:, None] * w[None, :]).ravel()
    phi = (0.5 * (phi_edges[1:] + phi_edges[:-1])[:, None]
           + 0.5 * np.diff(phi_edges)[:, None] * x[None, :]).ravel()
    w_phi = (0.5 * np.diff(phi_edges)[:, None] * w[None, :]).ravel()
    MU, PHI = np.meshgrid(mu, phi, indexing="ij")
    W = w_mu[:, None] * w_phi[None, :]
    return MU.ravel(), PHI.ravel(), W.ravel()


def real_harmonics(L, mu, phi):
    """Y[(l, m), d], orthonormal on the sphere, l <= L, m = -l..l."""
    out = []
    for l in range(L + 1):
        for m in range(-l, l + 1):
            k = abs(m)
            norm = math.sqrt((2 * l + 1) / (4 * math.pi) * factorial(l - k) / factorial(l + k))
            P = lpmv(k, l, mu)
            if m == 0:
                out.append(norm * P)
            elif m > 0:
                out.append(math.sqrt(2.0) * norm * P * np.cos(k * phi))
            else:
                out.append(math.sqrt(2.0) * norm * P * np.sin(k * phi))
    return np.array(out)


def harmonic_degree(L):
    return np.array([l for l in range(L + 1) for _ in range(2 * l + 1)])


def mirror_directions(mu, phi):
    """Index of the reflected direction for each axis (x, y, z)."""
    def find(m, p):
        p = (p + np.pi) % (2 * np.pi) - np.pi
        d = (mu[:, None] - m[None, :]) ** 2 + (np.angle(np.exp(1j * (phi[:, None] - p[None, :])))) ** 2
        return np.argmin(d, axis=0)

    return np.stack([find(mu, np.pi - phi), find(mu, -phi), find(-mu, phi)])


# ======================================================================================
# Sweep
# ======================================================================================


@njit(cache=True, parallel=True)
def _sweep_kernel(source, Sigma, hx, hy, hz, ox, oy, oz, bc, mirror, in_x, in_y, in_z, psi,
           out_x, out_y, out_z, fixup):
    """
    One transport sweep of all directions for one group.
    source[d, cell] per unit volume and steradian (direction-major for cache locality); Sigma[cell]; psi[cell, d] cell
    averages (output). in_a / out_a [side, ., ., d]: per axis, the low (0) and high
    (1) face fluxes of the previous / this iteration (reflective boundaries).
    """
    nx, ny, nz = len(hx), len(hy), len(hz)
    N = len(ox)
    for d in prange(N):
        ax, ay, az = abs(ox[d]), abs(oy[d]), abs(oz[d])
        fx = np.zeros((ny, nz))
        fy = np.zeros((nx, nz))
        fz = np.zeros((nx, ny))
        # Incoming boundary values
        sx = 0 if ox[d] > 0 else 1
        sy = 0 if oy[d] > 0 else 1
        sz = 0 if oz[d] > 0 else 1
        if bc[0, sx] == REFLECTIVE:
            fx[:, :] = in_x[sx, :, :, mirror[0, d]]
        if bc[1, sy] == REFLECTIVE:
            fy[:, :] = in_y[sy, :, :, mirror[1, d]]
        if bc[2, sz] == REFLECTIVE:
            fz[:, :] = in_z[sz, :, :, mirror[2, d]]
        for kk in range(nz):
            k = kk if oz[d] > 0 else nz - 1 - kk
            for jj in range(ny):
                j = jj if oy[d] > 0 else ny - 1 - jj
                for ii in range(nx):
                    i = ii if ox[d] > 0 else nx - 1 - ii
                    c = (i * ny + j) * nz + k
                    cx = 2.0 * ax / hx[i]
                    cy = 2.0 * ay / hy[j]
                    cz = 2.0 * az / hz[k]
                    inx = fx[j, k]
                    iny = fy[i, k]
                    inz = fz[i, j]
                    value = (source[d, c] + cx * inx + cy * iny + cz * inz) / (
                        Sigma[c] + cx + cy + cz
                    )
                    outx = 2.0 * value - inx
                    outy = 2.0 * value - iny
                    outz = 2.0 * value - inz
                    if fixup and (outx < 0.0 or outy < 0.0 or outz < 0.0):
                        # Set-to-zero fixup with rebalance: fixed faces leak nothing
                        fixx = outx < 0.0
                        fixy = outy < 0.0
                        fixz = outz < 0.0
                        for _ in range(3):
                            num = source[d, c]
                            den = Sigma[c]
                            if fixx:
                                num += 0.5 * cx * inx
                            else:
                                num += cx * inx
                                den += cx
                            if fixy:
                                num += 0.5 * cy * iny
                            else:
                                num += cy * iny
                                den += cy
                            if fixz:
                                num += 0.5 * cz * inz
                            else:
                                num += cz * inz
                                den += cz
                            value = num / den
                            outx = 0.0 if fixx else 2.0 * value - inx
                            outy = 0.0 if fixy else 2.0 * value - iny
                            outz = 0.0 if fixz else 2.0 * value - inz
                            if outx < 0.0:
                                fixx = True
                            if outy < 0.0:
                                fixy = True
                            if outz < 0.0:
                                fixz = True
                        value = max(value, 0.0)
                    psi[d, c] = value
                    fx[j, k] = outx
                    fy[i, k] = outy
                    fz[i, j] = outz
                    # Outgoing boundary values, for reflective lagging
                    if ii == nx - 1:
                        out_x[1 - sx, j, k, d] = outx
                    if jj == ny - 1:
                        out_y[1 - sy, i, k, d] = outy
                    if kk == nz - 1:
                        out_z[1 - sz, i, j, d] = outz


def _sweep(source, Sigma, hx, hy, hz, ox, oy, oz, bc, mirror, in_x, in_y, in_z, psi,
           out_x, out_y, out_z, fixup):
    """_sweep_kernel with cell-major source[cell, d] and psi[cell, d] (psi is overwritten)."""
    psi_t = np.empty((psi.shape[1], psi.shape[0]))
    _sweep_kernel(np.ascontiguousarray(source.T), Sigma, hx, hy, hz, ox, oy, oz, bc, mirror,
                  in_x, in_y, in_z, psi_t, out_x, out_y, out_z, fixup)
    psi[:] = psi_t.T


def solve(problem, quadrature, L, tol=1e-6, max_iter=3000, verbose=True):
    """
    problem: dict with x, y, z (fine edges), material[cell] (index), Sigma_t[m, G],
    T[m, L+1, G, G] (data.group_constants), E_fine, q[cell, G] (isotropic source per
    unit volume, energy and steradian), bc[3, 2].
    Returns psi[G, cell, d] (float32, per unit energy) and the solver statistics.
    """
    hx, hy, hz = (np.diff(problem[a]) for a in "xyz")
    nx, ny, nz = len(hx), len(hy), len(hz)
    mu, phi, w = quadrature
    s = np.sqrt(1.0 - mu**2)
    ox, oy, oz = s * np.cos(phi), s * np.sin(phi), mu
    mirror = mirror_directions(mu, phi)
    Y = real_harmonics(L, mu, phi)  # (n_lm, D)
    degree = harmonic_degree(L)
    material = problem["material"]
    Sigma_t, T = problem["Sigma_t"], problem["T"]
    dE = np.diff(problem["E_fine"])
    G = len(dE)
    n_cell, D = nx * ny * nz, len(mu)
    bc = np.asarray(problem["bc"], dtype=np.int64)
    psi_all = np.zeros((G, n_cell, D), dtype=np.float32)
    moments = np.zeros((G, n_cell, len(degree)))
    Yw = Y * w  # moments = psi @ Yw.T
    stats = []
    if np.any(np.triu(np.ones((G, G)), 1) * np.abs(T)):
        return _solve_coupled(problem, quadrature, L, problem.get("tol", tol), max_iter, verbose)
    for g in range(G - 1, -1, -1):
        # Downscatter source from higher groups (and the external source)
        s_lm = np.zeros((n_cell, len(degree)))
        for gp in range(g + 1, G):
            Tl = T[material, :, gp, g][:, degree]  # (cell, n_lm)
            s_lm += Tl * moments[gp]
        s_lm /= dE[g]
        fixed = s_lm @ Y + problem["q"][:, g][:, None]
        Tself = T[material, :, g, g][:, degree] / dE[g]
        Sigma = Sigma_t[material, g]
        psi = np.zeros((n_cell, D))
        b_in = [np.zeros((2, ny, nz, D)), np.zeros((2, nx, nz, D)), np.zeros((2, nx, ny, D))]
        b_out = [np.zeros((2, ny, nz, D)), np.zeros((2, nx, nz, D)), np.zeros((2, nx, ny, D))]
        m = np.zeros((n_cell, len(degree)))
        for it in range(max_iter):
            source = fixed + (Tself * m) @ Y
            _sweep(source, Sigma, hx, hy, hz, ox, oy, oz, bc, mirror,
                   *b_in, psi, *b_out, True)
            new = psi @ Yw.T
            change = np.max(np.abs(new - m)) / max(np.max(np.abs(new)), 1e-300)
            m = new
            b_in, b_out = b_out, b_in
            if change < tol:
                break
        moments[g] = m
        psi_all[g] = psi
        stats.append((g, it + 1, change))
        if change >= tol:
            raise RuntimeError(f"S_N group {g} did not converge in {max_iter} iterations")
        if verbose and g % 5 == 0:
            print(f"  group {g}: {it + 1} iterations, change {change:.1e}", flush=True)
    return psi_all, stats


def _solve_coupled(problem, quadrature, L, tol, max_iter, verbose):
    """
    Same as solve for transfers with upscatter or fission feedback (T[., ., g' < g, g]
    nonzero, groups ascending in energy): Gauss-Seidel source iteration over all groups
    at once, groups from the highest down, reflective incoming fluxes lagged. Cells and
    directions are stored direction-major for the sweep.
    """
    hx, hy, hz = (np.diff(problem[a]) for a in "xyz")
    nx, ny, nz = len(hx), len(hy), len(hz)
    mu, phi, w = quadrature
    s = np.sqrt(1.0 - mu**2)
    ox, oy, oz = s * np.cos(phi), s * np.sin(phi), mu
    mirror = mirror_directions(mu, phi)
    Y = real_harmonics(L, mu, phi)
    degree = harmonic_degree(L)
    material = problem["material"]
    Sigma_t, T = problem["Sigma_t"], problem["T"]
    dE = np.diff(problem["E_fine"])
    G = len(dE)
    n_cell, D = nx * ny * nz, len(mu)
    bc = np.asarray(problem["bc"], dtype=np.int64)
    psi_all = np.zeros((G, D, n_cell), dtype=np.float32)  # direction-major until the end
    moments = np.zeros((G, len(degree), n_cell))
    Yw = Y * w
    shapes = [(2, ny, nz, D), (2, nx, nz, D), (2, nx, ny, D)]
    b_in = [[np.zeros(sh) for sh in shapes] for _ in range(G)]
    b_out = [[np.zeros(sh) for sh in shapes] for _ in range(G)]
    Tl = [[(T[material, :, gp, g][:, degree] / dE[g]).T for g in range(G)] for gp in range(G)]
    Sigma = [Sigma_t[material, g] for g in range(G)]
    psi = np.zeros((D, n_cell))
    for it in range(max_iter):
        x_old = moments.copy()
        change = 0.0
        for g in range(G - 1, -1, -1):
            s_lm = np.zeros((len(degree), n_cell))
            for gp in range(G):
                if np.any(Tl[gp][g]):
                    s_lm += Tl[gp][g] * moments[gp]
            source = np.ascontiguousarray(Y.T @ s_lm + problem["q"][:, g][None, :])
            _sweep_kernel(source, Sigma[g], hx, hy, hz, ox, oy, oz, bc, mirror,
                          *b_in[g], psi, *b_out[g], True)
            b_in[g], b_out[g] = b_out[g], b_in[g]
            new = Yw @ psi
            change = max(change, np.max(np.abs(new - moments[g])) / max(np.max(np.abs(new)), 1e-300))
            moments[g] = new
            psi_all[g] = psi
        # Global multigroup rebalance: scale the group fluxes so that each group's total
        # balance (removal + leakage = in-transfer + source) holds over the domain. It
        # removes the slowest (near-critical, smooth) mode of the source iteration.
        phi = np.sqrt(4.0 * np.pi) * moments[:, 0, :]  # (G, cell) scalar flux
        vol = (hx[:, None, None] * hy[None, :, None] * hz[None, None, :]).ravel()
        side = np.array([bc[2, 0] == VACUUM, bc[2, 1] == VACUUM])
        area = (hx[:, None] * hy[None, :]).reshape(1, nx, ny, 1)
        leak = np.array([np.sum((b_in[g][2] * area * (np.abs(oz) * w)[None, None, None, :])[side])
                         for g in range(G)])
        removal = np.array([np.sum(vol * Sigma[g] * phi[g]) for g in range(G)]) + leak
        transfer = np.array([[np.sum(vol * (Tl[gp][g][0]) * phi[gp]) for gp in range(G)]
                             for g in range(G)])
        total_source = 4.0 * np.pi * (problem["q"] * vol[:, None]).sum(axis=0)
        factor = np.linalg.solve(np.diag(removal) - transfer, total_source)
        moments *= factor[:, None, None]
        psi_all *= factor[:, None, None].astype(np.float32)
        for g in range(G):
            for b in b_in[g]:
                b *= factor[g]
        change = np.max(np.abs(moments - x_old)) / max(np.max(np.abs(moments)), 1e-300)
        if verbose and it % 50 == 0:
            print(f"  iteration {it}: change {change:.1e}", flush=True)
        # The change is the (relative) residual of the source iteration: tol bounds the
        # source imbalance of the converged reference, not its distance to the exact
        # solution (the slowest, thermal-diffusive mode contracts by ~0.996 per sweep)
        if change < tol:
            break
    else:
        raise RuntimeError(f"Coupled S_N did not converge in {max_iter} iterations")
    psi_all = np.ascontiguousarray(psi_all.transpose(0, 2, 1))
    return psi_all, [(g, it + 1, change) for g in range(G)]


def transport_only(problem, quadrature, source, Sigma, tol=1e-5, max_iter=500, depth=8,
                   verbose=False):
    """
    psi = (Omega . grad + Sigma_t)^-1 source for one group (no scattering), with the
    problem's boundary conditions. source[cell, d]; Sigma[cell]. Returns psi[cell, d].
    The lagged reflective fluxes converge only algebraically (rays with short segments
    between wall hits), so their fixed-point iteration is Anderson accelerated (depth
    `depth`; the problem is linear, so this acts as GMRES on the boundary fluxes).
    Convergence is the relative L1 norm of the boundary-flux residual: the max norm is
    dominated by a few rays with short segments between wall hits and keeps creeping.
    """
    hx, hy, hz = (np.diff(problem[a]) for a in "xyz")
    nx, ny, nz = len(hx), len(hy), len(hz)
    mu, phi, w = quadrature
    s = np.sqrt(1.0 - mu**2)
    ox, oy, oz = s * np.cos(phi), s * np.sin(phi), mu
    mirror = mirror_directions(mu, phi)
    bc = np.asarray(problem["bc"], dtype=np.int64)
    D = len(mu)
    source_t = np.ascontiguousarray(source.T)
    psi = np.zeros((D, nx * ny * nz))
    shapes = [(2, ny, nz, D), (2, nx, nz, D), (2, nx, ny, D)]
    sizes = [int(np.prod(sh)) for sh in shapes]
    x = np.zeros(sum(sizes))  # lagged incoming fluxes: flat storage, the sweep sees views
    out = np.zeros_like(x)
    views = lambda flat: [flat[o:o + n].reshape(sh) for o, n, sh in
                          zip(np.cumsum([0] + sizes[:-1]), sizes, shapes)]
    b_in, b_out = views(x), views(out)
    reflective = np.any(bc == REFLECTIVE)
    dX, dF = np.zeros((depth, x.size)), np.zeros((depth, x.size))
    x_prev = f_prev = None
    count = 0
    for it in range(max_iter if reflective else 1):
        _sweep_kernel(source_t, Sigma, hx, hy, hz, ox, oy, oz, bc, mirror, *b_in, psi,
                      *b_out, False)
        if not reflective:
            break
        f = out - x
        residual = np.sum(np.abs(f)) / max(np.sum(np.abs(out)), 1e-300)
        if verbose and it % 10 == 0:
            print(f"  streaming inverse iteration {it}: residual {residual:.1e}", flush=True)
        if residual <= tol:
            break
        if x_prev is not None:
            dX[count % depth] = x - x_prev
            dF[count % depth] = f - f_prev
            count += 1
        x_prev, f_prev = x.copy(), f
        update = out.copy()
        m = min(count, depth)
        if m:
            A = dF[:m]
            gram = A @ A.T
            gamma = np.linalg.solve(gram + 1e-12 * np.trace(gram) * np.eye(m), A @ f)
            update -= gamma @ (dX[:m] + A)
        x[:] = update
    else:
        if reflective:
            raise RuntimeError(f"Streaming inverse did not converge in {max_iter} iterations")
    return np.ascontiguousarray(psi.T)
