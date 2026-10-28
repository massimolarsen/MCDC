"""
Residual floor of a trial space without Monte Carlo: project the deterministic sweep
(chain.sweep, nearly exact) onto the trial space and report ||r||_1 of that projection
by energy decade. ||r||_1 / ||q||_1 is the residual mass per source particle that
every RMC iteration has to transport once the trial has converged.

    python floor.py --basis csda --source mono --bins 60
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from chain import (BASIS_CSDA, BASIS_FLAT, E_CUT, GL_W, GL_X, Medium,  # noqa: E402
                   basis_value, fine_nodes, residual_on, step, sweep)
from run import ATOM_DENSITY, prepare_library  # noqa: E402

_trapz = getattr(np, "trapezoid", None) or np.trapz


def floor(basis_name, source, bins, E0=1.0e8, fel=0.01, source_low=2.0e7):
    medium = Medium(prepare_library(os.path.join(HERE, "data")), ATOM_DENSITY, fel)
    margs = medium.args()
    basis = BASIS_CSDA if basis_name == "csda" else BASIS_FLAT
    mono = source == "mono"
    src = np.array([0.0, 0.0, 0.0]) if mono else np.array([1.0, source_low, E0])
    meta = np.array([float(basis), src[1], src[2]])
    edges = np.geomspace(E_CUT, E0, bins + 1)
    nodes = fine_nodes(edges, medium)
    chi = sweep(nodes, E0, *margs, src)
    d = np.array([step(E, *margs)[0] for E in nodes])
    c = np.zeros(bins)
    for g, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        inside = (nodes >= a) & (nodes <= b)
        T = _trapz(d[inside] * chi[inside], nodes[inside])
        m = 0.0
        for k in range(4):
            lo, hi = a + k * (b - a) / 4, a + (k + 1) * (b - a) / 4
            for x, w in zip(GL_X, GL_W):
                E = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x
                m += 0.5 * (hi - lo) * w * step(E, *margs)[0] * basis_value(E, meta, *margs)
        c[g] = T / m
    r = np.abs(residual_on(nodes, E0, edges, np.concatenate([c, meta]), *margs, src))
    total = _trapz(r, nodes)
    decades = [E_CUT, 1e6, 1e7, 5e7, 0.9 * E0, E0]
    parts = [_trapz(r[(nodes >= a) & (nodes <= b)], nodes[(nodes >= a) & (nodes <= b)])
             for a, b in zip(decades[:-1], decades[1:])]
    return total, list(zip(decades[:-1], decades[1:], parts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basis", choices=("flat", "csda"), default="csda")
    parser.add_argument("--source", choices=("mono", "flat"), default="mono")
    parser.add_argument("--bins", type=int, default=60)
    args, _ = parser.parse_known_args()
    total, parts = floor(args.basis, args.source, args.bins)
    print(f"{args.basis} basis, {args.source} source, {args.bins} bins: ||r||_1 = {total:.4f}")
    for a, b, p in parts:
        print(f"  {a / 1e6:7.2f}-{b / 1e6:7.2f} MeV: {p:.4f}")


if __name__ == "__main__":
    main()
