"""
Check that MC/DC transports and tallies negative-weight protons linearly:
tally(-w) = -tally(w) with the same seeds, and a +/- mixed bank averages to ~0.

    python check_signs.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from chain import E_CUT  # noqa: E402
from run import Transport, prepare_library  # noqa: E402


def main():
    E0, fel, N = 1.0e8, 0.01, 2000
    lib = os.path.join(HERE, "data")
    prepare_library(lib)
    os.environ["MCDC_LIB"] = lib
    edges = np.geomspace(E_CUT, E0, 61)
    tally_edges = np.concatenate([[0.0], edges[:-1], [E0 * (1.0 + 1.0e-6)]])
    transport = Transport(E0, fel, tally_edges, 4 * N + 16)
    E = np.full(N, E0)
    w = np.ones(N)
    a, _ = transport.run(E, w, 5)
    b, _ = transport.run(E, -w, 5)
    print("tally(+w) + tally(-w), same seed, max abs:", np.abs(a + b).max(), "| sum +w:", a.sum())
    mixed = np.where(np.arange(N) % 2 == 0, 1.0, -1.0)
    c, _ = transport.run(E, mixed, 7)
    print("alternating +/-1 bank, sum / sum(+w):", c.sum() / a.sum())


if __name__ == "__main__":
    main()
