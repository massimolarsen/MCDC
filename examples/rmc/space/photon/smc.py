"""
Standard MC/DC photon transport of the CubeSat (gates G1 and G2 of README.md).

    MCDC_LIB=<hdf5lib-electrons> python smc.py --histories 1e5 --energy 1e7 --name results/smc_1e5

Tallies: per-component track-length flux in an energy grid whose top bin
[E0 (1 - 1e-6), E0 (1 + 1e-6)] holds the uncollided (and coherently scattered) photons.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model import build  # noqa: E402


def energy_grid(E0, E_min=1.0e3, N=80):
    return np.concatenate([np.geomspace(E_min, E0 * (1.0 - 1.0e-6), N), [E0 * (1.0 + 1.0e-6)]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--histories", type=float, default=1.0e3)
    parser.add_argument("--energy", type=float, default=1.0e7)
    parser.add_argument("--name", default="results/smc")
    args, _ = parser.parse_known_args()
    os.makedirs(os.path.dirname(args.name) or ".", exist_ok=True)
    simulation = build("photon", args.energy, energy_grid(args.energy), args.histories,
                       output=args.name)
    simulation.run()


if __name__ == "__main__":
    main()
