"""
Standard MC/DC proton transport of the CubeSat (gates G1, G2, G4 of
writeups/proton/proton_gate.tex). Secondary neutrons are not transported.

    MCDC_LIB=<lib from prepare_lib.py> python smc.py --histories 1e5 --energy 1e8 \
        --fel 0.01 --name results/smc_1e5 --no-progress_bar

--fel is condensed_interactions(max_fractional_energy_loss); --void the void's Si-28
density [atoms/b-cm].
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model import build  # noqa: E402


def energy_grid(E0):
    """Logarithmic below E0/2, 0.5% of E0 wide bins above (eV)."""
    return np.concatenate([np.geomspace(1.0e5, 0.5 * E0, 40),
                           np.linspace(0.5 * E0, E0 * (1.0 + 1.0e-6), 101)[1:]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--histories", type=float, default=1.0e3)
    parser.add_argument("--energy", type=float, default=1.0e8)
    parser.add_argument("--fel", type=float, default=0.01)
    parser.add_argument("--void", type=float, default=0.0)
    parser.add_argument("--name", default="results/smc")
    args, _ = parser.parse_known_args()
    os.makedirs(os.path.dirname(args.name) or ".", exist_ok=True)
    simulation = build("proton", args.energy, energy_grid(args.energy), args.histories,
                       temperature=0.0, output=args.name, void_density=args.void)
    simulation.settings.condensed_interactions(max_fractional_energy_loss=args.fel)
    simulation.run()


if __name__ == "__main__":
    main()
