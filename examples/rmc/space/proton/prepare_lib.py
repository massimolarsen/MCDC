"""
Proton library for the CubeSat runs (writeups/proton/proton_gate.tex, Sec. "Stopping power"):

    python prepare_lib.py <hdf5libProton> [lib]

lib/ holds symlinks to the TENDL proton nuclide files and one stopping-power file per
material for Material.add_stopping_power: the Bragg-additive mass stopping power
S/rho = sum_n w_n (S/rho)_n with mass fractions w_n, and 1/X0 = sum_n w_n / X0_n.
MC/DC's own nuclide sum (calculate_total_stopping_power) adds the (S/rho)_n without
the w_n, which is exact only for one-nuclide materials.
"""

import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model import NUCLIDES  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def mixture(source, composition):
    """(energy [MeV], S/rho [MeV cm^2/g], X0 [g/cm^2]) of a material."""
    masses, tables, X0 = {}, {}, {}
    for nuclide, density in composition.items():
        with h5py.File(os.path.join(source, f"{nuclide}-0.0K.h5"), "r") as f:
            masses[nuclide] = density * f["atomic_weight_ratio"][()]
            energy = f["stopping_power/energy"][()]
            tables[nuclide] = f["stopping_power/total_stopping_power"][()]
            X0[nuclide] = f["radiation_length"][()]
    total = sum(masses.values())
    w = {n: m / total for n, m in masses.items()}
    stopping = sum(w[n] * tables[n] for n in composition)
    radiation_length = 1.0 / sum(w[n] / X0[n] for n in composition)
    return energy, stopping, radiation_length


def main():
    source = os.path.abspath(sys.argv[1])
    lib = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(HERE, "lib")
    os.makedirs(lib, exist_ok=True)
    for name in os.listdir(source):
        if name.endswith("-0.0K.h5"):
            link = os.path.join(lib, name)
            if not os.path.lexists(link):
                os.symlink(os.path.join(source, name), link)
    for material, composition in NUCLIDES.items():
        energy, stopping, X0 = mixture(source, composition)
        with h5py.File(os.path.join(lib, f"stopping_{material}.h5"), "w") as f:
            f.create_dataset("stopping_power/energy", data=energy)
            f.create_dataset("stopping_power/total_stopping_power", data=stopping)
            f.create_dataset("radiation_length/radiation_length", data=X0)
        print(f"{material:8s} X0 = {X0:6.2f} g/cm2, S/rho(100 MeV) = "
              f"{np.interp(100.0, energy, stopping):.3f} MeV cm2/g")


if __name__ == "__main__":
    main()
