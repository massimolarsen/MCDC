"""
SMC reference of the photon slab (MC/DC, analog):

    MCDC_LIB=<hdf5lib-electrons> mpiexec -n 2 python run_smc.py --thickness 12 --histories 1e6
"""

import argparse
import os

from model import build


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--thickness", type=float, required=True)
    parser.add_argument("--energy", type=float, default=1.0e6)
    parser.add_argument("--histories", type=float, default=1.0e5)
    parser.add_argument("--name", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args, _ = parser.parse_known_args()
    name = args.name or f"results/smc_T{args.thickness:g}"
    os.makedirs(os.path.dirname(name), exist_ok=True)
    simulation, _ = build(args.thickness, args.energy, args.histories, name)
    if args.seed is not None:
        simulation.settings.rng_seed = args.seed
    simulation.run()


if __name__ == "__main__":
    main()
