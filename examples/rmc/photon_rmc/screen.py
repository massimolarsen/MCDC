"""
Deterministic floor screening of energy trial spaces (photon_energy_bases.tex, Sec. 4):
the RMC fixed point is Phi~ = P Phi (P the sub-bin least-squares projection the RMC
driver uses), so the floor is ||r||_1 = ||q - L P Phi||_1, computed with the reference
solution of bases.reference.

    MCDC_LIB=<hdf5lib-electrons> python screen.py --energy 1e6 [--material Al]
"""

import argparse
import itertools
import json
import os

import numpy as np

from bases import (ELECTRON_MASS, Material, basis_sub_integrals, collisions, compton_edge,
                   floor, project, projector, reference, reference_sub_integrals, sub_edges)

MATERIALS = {
    "Al": {"Al": 0.060261},
    "Cu": {"Cu": 0.084912264300285},
    "FR4": {"Si": 0.01115014871193, "O": 0.036149980092044, "C": 0.01698996461915,
            "H": 0.019898026035757},
}


def bin_edges(E_min, E0, G, align):
    edges = np.geomspace(E_min, E0, G + 1)
    if align:
        # Move the nearest edge onto each kink of the solution (Compton edges, 2m)
        for e in (compton_edge(E0), compton_edge(ELECTRON_MASS), ELECTRON_MASS,
                  2 * ELECTRON_MASS):
            if E_min < e < E0:
                k = np.argmin(np.abs(np.log(edges[1:-1] / e))) + 1
                edges[k] = e
        edges = np.unique(edges)
    return edges


def screen_one(ref, E0, E_min, xs, G, order, kind, variable, S, align):
    nodes, phi, A0, A1 = ref
    edges = bin_edges(E_min, E0, G, align)
    sub = sub_edges(edges, S, variable)
    T = reference_sub_integrals(nodes, phi, sub).reshape(len(edges) - 1, S)
    B = basis_sub_integrals(edges, S, order, kind, variable, xs)
    c = project(projector(B), T)
    r_cont, r_line, _, _ = floor(edges, c, kind, variable, A0, E0, A1, xs, E_min)
    return r_cont + r_line, (len(edges) - 1) * (order + 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--energy", type=float, default=1.0e6)
    parser.add_argument("--E-min", type=float, default=1.0e4)
    parser.add_argument("--material", default="Al")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    xs = Material(MATERIALS[args.material]).arrays()
    ref = reference(args.energy, args.E_min, xs, N=20000)
    M = collisions(*ref[:2], ref[2], args.energy, ref[3], xs)
    print(f"{args.material} E0={args.energy:.0e}: M = {M:.3f}, A1 = {ref[3]:.5f}")
    rows = []
    for kind, order, variable, G, align in itertools.product(
            (0, 1), (0, 1, 2), (0, 1), (20, 40, 80), (0, 1)):
        S = max(order + 1, 4)
        fl, dof = screen_one(ref, args.energy, args.E_min, xs, G, order, kind, variable, S, align)
        rows.append(dict(kind=["flux", "collision"][kind], order=order,
                         variable=["lethargy", "energy"][variable], G=G, align=align, S=S,
                         dof=dof, floor=fl, eps=fl / M))
        print(f"{rows[-1]['kind']:9s} p={order} {rows[-1]['variable']:8s} G={G:3d} align={align} "
              f"dof={dof:4d}  floor={fl:.4f}  eps={fl / M:.5f}", flush=True)
    name = args.name or f"results/screen_{args.material}_{args.energy:.0e}"
    with open(f"{name}.json", "w") as f:
        json.dump(dict(M=M, A1=ref[3], rows=rows, args=vars(args)), f, indent=1)


if __name__ == "__main__":
    main()
