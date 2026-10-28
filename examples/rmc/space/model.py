"""
The 1U CubeSat of examples/200MeV_Cubesat_with_data (branch example/200MeV-cubesat)
as plain data, for the photon and proton RMC investigations:

  COMPONENTS     (name, material, (x0, x1, y0, y1, z0, z1)) of every disjoint box
  SENSITIVE      the four sensitive volumes (SVs)
  MATERIALS      atom densities [atoms/b-cm] by nuclide (protons, neutrons) and by
                 element (photons; nuclides summed per element)
  build(...)     the MC/DC model: same geometry, six inward white (cosine) face
                 sources on the 15 cm vacuum cube, SV and per-component flux tallies

Every surface is an axis-aligned plane; planes at the same coordinate are one Surface,
so touching boxes share their face (as the board/SV pairs do in the original input).
"""

import numpy as np

# Outer 15 cm vacuum cube centred at (5, 5, 5)
OUTER = (-2.5, 12.5, -2.5, 12.5, -2.5, 12.5)
OUTER_AREA = 6.0 * 15.0**2

NUCLIDES = {
    "Al7075": {"Al27": 0.056445980580537, "Zn64": 0.0013235134207385,
               "Mg24": 0.0021165961369498, "Cu63": 0.0005378141989737},
    "Al6061": {"Al27": 0.059057360465045, "Mg24": 0.00081349602416576,
               "Si28": 0.00046494828605733},
    "FR4": {"Si28": 0.01115014871193, "O16": 0.036149980092044,
            "C12": 0.01698996461915, "H1": 0.019898026035757},
    "Si": {"Si28": 0.050132618436459},
    "LiCoO2": {"Li7": 0.028874848294873, "Co59": 0.031246477802075,
               "O16": 0.062341083116754},
    "Cu": {"Cu63": 0.058716830763647, "Cu65": 0.026195433536638},
}


def _element(nuclide):
    return nuclide.rstrip("0123456789")


ELEMENTS = {}
for _name, _composition in NUCLIDES.items():
    ELEMENTS[_name] = {}
    for _nuclide, _density in _composition.items():
        _e = _element(_nuclide)
        ELEMENTS[_name][_e] = ELEMENTS[_name].get(_e, 0.0) + _density

_rails = [(0.0, 0.5, 0.0, 0.5, 0.0, 11.0), (9.5, 10.0, 0.0, 0.5, 0.0, 11.0),
          (0.0, 0.5, 9.5, 10.0, 0.0, 11.0), (9.5, 10.0, 9.5, 10.0, 0.0, 11.0)]
_small_rails = [(0.5, 9.5, 0.0, 0.5, 0.5, 1.0), (0.5, 9.5, 9.5, 10.0, 0.5, 1.0),
                (0.0, 0.5, 0.5, 9.5, 0.5, 1.0), (9.5, 10.0, 0.5, 9.5, 0.5, 1.0),
                (0.5, 9.5, 0.0, 0.5, 10.0, 10.5), (0.5, 9.5, 9.5, 10.0, 10.0, 10.5),
                (0.0, 0.5, 0.5, 9.5, 10.0, 10.5), (9.5, 10.0, 0.5, 9.5, 10.0, 10.5)]
_shear = [(0.0, 0.3, 0.5, 9.5, 1.0, 10.0), (9.7, 10.0, 0.5, 9.5, 1.0, 10.0),
          (0.5, 9.5, 0.0, 0.3, 1.0, 10.0), (0.5, 9.5, 9.7, 10.0, 1.0, 10.0),
          (0.5, 9.5, 0.5, 9.5, 0.5, 0.8), (0.5, 9.5, 0.5, 9.5, 10.2, 10.5)]
_solar = [(-0.2, 0.0, 1.0, 9.0, 1.75, 5.25), (-0.2, 0.0, 1.0, 9.0, 5.75, 9.25),
          (10.0, 10.2, 1.0, 9.0, 1.75, 5.25), (10.0, 10.2, 1.0, 9.0, 5.75, 9.25),
          (1.0, 9.0, -0.2, 0.0, 1.75, 5.25), (1.0, 9.0, -0.2, 0.0, 5.75, 9.25),
          (1.0, 9.0, 10.0, 10.2, 1.75, 5.25), (1.0, 9.0, 10.0, 10.2, 5.75, 9.25),
          (1.0, 9.0, 1.25, 4.75, 10.5, 10.7), (1.0, 9.0, 5.25, 8.75, 10.5, 10.7)]
_antenna = [(0.5, 9.5, 0.5, 0.8, 0.2, 0.5), (0.5, 9.5, 9.2, 9.5, 0.2, 0.5),
            (0.5, 0.8, 0.8, 9.2, 0.2, 0.5), (9.2, 9.5, 0.8, 9.2, 0.2, 0.5)]
_boards = {"obc": ((0.5, 9.5, 0.5, 9.5, 2.285, 2.445), (3.2, 6.8, 3.65, 6.35, 2.445, 3.045), "Si"),
           "eps": ((0.5, 9.5, 0.5, 9.5, 3.785, 3.945), (3.75, 6.25, 1.75, 8.25, 3.945, 4.175), "LiCoO2"),
           "adcs": ((0.5, 9.5, 0.5, 9.5, 5.785, 5.945), (2.75, 7.25, 2.75, 7.25, 5.945, 7.745), "Si"),
           "comms": ((0.5, 9.5, 0.5, 9.5, 8.285, 8.445), (4.45, 5.55, 4.515, 5.485, 8.445, 8.715), "Si")}

COMPONENTS = (
    [(f"rail{i}", "Al7075", b) for i, b in enumerate(_rails)]
    + [(f"small_rail{i}", "Al7075", b) for i, b in enumerate(_small_rails)]
    + [(f"shear{i}", "Al6061", b) for i, b in enumerate(_shear)]
    + [(f"solar{i}", "Si", b) for i, b in enumerate(_solar)]
    + [(f"antenna{i}", "Cu", b) for i, b in enumerate(_antenna)]
    + [item for name, (board, sv, fill) in _boards.items()
       for item in ((f"{name}_board", "FR4", board), (name, fill, sv))]
)
SENSITIVE = tuple(_boards)


def volume(bounds):
    x0, x1, y0, y1, z0, z1 = bounds
    return (x1 - x0) * (y1 - y0) * (z1 - z0)


def component(name):
    return next(c for c in COMPONENTS if c[0] == name)


def build(particle, energy, energy_grid, N_particle, temperature=None, output="output",
          void_density=0.0):
    """
    MC/DC simulation of the CubeSat with a `particle` source of `energy` (eV, or an
    [energy, pdf] table) on the six faces. Tallies: `<name>` track-length flux binned
    in `energy_grid` for every component (volume-integrated, per source particle).
    Photons use element compositions; protons and neutrons use nuclides at
    `temperature` [K]. Proton materials take the Bragg-additive stopping power of
    `stopping_<material>.h5` in MCDC_LIB (proton/prepare_lib.py); the void is silicon at
    `void_density` [atoms/b-cm].
    """
    import mcdc

    materials = {}
    for name in NUCLIDES:
        if particle == "photon":
            materials[name] = mcdc.Material(name=name, element_composition=ELEMENTS[name])
        else:
            materials[name] = mcdc.Material(
                name=name, nuclide_composition=NUCLIDES[name], temperature=temperature
            )
            if particle == "proton":
                materials[name].add_stopping_power(f"stopping_{name}")

    planes = {}

    def plane(axis, value, bc="none"):
        key = (axis, value)
        if key not in planes:
            make = {"x": mcdc.Surface.PlaneX, "y": mcdc.Surface.PlaneY,
                    "z": mcdc.Surface.PlaneZ}[axis]
            planes[key] = make(**{axis: value}, boundary_condition=bc)
        return planes[key]

    def region(bounds, bc="none"):
        x0, x1, y0, y1, z0, z1 = bounds
        return (+plane("x", x0, bc) & -plane("x", x1, bc) & +plane("y", y0, bc)
                & -plane("y", y1, bc) & +plane("z", z0, bc) & -plane("z", z1, bc))

    outer = region(OUTER, "vacuum")
    cells = {name: mcdc.Cell(region=region(bounds), fill=materials[fill])
             for name, fill, bounds in COMPONENTS}
    void = outer
    for cell in cells.values():
        void = void & ~cell.region
    # The void is an empty material (an empty composition is not accepted)
    if particle == "photon":
        empty = mcdc.Material(name="void", element_composition={"Si": 0.0})
    else:
        empty = mcdc.Material(name="void", nuclide_composition={"Si28": void_density},
                              temperature=temperature)
        if particle == "proton":
            empty.add_stopping_power("stopping_Si")
    void_cell = mcdc.Cell(region=void, fill=empty)

    # Inward white (cosine-law) sources on the six faces: a uniform isotropic
    # incident angular flux 1 / (pi * OUTER_AREA) per source particle
    inset = 1.0e-6
    lo, hi = OUTER[0] + inset, OUTER[1] - inset
    sources = []
    for axis in range(3):
        for side, value in ((1.0, lo), (-1.0, hi)):
            bounds = [[lo, hi], [lo, hi], [lo, hi]]
            bounds[axis] = [value, value]
            direction = [0.0, 0.0, 0.0]
            direction[axis] = side
            sources.append(mcdc.Source(
                x=bounds[0], y=bounds[1], z=bounds[2], white_direction=direction,
                energy=energy, particle_type=particle, probability=1.0 / 6.0))

    tallies = [mcdc.Tally(name=name, cell=cell, scores=["flux"], particle_type=particle,
                          energy=energy_grid) for name, cell in cells.items()]
    # Two-bin SV tallies [E_grid_0, E_grid_-2), [E_grid_-2, E_grid_-1]: the standard
    # error of each part directly (bins of one history are correlated)
    tallies += [mcdc.Tally(name=f"{name}_split", cell=cells[name], scores=["flux"],
                           particle_type=particle,
                           energy=[energy_grid[0], energy_grid[-2], energy_grid[-1]])
                for name in SENSITIVE]

    simulation = mcdc.Simulation(output)
    simulation.set_model(list(cells.values()) + [void_cell])
    simulation.set_sources(sources)
    simulation.set_tallies(tallies)
    simulation.settings.N_particle = int(N_particle)
    simulation.settings.output_name = output
    simulation.settings.active_bank_buffer = 2000
    simulation.settings.use_progress_bar = False
    return simulation
