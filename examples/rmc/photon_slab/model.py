"""
MC/DC model of the photon slab: Al on [0, T] along z, reflective 1 cm x 1 cm lateral faces,
vacuum at z = 0 and z = T, isotropic (white) incident flux of E0 photons on z = 0 with
unit current per unit area. Tallies: fine track-length flux in (z, E, mu) and the
transmitted / reflected current spectra.
"""

import numpy as np

E_MIN = 3.0e4
LINE = 1.0e-7


def grids(T, E0, N_z=40, N_e=60, N_mu=32):
    zf = np.linspace(0.0, T, N_z + 1)
    ef = np.geomspace(E_MIN, E0 * (1.0 - LINE), N_e + 1)
    mf = np.linspace(-1.0, 1.0, N_mu + 1)
    return zf, ef, mf


def build(T, E0, N_particle, output, use_source_bank=False):
    import mcdc
    from physics import DENSITY, ELEMENT

    zf, ef, mf = grids(T, E0)
    material = mcdc.Material(element_composition={ELEMENT: DENSITY})
    sx0 = mcdc.Surface.PlaneX(x=0.0, boundary_condition="reflective")
    sx1 = mcdc.Surface.PlaneX(x=1.0, boundary_condition="reflective")
    sy0 = mcdc.Surface.PlaneY(y=0.0, boundary_condition="reflective")
    sy1 = mcdc.Surface.PlaneY(y=1.0, boundary_condition="reflective")
    sz0 = mcdc.Surface.PlaneZ(z=0.0, boundary_condition="vacuum")
    sz1 = mcdc.Surface.PlaneZ(z=T, boundary_condition="vacuum")
    cell = mcdc.Cell(region=+sx0 & -sx1 & +sy0 & -sy1 & +sz0 & -sz1, fill=material)
    E_full = np.concatenate([ef, [E0 * (1.0 + LINE)]])  # last bin: the E0 line
    mesh = mcdc.MeshStructured("slab", z=zf)
    tallies = [
        mcdc.Tally(name="fine", mesh=mesh, scores=["flux"], particle_type="photon",
                   energy=E_full, mu=mf),
        mcdc.Tally(name="transmitted", surface=sz1, scores=["current-net"],
                   particle_type="photon", energy=E_full),
        mcdc.Tally(name="reflected", surface=sz0, scores=["current-net"],
                   particle_type="photon", energy=E_full),
        # Response totals with their own history errors (sums of correlated bins have none):
        #   in-window collided flux per z cell, slab-integrated collided spectrum, and the
        #   in-window transmitted current
        mcdc.Tally(name="zflux", mesh=mesh, scores=["flux"], particle_type="photon",
                   energy=[ef[0], ef[-1]]),
        mcdc.Tally(name="espec", mesh=mcdc.MeshStructured("whole", z=[0.0, T]),
                   scores=["flux"], particle_type="photon", energy=ef),
        mcdc.Tally(name="trans_total", surface=sz1, scores=["current-net"],
                   particle_type="photon", energy=[ef[0], ef[-1]]),
    ]
    source = mcdc.Source(x=[0.0, 1.0], y=[0.0, 1.0], z=[1.0e-9, 1.0e-9],
                         white_direction=[0.0, 0.0, 1.0], energy=E0, particle_type="photon")
    simulation = mcdc.Simulation(output)
    simulation.set_model([cell])
    simulation.set_sources([source])
    simulation.set_tallies(tallies)
    simulation.settings.N_particle = int(N_particle)
    simulation.settings.N_batch = 1
    simulation.settings.output_name = output
    simulation.settings.use_progress_bar = False
    simulation.settings.use_source_bank = use_source_bank
    return simulation, tallies
