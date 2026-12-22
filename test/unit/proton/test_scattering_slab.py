"""Proton beam through a thin slab, against the PDG multiple-scattering formula."""

import math

import h5py
import numpy as np
import pytest

import mcdc
import mcdc.numba_types as type_
from mcdc.constant import PARTICLE_PROTON
from mcdc.transport.physics.proton import condensed_interactions
from mcdc.transport.physics.util import evaluate_proton_xs_energy_grid
from mcdc.transport.rng import split_seed

AVOGADRO = 6.022e23
PROTON_REST_ENERGY = 938.272e6  # eV
RADIATION_LENGTH = 24.01  # g/cm2, aluminum
N_PARTICLE = 10000


def _write_aluminum(path):
    """Al27 with negligible energy loss and no nuclear reactions."""
    with h5py.File(path / "proton-Al27.h5", "w") as file:
        file.attrs["format"] = "mcdc-data"
        file.attrs["format-version"] = "0.1.0"
        file["atomic-number"] = 13
        file["mass-number"] = 27
        file["atomic-weight-ratio"] = 27.0
        file["excitation-level"] = 0
        file["fissionable"] = False
        file["radiation-length"] = RADIATION_LENGTH
        file["radiation-length"].attrs["unit"] = "g/cm2"
        table = file.create_group("stopping-power")
        table.attrs["type"] = "table"
        table["grid"] = [1.0e3, 1.0e10]
        table["grid"].attrs["unit"] = "eV"
        table["value"] = [1.0, 1.0]
        table["value"].attrs["unit"] = "eV-cm2/g"
        table["interpolation/laws"] = ["linear"]
        table["interpolation/boundaries"] = [2]


def _pdg_plane_angle(energy, areal_density):
    """PDG Review of Particle Physics, passage of particles through matter."""
    gamma = 1.0 + energy / PROTON_REST_ENERGY
    beta = math.sqrt(1.0 - 1.0 / gamma**2)
    momentum = gamma * beta * PROTON_REST_ENERGY
    x = areal_density / RADIATION_LENGTH
    return (
        13.6e6 / (beta * momentum) * math.sqrt(x) * (1 + 0.038 * math.log(x / beta**2))
    )


def test_slab_scattering_angle_matches_pdg(tmp_path, monkeypatch, prepare_simulation):
    _write_aluminum(tmp_path)
    monkeypatch.setenv("MCDC_LIB", str(tmp_path))

    energy = 10.0e6
    thickness = 0.1
    density = 2.7
    sigma = _pdg_plane_angle(energy, density * thickness)

    material = mcdc.Material(number_density={"Al27": density * AVOGADRO / 27.0 / 1e24})

    def configure(simulation):
        simulation.settings.proton_transport.active = True
        simulation.settings.condensed_interactions()

    simulation_container, data = prepare_simulation(
        cells=[mcdc.Cell(fill=material)], configure=configure
    )

    theta = np.zeros(N_PARTICLE)
    for i in range(N_PARTICLE):
        particle = np.zeros(1, dtype=type_.particle)
        particle[0]["alive"] = True
        particle[0]["particle_type"] = PARTICLE_PROTON
        particle[0]["E"] = energy
        particle[0]["w"] = 1.0
        particle[0]["ux"] = 1.0
        particle[0]["rng_seed"] = split_seed(np.uint64(i), np.uint64(1))
        interaction = np.zeros(1, dtype=type_.interaction_data)
        condensed_interactions(
            particle, interaction, thickness, simulation_container[0], data
        )
        theta[i] = math.acos(particle[0]["ux"])

    # Two independent Gaussian planes: P(theta < k sigma) = 1 - exp(-k^2 / 2)
    for k in (1.0, 2.0):
        expected = 1.0 - math.exp(-0.5 * k**2)
        error = math.sqrt(expected * (1.0 - expected) / N_PARTICLE)
        assert np.mean(theta < k * sigma) == pytest.approx(expected, abs=4.0 * error)


def test_energy_above_the_library_is_an_error():
    nuclide = np.zeros(1, dtype=type_.nuclide)[0]
    data = np.array([1.0e6, 100.0e6, 200.0e6])
    nuclide["proton_xs_energy_grid_offset"] = 0
    nuclide["proton_xs_energy_grid_length"] = len(data)

    assert evaluate_proton_xs_energy_grid(200.0e6, nuclide, data)[0] == 1
    with pytest.raises(ValueError, match="Proton energy 200100000 eV is above"):
        evaluate_proton_xs_energy_grid(200.1e6, nuclide, data)
