from numba import njit

####

import mcdc.mcdc_get as mcdc_get
import mcdc.transport.mesh as mesh_module
import mcdc.transport.physics as physics
import mcdc.transport.util as util

from mcdc.constant import (
    AXIS_T,
    AXIS_X,
    AXIS_Y,
    AXIS_Z,
    COINCIDENCE_TOLERANCE,
    COINCIDENCE_TOLERANCE_TIME,
    INF,
    NEUTRON_REACTION_CAPTURE,
    NEUTRON_REACTION_FISSION,
    NEUTRON_REACTION_TOTAL,
    SCORE_FLUX,
    SCORE_DENSITY,
    SCORE_COLLISION,
    SCORE_CAPTURE,
    SCORE_FISSION,
    SCORE_FLUX_MOMENT,
    SCORE_FLUX_MU_Z_ENERGY_SLOPE,
    MOMENT_ENERGY,
    MOMENT_MU,
    MOMENT_Z,
    SCORE_CURRENT_NET,
    SCORE_CURRENT_IN,
    SCORE_CURRENT_OUT,
    SCORE_ENERGY_DEPOSITION,
    SCORE_FLUX_XYZ,
    SCORE_FLUX_XYZ_LAST,
)
from mcdc.transport.geometry.interface import check_cell
from mcdc.transport.geometry.surface import get_normal_component
from mcdc.transport.tally.filter import get_filter_indices

# ======================================================================================
# Surface-crossing
# ======================================================================================


@njit
def surface_crossing(
    particle_container,
    surface,
    tally,
    simulation,
    data,
):
    particle = particle_container[0]
    sub_ID = tally["sub_ID"]
    surface_crossing_tally = simulation["surface_crossing_tallies"][sub_ID]

    # Get filter indices
    i_mu, i_azi, i_energy, i_time = get_filter_indices(
        particle_container,
        tally,
        data,
    )

    # No score if outside non-changing phase-space bins
    if i_mu == -1 or i_azi == -1 or i_energy == -1 or i_time == -1:
        return

    # Tally index
    idx_base = (
        tally["bin_offset"]
        + i_mu * tally["stride_mu"]
        + i_azi * tally["stride_azi"]
        + i_energy * tally["stride_energy"]
        + i_time * tally["stride_time"]
    )

    # Flux
    speed = physics.particle_speed(particle_container, simulation, data)
    mu = get_normal_component(particle_container, speed, surface, data)
    flux = particle["w"] / abs(mu)

    # Non-cell-filtered score
    if not surface_crossing_tally["cell_filtered"]:
        for i_score in range(tally["scores_length"]):
            score_type = mcdc_get.tally.scores(i_score, tally, data)

            score = 0.0
            if score_type == SCORE_CURRENT_NET:
                score = flux * mu
            elif score_type == SCORE_CURRENT_IN:
                if mu < 0.0:
                    score = particle["w"]
            elif score_type == SCORE_CURRENT_OUT:
                if mu > 0.0:
                    score = particle["w"]

            util.atomic_add(data, idx_base + i_score, score)
        return

    # Cell-filtered score
    previous_cell_ID = particle["cell_ID"]
    filter_cell_ID = surface_crossing_tally["cell_filter_ID"]
    filter_cell = simulation["cells"][filter_cell_ID]
    was_in_filter_cell = previous_cell_ID == filter_cell_ID
    now_in_filter_cell = check_cell(particle_container, filter_cell, simulation, data)
    entered_filter_cell = not was_in_filter_cell and now_in_filter_cell
    exited_filter_cell = was_in_filter_cell and not now_in_filter_cell
    for i_score in range(tally["scores_length"]):
        score_type = mcdc_get.tally.scores(i_score, tally, data)

        score = 0.0
        if score_type == SCORE_CURRENT_NET:
            if exited_filter_cell:
                score = particle["w"]
            elif entered_filter_cell:
                score = -particle["w"]
        elif score_type == SCORE_CURRENT_IN:
            if entered_filter_cell:
                score = particle["w"]
        elif score_type == SCORE_CURRENT_OUT:
            if exited_filter_cell:
                score = particle["w"]

        util.atomic_add(data, idx_base + i_score, score)


# ======================================================================================
# Interaction
# ======================================================================================


@njit
def interaction(interaction_data_container, tally, simulation, data):
    """Score a discrete or condensed contribution using its saved incoming state."""
    interaction_data = interaction_data_container[0]
    sub_ID = tally["sub_ID"]
    interaction_tally = simulation["interaction_tallies"][sub_ID]

    # Get filter indices
    i_mu, i_azi, i_energy, i_time = get_filter_indices(
        interaction_data_container["incident_particle"], tally, data
    )

    # No score if outside non-changing phase-space bins
    if i_mu == -1 or i_azi == -1 or i_energy == -1 or i_time == -1:
        return

    # Mesh tally indices if needed
    i_x, i_y, i_z = 0, 0, 0
    if interaction_tally["mesh_filtered"]:
        mesh = simulation["meshes"][interaction_tally["mesh_filter_ID"]]
        i_x, i_y, i_z = mesh_module.get_indices(
            interaction_data_container["incident_particle"], mesh, simulation, data
        )

        # No score outside mesh bins
        if i_x == -1 or i_y == -1 or i_z == -1:
            return

    # Tally index
    idx_base = (
        tally["bin_offset"]
        + i_mu * tally["stride_mu"]
        + i_azi * tally["stride_azi"]
        + i_energy * tally["stride_energy"]
        + i_time * tally["stride_time"]
    )
    if interaction_tally["mesh_filtered"]:
        idx_base += (
            +i_x * interaction_tally["mesh_stride_x"]
            + i_y * interaction_tally["mesh_stride_y"]
            + i_z * interaction_tally["mesh_stride_z"]
        )

    # Score
    for i_score in range(tally["scores_length"]):
        score_type = mcdc_get.tally.scores(i_score, tally, data)
        score = 0.0
        if score_type == SCORE_ENERGY_DEPOSITION:
            score = interaction_data["energy_deposition"]
        util.atomic_add(data, idx_base + i_score, score)


# ======================================================================================
# Tracklength tally
# ======================================================================================


@njit
def tracklength(particle_container, distance, tally, simulation, data):
    particle = particle_container[0]
    sub_ID = tally["sub_ID"]
    tracklength_tally = simulation["tracklength_tallies"][sub_ID]

    # Get filter indices
    i_mu, i_azi, i_energy, i_time = get_filter_indices(
        particle_container,
        tally,
        data,
    )

    # No score if outside non-changing phase-space bins
    if i_mu == -1 or i_azi == -1 or i_energy == -1:
        return

    # Particle/track properties
    x = particle["x"]
    y = particle["y"]
    z = particle["z"]
    t = particle["t"]
    ux = particle["ux"]
    uy = particle["uy"]
    uz = particle["uz"]
    ut = 1.0 / physics.particle_speed(particle_container, simulation, data)
    x_final = x + ux * distance
    y_final = y + uy * distance
    z_final = z + uz * distance
    t_final = t + ut * distance

    # No score if particle does not cross the time bins. Tracks shorter than
    # the coincidence tolerance still score: electron lifetimes are below it.
    t_min = mcdc_get.tally.time(0, tally, data)
    t_max = mcdc_get.tally.time_last(tally, data)
    if t_final <= t_min or t > t_max - COINCIDENCE_TOLERANCE_TIME:
        return

    # Get the appropriate time index if the filter starts in the future
    if t < t_min + COINCIDENCE_TOLERANCE_TIME:
        i_time = 0

    # ==============================
    # Mesh tally preparation [START]
    #   - Get mesh bin indices
    #   - Return if it's outside mesh grid

    # Mesh axis indices
    i_x, i_y, i_z = 0, 0, 0
    if tracklength_tally["mesh_filtered"]:
        mesh = simulation["meshes"][tracklength_tally["mesh_filter_ID"]]

        # Mesh axis indices
        i_x, i_y, i_z = mesh_module.get_indices(
            particle_container, mesh, simulation, data
        )

        # No score if particle does not cross the mesh bins
        # Also get the appropriate index if needed
        x_min = mesh_module.get_x(0, mesh, simulation, data)
        x_max = mesh_module.get_x(mesh["Nx"], mesh, simulation, data)
        if ux > 0.0:
            if (
                x_final < x_min + COINCIDENCE_TOLERANCE
                or x > x_max - COINCIDENCE_TOLERANCE
            ):
                return
            if x < x_min + COINCIDENCE_TOLERANCE:
                i_x = 0
        else:
            if (
                x < x_min + COINCIDENCE_TOLERANCE
                or x_final > x_max - COINCIDENCE_TOLERANCE
            ):
                return
            if x > x_max - COINCIDENCE_TOLERANCE:
                i_x = mesh["Nx"]
        #
        y_min = mesh_module.get_y(0, mesh, simulation, data)
        y_max = mesh_module.get_y(mesh["Ny"], mesh, simulation, data)
        if uy > 0.0:
            if (
                y_final < y_min + COINCIDENCE_TOLERANCE
                or y > y_max - COINCIDENCE_TOLERANCE
            ):
                return
            if y < y_min + COINCIDENCE_TOLERANCE:
                i_y = 0
        else:
            if (
                y < y_min + COINCIDENCE_TOLERANCE
                or y_final > y_max - COINCIDENCE_TOLERANCE
            ):
                return
            if y > y_max - COINCIDENCE_TOLERANCE:
                i_y = mesh["Ny"]
        #
        z_min = mesh_module.get_z(0, mesh, simulation, data)
        z_max = mesh_module.get_z(mesh["Nz"], mesh, simulation, data)
        if uz > 0.0:
            if (
                z_final < z_min + COINCIDENCE_TOLERANCE
                or z > z_max - COINCIDENCE_TOLERANCE
            ):
                return
            if z < z_min + COINCIDENCE_TOLERANCE:
                i_z = 0
        else:
            if (
                z < z_min + COINCIDENCE_TOLERANCE
                or z_final > z_max - COINCIDENCE_TOLERANCE
            ):
                return
            if z > z_max - COINCIDENCE_TOLERANCE:
                i_z = mesh["Nz"]

    # Mesh tally preparation [END]
    # ============================

    # Tally base index
    idx_base = (
        tally["bin_offset"]
        + i_mu * tally["stride_mu"]
        + i_azi * tally["stride_azi"]
        + i_energy * tally["stride_energy"]
        + i_time * tally["stride_time"]
    )
    if tracklength_tally["mesh_filtered"]:
        idx_base += (
            i_x * tracklength_tally["mesh_stride_x"]
            + i_y * tracklength_tally["mesh_stride_y"]
            + i_z * tracklength_tally["mesh_stride_z"]
        )

    # Sweep through the distance
    distance_swept = 0.0
    while distance_swept < distance - COINCIDENCE_TOLERANCE:
        # The next time grid
        t_next = mcdc_get.tally.time(i_time + 1, tally, data)

        # Get the distance to score in this segment
        if t_final < t_next - COINCIDENCE_TOLERANCE_TIME:
            distance_scored = distance - distance_swept
        else:
            distance_scored = (t_next - t) / ut

        # ===========================================
        # Mesh tally grid crossing evaluation [START]
        #   - Determine smaller distance and which
        #     axis is crossed

        axis_crossed = AXIS_T
        if tracklength_tally["mesh_filtered"]:
            mesh = simulation["meshes"][tracklength_tally["mesh_filter_ID"]]

            # x-direction
            if ux == 0.0:
                dx = INF
            else:
                if ux > 0.0:
                    x_next = mesh_module.get_x(i_x + 1, mesh, simulation, data)
                    x_next = min(x_next, x_final)
                else:
                    x_next = mesh_module.get_x(i_x, mesh, simulation, data)
                    x_next = max(x_next, x_final)
                dx = (x_next - x) / ux
            if dx <= distance_scored:
                axis_crossed = AXIS_X
                distance_scored = dx

            # y-direction
            if uy == 0.0:
                dy = INF
            else:
                if uy > 0.0:
                    y_next = mesh_module.get_y(i_y + 1, mesh, simulation, data)
                    y_next = min(y_next, y_final)
                else:
                    y_next = mesh_module.get_y(i_y, mesh, simulation, data)
                    y_next = max(y_next, y_final)
                dy = (y_next - y) / uy
            if dy <= distance_scored:
                axis_crossed = AXIS_Y
                distance_scored = dy

            # z-direction
            if uz == 0.0:
                dz = INF
            else:
                if uz > 0.0:
                    z_next = mesh_module.get_z(i_z + 1, mesh, simulation, data)
                    z_next = min(z_next, z_final)
                else:
                    z_next = mesh_module.get_z(i_z, mesh, simulation, data)
                    z_next = max(z_next, z_final)
                dz = (z_next - z) / uz
            if dz <= distance_scored:
                axis_crossed = AXIS_Z
                distance_scored = dz

        # Mesh tally grid crossing evaluation [END]
        # =========================================

        # Score
        flux = distance_scored * particle["w"]
        for i_score in range(tally["scores_length"]):
            score_type = mcdc_get.tally.scores(i_score, tally, data)
            score = 0.0
            if score_type == SCORE_FLUX:
                score = flux
            elif score_type == SCORE_DENSITY:
                speed = physics.particle_speed(particle_container, simulation, data)
                score = flux / speed
            elif score_type == SCORE_COLLISION:
                score = flux * physics.macro_xs(
                    NEUTRON_REACTION_TOTAL, particle_container, simulation, data
                )
            elif score_type == SCORE_CAPTURE:
                score = flux * physics.macro_xs(
                    NEUTRON_REACTION_CAPTURE, particle_container, simulation, data
                )
            elif score_type == SCORE_FISSION:
                score = flux * physics.macro_xs(
                    NEUTRON_REACTION_FISSION, particle_container, simulation, data
                )
            elif SCORE_FLUX_MOMENT < score_type <= SCORE_FLUX_MU_Z_ENERGY_SLOPE:
                # Flux times the linear Legendre polynomials of the requested
                #   variables within their bins (bit field, see mcdc.constant)
                moment = score_type - SCORE_FLUX_MOMENT
                score = flux
                if moment & MOMENT_ENERGY:
                    E_low = mcdc_get.tally.energy(i_energy, tally, data)
                    E_high = mcdc_get.tally.energy(i_energy + 1, tally, data)
                    score *= (2.0 * particle["E"] - E_low - E_high) / (E_high - E_low)
                if moment & MOMENT_Z:
                    # The polynomial is linear along the straight segment inside the
                    #   cell, so its segment average is its midpoint value
                    mesh = simulation["meshes"][tracklength_tally["mesh_filter_ID"]]
                    z_low = mesh_module.get_z(i_z, mesh, simulation, data)
                    z_high = mesh_module.get_z(i_z + 1, mesh, simulation, data)
                    z_mid = z + 0.5 * distance_scored * uz
                    score *= (2.0 * z_mid - z_low - z_high) / (z_high - z_low)
                if moment & MOMENT_MU:
                    grid_mu = mcdc_get.tally.mu_all(tally, data)
                    mu_low = grid_mu[i_mu]
                    mu_high = grid_mu[i_mu + 1]
                    score *= (2.0 * uz - mu_low - mu_high) / (mu_high - mu_low)
            elif SCORE_FLUX_XYZ <= score_type <= SCORE_FLUX_XYZ_LAST:
                mesh = simulation["meshes"][tracklength_tally["mesh_filter_ID"]]
                score = flux * _segment_legendre_mean(
                    score_type - SCORE_FLUX_XYZ,
                    x,
                    y,
                    z,
                    ux,
                    uy,
                    uz,
                    distance_scored,
                    mesh_module.get_x(i_x, mesh, simulation, data),
                    mesh_module.get_x(i_x + 1, mesh, simulation, data),
                    mesh_module.get_y(i_y, mesh, simulation, data),
                    mesh_module.get_y(i_y + 1, mesh, simulation, data),
                    mesh_module.get_z(i_z, mesh, simulation, data),
                    mesh_module.get_z(i_z + 1, mesh, simulation, data),
                )
            util.atomic_add(data, idx_base + i_score, score)

        # Accumulate distance swept
        distance_swept += distance_scored

        # Move the 4D position
        if tracklength_tally["mesh_filtered"]:
            x += distance_scored * ux
            y += distance_scored * uy
            z += distance_scored * uz
        t += distance_scored * ut

        # Increment index and check if out of bounds
        if axis_crossed == AXIS_T:
            i_time += 1
            idx_base += tally["stride_time"]
            if i_time == tally["time_length"] - 1:
                return
        elif tracklength_tally["mesh_filtered"]:
            mesh = simulation["meshes"][tracklength_tally["mesh_filter_ID"]]
            if axis_crossed == AXIS_X:
                if ux > 0.0:
                    i_x += 1
                    if i_x == mesh["Nx"]:
                        return
                    idx_base += tracklength_tally["mesh_stride_x"]
                else:
                    i_x -= 1
                    if i_x == -1:
                        return
                    idx_base -= tracklength_tally["mesh_stride_x"]
            elif axis_crossed == AXIS_Y:
                if uy > 0.0:
                    i_y += 1
                    if i_y == mesh["Ny"]:
                        return
                    idx_base += tracklength_tally["mesh_stride_y"]
                else:
                    i_y -= 1
                    if i_y == -1:
                        return
                    idx_base -= tracklength_tally["mesh_stride_y"]
            elif axis_crossed == AXIS_Z:
                if uz > 0.0:
                    i_z += 1
                    if i_z == mesh["Nz"]:
                        return
                    idx_base += tracklength_tally["mesh_stride_z"]
                else:
                    i_z -= 1
                    if i_z == -1:
                        return
                    idx_base -= tracklength_tally["mesh_stride_z"]


# =============================================================================
# Eigenvalue tally
# =============================================================================


# 4-point Gauss-Legendre on [0, 1]: exact for the degree <= 6 products of
#   _segment_legendre_mean
_GL4_T = (0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262)
_GL4_W = (0.17392742256872692, 0.32607257743127307, 0.32607257743127307, 0.17392742256872692)


@njit
def _legendre(n, t):
    if n == 0:
        return 1.0
    if n == 1:
        return t
    return 1.5 * t * t - 0.5


@njit
def _segment_legendre_mean(
    order, x, y, z, ux, uy, uz, distance, x_low, x_high, y_low, y_high, z_low, z_high
):
    """
    Mean over the straight segment (x, y, z) + s u, s in [0, distance], of
    P_a(x~) P_b(y~) P_c(z~), with x~ = (2x - x_low - x_high) / (x_high - x_low) in the
    cell and order = a + 3 b + 9 c. The product is a polynomial of degree a + b + c <= 6
    in s, so the 4-point rule is exact.
    """
    a = order % 3
    b = (order // 3) % 3
    c = order // 9
    total = 0.0
    for q in range(4):
        s = _GL4_T[q] * distance
        tx = (2.0 * (x + s * ux) - x_low - x_high) / (x_high - x_low)
        ty = (2.0 * (y + s * uy) - y_low - y_high) / (y_high - y_low)
        tz = (2.0 * (z + s * uz) - z_low - z_high) / (z_high - z_low)
        total += _GL4_W[q] * _legendre(a, tx) * _legendre(b, ty) * _legendre(c, tz)
    return total


@njit
def eigenvalue_tally(particle_container, distance, simulation, data):
    particle = particle_container[0]
    flux = distance * particle["w"]

    # Get nu-fission
    nuSigmaF = physics.neutron_production_xs(
        NEUTRON_REACTION_FISSION, particle_container, simulation, data
    )

    # Fission production (needed even during inactive cycle)
    util.atomic_add(simulation["eigenvalue_tally_nuSigmaF"], 0, flux * nuSigmaF)

    # Done, if inactive
    if not simulation["cycle_active"]:
        return

    # ==================================================================================
    # Neutron density
    # ==================================================================================

    v = physics.particle_speed(particle_container, simulation, data)
    n_density = flux / v
    util.atomic_add(simulation["eigenvalue_tally_n"], 0, n_density)

    # Maximum neutron density
    if simulation["n_max"] < n_density:
        simulation["n_max"] = n_density

    # ==================================================================================
    # TODO: Delayed neutron precursor density
    # ==================================================================================
    return
    # Get the decay-wighted multiplicity
    total = 0.0
    if simulation["settings"]["neutron_multigroup_mode"]:
        g = particle["g"]
        for j in range(J):
            nu_d = mcdc_get.material.mgxs_nu_d(g, j, material, data)
            decay = mcdc_get.material.mgxs_decay_rate(j, material, data)
            total += nu_d / decay
    else:
        E = P["E"]
        for i in range(material["N_nuclide"]):
            ID_nuclide = material["nuclide_IDs"][i]
            nuclide = simulation["nuclides"][ID_nuclide]
            if not nuclide["fissionable"]:
                continue
            for j in range(J):
                nu_d = get_nu_group(NU_FISSION_DELAYED, nuclide, E, j)
                decay = nuclide["ce_decay"][j]
                total += nu_d / decay

    SigmaF = physics.macro_xs(
        NEUTRON_REACTION_FISSION, particle_container, simulation, data
    )
    C_density = flux * total * SigmaF / simulation["k_eff"]
    util.atomic_add(simulation["eigenvalue_tally_C"], 0, C_density)

    # Maximum precursor density
    if simulation["C_max"] < C_density:
        simulation["C_max"] = C_density
