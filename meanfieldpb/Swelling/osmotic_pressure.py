#
# This file is part of MeanFieldPB.
#
# Copyright (C) 2025 The MeanFieldPB Project
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
from dataclasses import dataclass
import numpy as np
from scipy.integrate import simpson

from meanfieldpb.surface_microgel import SurfaceMicrogel
from meanfieldpb.suspension import Suspension
from meanfieldpb.volume_microgel import VolumeMicrogel
from meanfieldpb.suspension_permeable import SuspensionPermeable
from meanfieldpb.Swelling.polymer_network import (
    PolymerNetwork,
    CrosslinkedPolymerNetwork,
    UncrosslinkedPolymerNetwork,
    FEPolymerNetwork,
)
from meanfieldpb.util import (
    derivative_self_energy_surface_microgel,
    derivative_self_energy_volume_microgel,
)
from meanfieldpb.Swelling import pressures


def geometric_factor(microgel_suspension: SuspensionPermeable):
    return -1 / (4 * np.pi * microgel_suspension.a**2)


# Strategies for calculating osmotic pressure contributions -------------------
def volume_self_contribution(microgel_suspension: VolumeMicrogel):
    factor = geometric_factor(microgel_suspension)
    return factor * derivative_self_energy_volume_microgel(
        microgel_suspension.Z, microgel_suspension.lb, microgel_suspension.a
    )


def surface_self_contribution(microgel_suspension: SurfaceMicrogel):
    # Implement the calculation logic for surface microgels
    factor = geometric_factor(microgel_suspension)
    return factor * derivative_self_energy_surface_microgel(
        microgel_suspension.Z, microgel_suspension.lb, microgel_suspension.a
    )


# Strategy for calculating polymer pressure contributions ---------------------
def crosslinked_polymer_contribution(network: CrosslinkedPolymerNetwork):
    return pressures.pi_g_crosslinked(
        network.a / network.sigma,
        network.a0 / network.sigma,
        network.N_monomers,
        network.N_chains,
        network.chi_parameter,
    )


def uncrosslinked_polymer_contribution(network: UncrosslinkedPolymerNetwork):
    return pressures.pi_g(
        network.a / network.sigma,
        network.a0 / network.sigma,
        network.N_monomers,
        network.N_chains,
        network.N_mpc,
        network.chi_parameter,
    )


def fe_polymer_contribution(network: FEPolymerNetwork):
    return pressures.pi_g_Langevin(
        network.a / network.sigma,
        network.a0 / network.sigma,
        network.N_monomers,
        network.N_chains,
        network.N_mpc,
        network.chi_parameter,
    )


# Strategy for calculating microion contributions ---------------------


def inner_ionic_charge(microgel_suspension: SuspensionPermeable):
    """
    Calculate the contribution of inner ions to the osmotic pressure.
    This is a placeholder function and should be implemented based on specific requirements.
    """
    return (
        microgel_suspension.cation_valence * microgel_suspension.N_inner_cations()
        + microgel_suspension.anion_valence * microgel_suspension.N_inner_anions()
    )


def _inner_density_moment(
    microgel_suspension: VolumeMicrogel, species_density: np.ndarray, moment: callable
):
    """
    Calculate given density moment integrated inside the microgel.

    Parameters:
    microgel_suspension (VolumeMicrogel): The microgel suspension instance.
    species_density (np.ndarray): The density of the species to be integrated.
    moment (callable): A function representing the moment of the distribution to be calculated.

    Returns:
    float: The calculated density moment.
    """

    inside = (
        microgel_suspension.r < microgel_suspension.a
    )  # Check if the radius is inside the particle
    r_in = microgel_suspension.r[
        inside
    ]  # Filter the radius to only include those inside the particle
    if len(r_in) == 0:
        return 0.0

    species_density_in = species_density[
        inside
    ]  # Get the species density for the inside particles

    return simpson(
        microgel_suspension.conversion_factor
        * species_density_in
        * microgel_suspension._geometry_differential(r_in)
        * moment(r_in),
        r_in,
    )


def volume_microion_contribution(microgel_suspension: VolumeMicrogel):
    # zeroth moment contribution
    zeroth_moment = inner_ionic_charge(microgel_suspension)
    # second moment contribution
    second_moment = _inner_density_moment(
        microgel_suspension, microgel_suspension.cation_density(), lambda r: r**2
    ) - _inner_density_moment(
        microgel_suspension, microgel_suspension.anion_density(), lambda r: r**2
    )
    factor = 3 * microgel_suspension.Zlba / (2 * microgel_suspension.a**2)
    factor2 = 1 / microgel_suspension.a**2
    return (
        factor
        * (zeroth_moment - second_moment / factor2)
        * geometric_factor(microgel_suspension)
    )


def surface_microion_contribution(microgel_suspension: SurfaceMicrogel):
    factor = 3 * microgel_suspension.Zlba / (2 * microgel_suspension.a**2)
    return (
        factor
        * inner_ionic_charge(microgel_suspension)
        * geometric_factor(microgel_suspension)
    )


# Osmotic Pressure Calculator -------------------------------------------------
@dataclass
class OsmoticPressureCalculator:
    """ """

    microgel_suspension: Suspension
    network: PolymerNetwork

    def __post_init__(self):
        if not isinstance(self.microgel_suspension, (VolumeMicrogel, SurfaceMicrogel)):
            raise TypeError(
                "microgel_suspension must be an instance of VolumeMicrogel or SurfaceMicrogel"
            )
        if not isinstance(self.network, PolymerNetwork):
            raise TypeError(
                "network must be an instance of PolymerNetwork or its subclasses"
            )

    def calculate_polymer_contribution(self):
        """ """
        if isinstance(self.network, CrosslinkedPolymerNetwork):
            return crosslinked_polymer_contribution(self.network)
        elif isinstance(self.network, UncrosslinkedPolymerNetwork):
            return uncrosslinked_polymer_contribution(self.network)
        elif isinstance(self.network, FEPolymerNetwork):
            return fe_polymer_contribution(self.network)
        else:
            raise TypeError(
                "network must be an instance of CrosslinkedPolymerNetwork, UncrosslinkedPolymerNetwork, or FEPolymerNetwork"
            )

    def calculate_self_contribution(self):
        """ """
        if isinstance(self.microgel_suspension, VolumeMicrogel):
            return volume_self_contribution(self.microgel_suspension)
        elif isinstance(self.microgel_suspension, SurfaceMicrogel):
            return surface_self_contribution(self.microgel_suspension)

    def calculate_microion_contribution(self):
        """ """
        assert isinstance(
            self.microgel_suspension, (VolumeMicrogel, SurfaceMicrogel)
        ), (
            "microgel_suspension must be an instance of VolumeMicrogel or SurfaceMicrogel"
        )
        assert self.microgel_suspension.elec_field is not None, (
            "microgel_suspension.elec_field must be calculated"
        )
        if isinstance(self.microgel_suspension, VolumeMicrogel):
            return volume_microion_contribution(self.microgel_suspension)
        elif isinstance(self.microgel_suspension, SurfaceMicrogel):
            return surface_microion_contribution(self.microgel_suspension)

    def total_osmotic_pressure(self):
        """ """
        polymer_contribution = self.calculate_polymer_contribution()
        self_contribution = self.calculate_self_contribution()
        microion_contribution = self.calculate_microion_contribution()

        return polymer_contribution + self_contribution + microion_contribution
