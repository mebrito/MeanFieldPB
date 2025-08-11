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
from scipy.integrate import simpson
from meanfieldpb.suspension import Suspension
import numpy as np


class SuspensionPermeable(Suspension):
    """
    Abstract base class for permeable suspensions.
    This class extends the Suspension class to include methods for calculating
    the number of particles inside the suspension based on their density and
    the geometry differential.
    """

    def __init__(self, a, Z, lb, c_salt, charge_type):
        """
        Initialize the SuspensionPermeable class with parameters for the suspension.
        
        Parameters:
        a (float): Particle radius in [nm].
        Z (float): Charge of the particle.
        lb (float): Bjerrum length in [nm].
        c_salt (float): Salt concentration in [mM].
        charge_type (str): Type of charge ('strong' or 'weak').
        """
        super().__init__(a, Z, lb, c_salt, charge_type)

    def _N_inner(self, species_density: np.ndarray):
        """
        Calculate the number of particles inside the suspension based on species density and geometry differential.
        """
        
        inside = self.r < self.a  # Check if the radius is inside the particle
        r_in = self.r[inside]  # Filter the radius to only include those inside the particle
        if len(r_in) == 0:
            return 0.0
        
        species_density_in = species_density[inside]  # Get the species density for the inside particles

        return simpson(
            self.conversion_factor * species_density_in * self._geometry_differential(r_in),
            r_in,
        )
    
    def N_inner_cations(self):
        """
        Calculate the number of cations  inside the microgel.
        """ 
        return self._N_inner(self.cation_density())
    
    def N_inner_anions(self):
        """
        Calculate the number of anions inside the microgel.
        """
        return self._N_inner(self.anion_density())

    def net_charge(self):
        """
        Calculate the net charge inside the microgel.
        
        Returns:
        float: The net charge inside the microgel.
        """
        return self.Z + self.cation_valence * self.N_inner_cations() + self.anion_valence * self.N_inner_anions()