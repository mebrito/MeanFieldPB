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
from dataclasses import field
from abc import ABC


@dataclass
class PolymerNetwork(ABC):
    """
    Abstract base class for polymer networks in swelling calculations.
    
    This class provides the fundamental framework for modeling polymer networks
    with different crosslinking and swelling behaviors. It encapsulates the
    basic structural and thermodynamic parameters common to all polymer network
    types used in mean-field calculations.
    
    The class implements validation of input parameters and automatic calculation
    of derived quantities such as the total number of monomers in the network.
    
    Parameters
    ----------
    a : float, default=0.0
        Current radius of the spherical polymer network [nm]. Represents the
        swollen state radius for networks that can undergo volume changes.
    a0 : float, default=0.0
        Dry (reference) radius of the polymer network [nm]. The radius in
        the absence of solvent, used as reference state for swelling calculations.
    N_mpc : int, default=0
        Number of monomeric units per chain. Determines the length of individual
        polymer chains in the network.
    N_chains : int, default=0
        Number of polymer chains in the network. Together with N_mpc determines
        the total polymer content.
    N_crosslinks : int, default=0
        Number of crosslinks in the polymer network. Affects network topology
        and elastic properties.
    chi_parameter : float, default=0.0
        Flory-Huggins interaction parameter χ. Characterizes the thermodynamic
        quality of the solvent for the polymer. χ > 0.5 indicates poor solvent,
        χ < 0.5 indicates good solvent, χ = 0.5 indicates theta solvent.
    sigma : float, default=0.355
        Monomer size [nm]. Characteristic length scale of individual monomers,
        typically on the order of 0.3-0.4 nm for common polymers.
    N_monomers : int
        Total number of monomers in the network. Calculated automatically
        as N_mpc × N_chains + N_crosslinks. Not included in __init__.
        
    Raises
    ------
    ValueError
        If any of a, a0, N_mpc, N_chains, or N_crosslinks is negative.
        
    Notes
    -----
    This is an abstract base class and cannot be instantiated directly.
    Use one of the concrete subclasses:
    - CrosslinkedPolymerNetwork: For permanently crosslinked networks
    - UncrosslinkedPolymerNetwork: For uncrosslinked polymer solutions
    - FEPolymerNetwork: For networks with finite extensibility constraints
    
    The total monomer count includes both chain monomers and crosslink points,
    assuming each crosslink contributes one effective monomer unit to the
    network structure.
    
    Examples
    --------
    This class is abstract, but typical usage in subclasses:
    
    >>> # Example with a crosslinked network (conceptual)
    >>> network = SomeConcreteNetwork(
    ...     a=50.0,           # 50 nm current radius
    ...     a0=30.0,          # 30 nm dry radius  
    ...     N_mpc=100,        # 100 monomers per chain
    ...     N_chains=500,     # 500 chains
    ...     N_crosslinks=50,  # 50 crosslinks
    ...     chi_parameter=0.4 # Good solvent conditions
    ... )
    >>> print(network.N_monomers)  # Will be 50050
    """

    a: float = 0.0  # Radius of the polymer network in nm
    a0: float = 0.0  # Dry radius of the polymer network in nm
    N_mpc: int = 0  # Number of monomeric units per chain
    N_chains: int = 0  # Number of chains in the polymer network
    N_crosslinks: int = 0  # Number of crosslinks in the polymer network
    chi_parameter: float = 0.0  # Flory interaction parameter
    sigma: float = 0.355  # Monomer size in nm
    N_monomers: int = field(
        init=False
    )  # Total number of monomers: N_mpc * N_chains + N_crosslinks

    def __post_init__(self):
        """
        Post-initialization to calculate the total number of monomers.
        """
        if (
            self.a < 0
            or self.a0 < 0
            or self.N_mpc < 0
            or self.N_chains < 0
            or self.N_crosslinks < 0
        ):
            raise ValueError(
                "a, a0, N_mpc, N_chains, and N_crosslinks must be greater than or equal to zero."
            )
        self.N_monomers = (
            self.N_mpc * self.N_chains + self.N_crosslinks
        )  # Total number of monomers including crosslinks


@dataclass
class CrosslinkedPolymerNetwork(PolymerNetwork):
    """
    Represents a cross-linked polymer network.
    """


@dataclass
class UncrosslinkedPolymerNetwork(PolymerNetwork):
    """
    Represents an uncross-linked polymer network.
    """


@dataclass
class FEPolymerNetwork(PolymerNetwork):
    """
    Represents a polymer network with chains with finite extensibility.
    """
