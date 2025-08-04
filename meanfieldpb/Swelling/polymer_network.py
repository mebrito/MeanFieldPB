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
    Abstract base class for polymer networks.
    """

    a: float = 0.0  # Radius of the polymer network
    a0: float = 0.0  # Dry radius of the polymer network
    N_mpc: int = 0  # Number of monomeric units per chain
    N_chains: int = 0  # Number of chains in the polymer network
    N_crosslinks: int = 0  # Number of crosslinks in the polymer network
    chi_parameter: float = 0.0  # Flory interaction parameter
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
