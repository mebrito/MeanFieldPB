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
"""
Utility functions for MeanFieldPB calculations.

This module provides helper functions for various calculations in colloidal
and polyelectrolyte systems, including reservoir concentration calculations
for charge-regulated systems and other physical property computations.
"""

import math
import numpy as np


def reservoir_concent(c_Hres: float, c_salt: float, c_ref: float = 1.0) -> float:
    """
    Calculate the reservoir salt concentration for charge-regulated systems.

    This function computes the total reservoir concentration accounting for
    water autodissociation and charge regulation effects. It's particularly
    useful for systems with pH-dependent surface charge where the ionic
    strength must include contributions from both added salt and H⁺/OH⁻ ions.

    Parameters
    ----------
    c_Hres : float
        Hydrogen ion concentration in the reservoir [M].
    c_salt : float
        Added salt concentration in the reservoir [M].
    c_ref : float, optional
        Reference concentration for activity calculations [M]. Default is 1.0.

    Returns
    -------
    float
        Total reservoir ionic concentration [M], including contributions
        from H⁺, Na⁺, and the excess of either H⁺ or OH⁻ ions.

    Notes
    -----
    The calculation accounts for water autodissociation:

    .. math::
        K_w = [H^+][OH^-] = 10^{-14} \\text{ at 25°C}

    The hydroxide concentration is calculated as:

    .. math::
        [OH^-] = \\frac{K_w}{[H^+]}

    If [H⁺] ≥ [OH⁻] (acidic conditions):
        [Na⁺] = c_salt

    If [H⁺] < [OH⁻] (basic conditions):
        [Na⁺] = c_salt + ([OH⁻] - [H⁺])

    The total concentration is: c_res = [H⁺] + [Na⁺]

    Examples
    --------
    For neutral pH conditions:

    >>> c_Hres = 1e-7  # pH = 7
    >>> c_salt = 0.1   # 100 mM NaCl
    >>> c_total = reservoir_concent(c_Hres, c_salt)
    >>> print(f"Total concentration: {c_total:.6f} M")
    Total concentration: 0.100000 M

    For acidic conditions:

    >>> c_Hres = 1e-3  # pH = 3
    >>> c_salt = 0.01  # 10 mM NaCl
    >>> c_total = reservoir_concent(c_Hres, c_salt)
    >>> print(f"Total concentration: {c_total:.6f} M")
    Total concentration: 0.011000 M

    For basic conditions:

    >>> c_Hres = 1e-11  # pH = 11
    >>> c_salt = 0.01   # 10 mM NaCl
    >>> c_total = reservoir_concent(c_Hres, c_salt)
    >>> print(f"Total concentration: {c_total:.6f} M")
    Total concentration: 0.010999 M
    """
    K_w = 10 ** (-14)  # reaction constant autdissociation water
    c_OHres = c_ref**2 * K_w / c_Hres  # [M]
    if c_Hres >= c_OHres:
        c_Nares = c_salt
    else:
        c_Nares = c_salt + (c_OHres - c_Hres)

    return c_Hres + c_Nares


def KaCref(pK, c_ref):
    """
    return in units of c_ref, which is typically 1M
    """
    return 10.0 ** (-pK) * c_ref


def csch(x):
    return 1.0 / (math.sinh(x))


def coth(x):
    return 1.0 / (math.tanh(x))

def self_energy_volume_microgel(Z, lb, a):
    """
    Calculate the electrostatic self-energy of a volume microgel.

    Parameters:
    -----------
    Z : float
        Total charge of the microgel in units of the fundamental charge `e`.
    lb : float
        Bjerrum length in nanometers [nm].
    a : float
        Particle radius in nanometers [nm].

    Returns:
    --------
    float
        The electrostatic self-energy of the microgel.
    """
    return (3 * Z**2 * lb) / (5 * a)

def derivative_self_energy_volume_microgel(Z, lb, a):
    """
    Calculate the derivative of the electrostatic self-energy of a volume microgel with respect to the particle radius.

    Parameters:
    -----------
    Z : float
        Total charge of the microgel in units of the fundamental charge `e`.
    lb : float
        Bjerrum length in nanometers [nm].
    a : float
        Particle radius in nanometers [nm].

    Returns:
    --------
    float
        The derivative of the electrostatic self-energy with respect to the particle radius.
    """
    return -(3 * Z**2 * lb) / (5 * a**2)

def self_energy_surface_microgel(Z, lb, a):
    """
    Calculate the electrostatic self-energy of a surface microgel.

    Parameters:
    -----------
    Z : float
        Total charge of the microgel in units of the fundamental charge `e`.
    lb : float
        Bjerrum length in nanometers [nm].
    a : float
        Particle radius in nanometers [nm].

    Returns:
    --------
    float
        The electrostatic self-energy of the microgel.
    """
    return (Z**2 * lb) / (2 * a)

def derivative_self_energy_surface_microgel(Z, lb, a):
    """
    Calculate the derivative of the electrostatic self-energy of a surface microgel with respect to the particle radius.

    Parameters:
    -----------
    Z : float
        Total charge of the microgel in units of the fundamental charge `e`.
    lb : float
        Bjerrum length in nanometers [nm].
    a : float
        Particle radius in nanometers [nm].

    Returns:
    --------
    float
        The derivative of the electrostatic self-energy with respect to the particle radius.
    """
    return -(Z**2 * lb) / (2 * a**2)

def spherical_differential(r):
    """
    Calculate the differential volume element for a spherical shell at radius r.

    Parameters:
    -----------
    r : float
        Radius at which to calculate the differential volume element [nm].

    Returns:
    --------
    float
        The differential volume element at radius r.
    """
    if isinstance(r, np.ndarray):
        return np.array([4 * math.pi * r_val**2 for r_val in r])
    else:
        return 4 * math.pi * r**2

def cylindrical_differential(r):
    """
    Compute the differential geometry factor for a given radius or array of radii.

    Parameters:
    -----------
    r : float or np.ndarray
        Radius or array of radii for which the geometry factor is computed.

    Returns:
    --------
    float or np.ndarray
        The geometry factor, calculated as `2 * π * r` for each radius.
    """
    if isinstance(r, np.ndarray):
        return np.array([2 * math.pi * r_val for r_val in r])
    else:
        return 2 * math.pi * r