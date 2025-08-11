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
import unittest as ut
import numpy as np

from meanfieldpb.volume_microgel import VolumeMicrogel
from meanfieldpb.surface_microgel import SurfaceMicrogel
from meanfieldpb.Swelling.osmotic_pressure import (
    OsmoticPressureCalculator,
    crosslinked_polymer_contribution,
    uncrosslinked_polymer_contribution,
    fe_polymer_contribution,
)
from meanfieldpb.Swelling.polymer_network import (
    CrosslinkedPolymerNetwork,
    UncrosslinkedPolymerNetwork,
    FEPolymerNetwork,
)


class OsmoticPressureTest(ut.TestCase):
    r_i = 0.9 # Example internal ratio
    a = 50.0  # Example radius in nm
    b = r_i * a  # Example internal radius in nm
    a0 = 10.0  # Example dry radius in nm
    N_mpc = 100  # Example number of monomeric units per chain
    N_chains = 10  # Example number of chains
    N_crosslinks = 5  # Example number of crosslinks
    chi_parameter = 0.1  # Example Flory interaction parameter

    susp_vol = VolumeMicrogel(
        a=a,
        Z_a=1.0,
        Z_b=1.0,
        lb=0.71,
        vol_frac=0.01,
        c_salt=0.001,
        charge_type="strong",
    )
    susp_shell = SurfaceMicrogel(
        a=a,
        b=b,
        Z_a=1.0,
        Z_b=1.0,
        lb=0.71,
        vol_frac=0.01,
        c_salt=0.001,
        charge_type="strong",
    )

    pi_ref_crosslinked = -0.0004617322304753722
    pi_ref_uncrosslinked = -0.0003073413542022543
    pi_ref_fe = -0.0003440312554653544

    places = 7  # Number of decimal places for comparison

    def setUp(self):
        self.crosslinked_network = CrosslinkedPolymerNetwork(
            a=self.a,
            a0=self.a0,
            N_mpc=self.N_mpc,
            N_chains=self.N_chains,
            N_crosslinks=self.N_crosslinks,
            chi_parameter=self.chi_parameter,
        )
        self.uncrosslinked_network = UncrosslinkedPolymerNetwork(
            a=self.a,
            a0=self.a0,
            N_mpc=self.N_mpc,
            N_chains=self.N_chains,
            N_crosslinks=self.N_crosslinks,
            chi_parameter=self.chi_parameter,
        )
        self.fe_network = FEPolymerNetwork(
            a=self.a,
            a0=self.a0,
            N_mpc=self.N_mpc,
            N_chains=self.N_chains,
            N_crosslinks=self.N_crosslinks,
            chi_parameter=self.chi_parameter,
        )

    def test_crosslinked_polymer_contribution(self):
        result = crosslinked_polymer_contribution(self.crosslinked_network)
        self.assertAlmostEqual(result, self.pi_ref_crosslinked, places=self.places)

    def test_uncrosslinked_polymer_contribution(self):
        result = uncrosslinked_polymer_contribution(self.uncrosslinked_network)
        self.assertAlmostEqual(result, self.pi_ref_uncrosslinked, places=self.places)

    def test_fe_polymer_contribution(self):
        result = fe_polymer_contribution(self.fe_network)
        self.assertAlmostEqual(result, self.pi_ref_fe, places=self.places)

    def test_exception_on_invalid_parameters(self):
        with self.assertRaises(ValueError):
            CrosslinkedPolymerNetwork(
                a=-1,
                a0=self.a0,
                N_mpc=self.N_mpc,
                N_chains=self.N_chains,
                N_crosslinks=self.N_crosslinks,
                chi_parameter=self.chi_parameter,
            )
        with self.assertRaises(ValueError):
            UncrosslinkedPolymerNetwork(
                a=self.a,
                a0=-1,
                N_mpc=self.N_mpc,
                N_chains=self.N_chains,
                chi_parameter=self.chi_parameter,
            )
        with self.assertRaises(ValueError):
            FEPolymerNetwork(
                a=self.a,
                a0=self.a0,
                N_mpc=-1,
                N_chains=self.N_chains,
                chi_parameter=self.chi_parameter,
            )

    def test_osmotic_pressure_calculator(self):
        calculators = [
            OsmoticPressureCalculator(self.susp_vol, self.crosslinked_network),
            OsmoticPressureCalculator(self.susp_vol, self.uncrosslinked_network),
            OsmoticPressureCalculator(self.susp_vol, self.fe_network),
        ]
        for calculator, val in zip(
            calculators,
            [self.pi_ref_crosslinked, self.pi_ref_uncrosslinked, self.pi_ref_fe],
        ):
            result = calculator.calculate_polymer_contribution()
            self.assertAlmostEqual(result, val, places=self.places)

    def test_invalid_microgel_suspension(self):
        with self.assertRaises(TypeError):
            OsmoticPressureCalculator("invalid_suspension", self.crosslinked_network)

        with self.assertRaises(TypeError):
            OsmoticPressureCalculator(self.susp_vol, "invalid_network")

    def test_calculate_microion_contribution(self):
        for architecture in [self.susp_vol, self.susp_shell]:
            calculator = OsmoticPressureCalculator(architecture, self.crosslinked_network)

            with self.assertRaises(AssertionError):
                calculator.calculate_microion_contribution()

            r = np.linspace(1e-8, architecture.R_cell, 5000)
            y_init = np.zeros((2, r.size))
            architecture.solve_nonlin_PB(r, y_init)
            result = calculator.calculate_microion_contribution()
            # print(f"Microion contribution for {architecture}: {result}")
            self.assertIsInstance(result, float)
            self.assertGreaterEqual(result, 0.0)  # Assuming microion contribution is non-negative


if __name__ == "__main__":
    ut.main()
