"""Run with:  .venv/bin/python -m unittest tests -v"""

import unittest

import numpy as np

import funcs as f
from params_bcc import PARAMS_BCC

# Pure Al, copied from scripts/Al_reference.py
PARAMS_AL = {
    "b": 0.286e-9,
    "Omega": 1.66e-29,
    "G_300": 25.4e9,
    "T_m": 933.0,
    "nu": 0.34,
    "nu_g": 1e11,
    "D0": 1.7e-4,
    "Q_SD": 1.47 * 1.602176634e-19,
    "gamma_SF": 0.166,
    "k_B": 1.380649e-23,
    "M": 3.06,
    "F_hat_box": 0.8e-9,
    "N_g": 3,
    "N_dip": 32,
    "h_spon_factor_e": 6.0,
    "h_spon_factor_s": 6.0,  # PLACEHOLDER
    "k_Lambda": 30.0,
    "f_mob": 1e-4,
    "alpha": 0.19,
    "A_prime": 1e3,
    
    # Edge drag: PLACEHOLDERS, not sourced values for Al
    "B0e": 0.0,
    "B1e": 6e-8,

    # Damping Factor
    "damp_fac": 0.9,
}

# Regression values: (T, sigma/G): (eps_dot, rho_sgl, rho_dip)
# These record what the code currently produces, not experimental truth.
# Update them only after a change that is MEANT to alter the results.
BASELINE = {
    (500, 0.0003): (3.286658e-05, 5.998399e+11, 1.132832e+12),
    (500, 0.0006): (2.443647e-04, 2.306655e+12, 4.200850e+12),
    (500, 0.001): (1.089676e-03, 6.227224e+12, 1.100620e+13),
    (600, 0.0003): (5.413324e-03, 5.256968e+11, 8.700408e+11),
    (600, 0.0006): (3.913169e-02, 2.000174e+12, 3.158776e+12),
    (600, 0.001): (1.701584e-01, 5.355963e+12, 8.145442e+12),
    (800, 0.0003): (5.162979e-03, 5.889101e+10, 1.662653e+09),
    (800, 0.0006): (4.116128e-02, 2.346836e+11, 6.500200e+09),
    (800, 0.001): (1.900582e-01, 6.500891e+11, 1.772537e+10),
}


class TestBaseline(unittest.TestCase):
    """Steady states of the full model (Al)."""

    def test_steady_states(self):
        for (T, s), expected in BASELINE.items():
            with self.subTest(T=T, sig_over_G=s):
                r = f.find_steady_state(T, s, PARAMS_AL)
                self.assertIsNotNone(r)
                got = (r["eps_dot"], r["rho_sgl"], r["rho_dip"])
                np.testing.assert_allclose(got, expected, rtol=1e-4)


class TestGeometry(unittest.TestCase):
    p = PARAMS_BCC

    def test_grid_spans_stability_range(self):
        grid = f.init_grid(600, 6e-4, PARAMS_AL)
        _, _, h_spon, h_hat, _, h_l, h_u, dh, _ = grid
        np.testing.assert_allclose([h_l[0], h_u[-1]], [h_spon, h_hat])
        np.testing.assert_allclose(h_l[1:], h_u[:-1])
        np.testing.assert_allclose(dh.sum(), h_hat - h_spon)

    def test_screw_to_edge_capture_height(self):
        edge = f.dipole_capture_height(1e8, 80e9, self.p, "edge")
        screw = f.dipole_capture_height(1e8, 80e9, self.p, "screw")
        self.assertAlmostEqual(screw / edge, 1.0 - self.p["nu"])

    def test_mean_free_path_scaling(self):
        ratio = f.mean_free_path(1e12, self.p) / f.mean_free_path(4e12, self.p)
        self.assertAlmostEqual(ratio, 2.0)

    def test_screw_grid(self):
        edge = f.init_grid(600, 6e-4, PARAMS_AL, "edge")
        screw = f.init_grid(600, 6e-4, PARAMS_AL, "screw")
        h_spon_e, h_hat_e = edge[2], edge[3]
        h_spon_s, h_hat_s = screw[2], screw[3]
        self.assertEqual(h_spon_s, h_spon_e)  # equal placeholder factors
        np.testing.assert_allclose(h_hat_s / h_hat_e, 1.0 - PARAMS_AL["nu"])


class TestGlide(unittest.TestCase):
    p = PARAMS_BCC

    def velocity(self, tau, character):
        return f.avg_glide_velocity(tau, 300, 1e12, 1e12, 80e9, self.p, character)

    def test_no_stress_no_glide(self):
        for c in ("edge", "screw"):
            self.assertEqual(self.velocity(0.0, c), 0.0)

    def test_never_faster_than_free_glide(self):
        tau = 5e6
        ell0 = f.calc_ell0(1e12, 1e12, self.p["N_g"])
        ell = f.calc_ell(ell0, 80e9, self.p["b"], tau)
        self.assertLessEqual(self.velocity(tau, "edge"), f.edge_mobility(tau, 300, self.p))
        self.assertLessEqual(self.velocity(tau, "screw"), f.screw_mobility(tau, 300, ell, self.p))

    def test_unknown_character(self):
        with self.assertRaises(ValueError):
            self.velocity(5e6, "mixed")


class TestClimb(unittest.TestCase):
    p = PARAMS_BCC

    def test_matches_roters_for_narrow_bin(self):
        p, T, G, h = self.p, 800.0, 70e9, 5e-9
        D = p["D0"] * np.exp(-p["Q_SD"] / (p["k_B"] * T))
        roters = (D * p["Omega"] / (p["b"] * p["k_B"] * T)) * (
            G * p["b"] / (2 * np.pi * (1 - p["nu"]) * h)
        )
        got = f.avg_climb_velocity(0.999 * h, 1.001 * h, T, G, p)
        np.testing.assert_allclose(got, roters, rtol=1e-5)

    def test_slower_for_wider_dipoles(self):
        edges = np.geomspace(2e-9, 5e-8, 10)
        v = f.avg_climb_velocity(edges[:-1], edges[1:], 800, 70e9, self.p)
        self.assertTrue(np.all(v > 0))
        self.assertTrue(np.all(np.diff(v) < 0))


if __name__ == "__main__":
    unittest.main()
