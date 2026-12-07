"""Run with:  .venv/bin/python -m unittest tests.tests -v"""

import unittest
from pathlib import Path

import numpy as np

import funcs as f

PARAMS_BCC = f.load_params()  # material file: params.yaml
PARAMS_TEST = f.load_params(Path(__file__).parent / "params.yaml")  # frozen test set

# Regression values: (T, sigma/G): (eps_dot, rho_sgl, rho_dip)
# These record what the code currently produces, not experimental truth.
# Update them only after a change that is MEANT to alter the results.
BASELINE = {
    (500, 0.0003): (2.645386e-05, 1.012689e+12, 6.946188e+11),
    (500, 0.0006): (1.852913e-04, 3.893198e+12, 2.508621e+12),
    (500, 0.001): (7.829722e-04, 1.050015e+13, 6.439507e+12),
    (600, 0.0003): (4.201994e-03, 8.987056e+11, 4.500740e+11),
    (600, 0.0006): (2.724701e-02, 3.406458e+12, 1.610700e+12),
    (600, 0.001): (1.087046e-01, 9.100449e+12, 4.083663e+12),
    (800, 0.0003): (1.178383e-02, 4.736945e+11, 4.225907e+09),
    (800, 0.0006): (9.412095e-02, 1.891308e+12, 1.659044e+10),
    (800, 0.001): (4.351374e-01, 5.246102e+12, 4.537540e+10),
}


class TestBaseline(unittest.TestCase):
    """Steady states of the full model (test parameter set)."""

    def test_steady_states(self):
        for (T, s), expected in BASELINE.items():
            with self.subTest(T=T, sig_over_G=s):
                r = f.find_steady_state(T, s, PARAMS_TEST)
                self.assertIsNotNone(r)
                got = (r["eps_dot"], r["rho_sgl"], r["rho_dip"])
                np.testing.assert_allclose(got, expected, rtol=1e-4)


class TestScrewMobility(unittest.TestCase):
    p = PARAMS_BCC

    def test_never_exceeds_drag_limit(self):
        for T in (300, 600, 900):
            drag = self.p["B0s"] + self.p["B1s"] * T
            for tau in np.geomspace(1e6, 3e9, 30):
                with self.subTest(T=T, tau=tau):
                    v = f.screw_mobility(tau, T, 1e-6, self.p)
                    self.assertLessEqual(v, tau * self.p["b"] / drag)


class TestGeometry(unittest.TestCase):
    p = PARAMS_BCC

    def test_grid_spans_stability_range(self):
        grid = f.init_grid(600, 6e-4, PARAMS_TEST)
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
        edge = f.init_grid(600, 6e-4, PARAMS_TEST, "edge")
        screw = f.init_grid(600, 6e-4, PARAMS_TEST, "screw")
        h_hat_e, h_hat_s = edge[3], screw[3]
        np.testing.assert_allclose(h_hat_s / h_hat_e, 1.0 - PARAMS_TEST["nu"])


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
        D = p["D0"] * np.exp(-p["Q_SD_eV"] * f.EV / (f.K_B * T))
        roters = (D * p["Omega"] / (p["b"] * f.K_B * T)) * (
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
