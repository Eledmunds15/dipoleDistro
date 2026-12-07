"""BCC parameter set -- PLACEHOLDERS ONLY.

These values are Fe-like in order of magnitude so that the code runs. They are
NOT sourced or calibrated. Replace each with a literature or atomistic value,
and record the source, before using any result.
"""

import numpy as np

_a = 2.87e-10  # lattice parameter [m]

PARAMS_BCC = {
    # Geometry and elasticity
    "b": np.sqrt(3.0) * _a / 2.0,  # Burgers vector [m]
    "Omega": _a**3 / 2.0,          # atomic volume [m^3]
    "G_300": 80e9,                 # shear modulus at 300 K [Pa]
    "T_m": 1800.0,                 # melting temperature [K]
    "nu": 0.29,                    # Poisson's ratio
    "k_B": 1.380649e-23,           # Boltzmann constant [J/K] (exact)

    # Self-diffusion
    "D0": 2e-4,                    # pre-exponential [m^2/s]
    "Q_SD": 2.7 * 1.602176634e-19, # activation energy [J]

    # Obstacles and structure
    "nu_g": 1e11,                  # attempt frequency [s^-1]
    "F_hat_box": 1e-9,             # peak obstacle force [N]
    "N_g": 3,
    "k_Lambda": 30.0,

    # Edge mobility (Po et al.)
    "B0e": 1e-4,                   # [Pa s]
    "B1e": 1e-7,                   # [Pa s/K]

    # Screw mobility (Po et al.)
    "B0s": 1e-4,                   # [Pa s]
    "B1s": 1e-7,                   # [Pa s/K]
    "Bk": 8e-5,                    # kink drag [Pa s]
    "H0": 0.8,                     # kink-pair enthalpy [eV]
    "T0": 700.0,                   # [K]
    "tau_P": 1e9,                  # Peierls stress [Pa]
    "p_kink": 0.5,
    "q_kink": 1.5,
    "a0": 1.0,
    "a1": 0.0,

    # Spontaneous annihilation distances, in units of b (PLACEHOLDERS)
    "h_spon_factor_e": 6.0,
    "h_spon_factor_s": 6.0,

    # Damping Factor
    "damp_fac": 0.9,
}
