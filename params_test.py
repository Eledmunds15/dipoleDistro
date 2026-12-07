"""Parameter set used by the regression tests -- NOT a material model.

Mostly pure Al (from scripts/Al_reference.py), with placeholder edge drag and
the BCC placeholder screw mobility, so that both populations can run.
"""

from params_bcc import PARAMS_BCC

PARAMS_TEST = {
    # Geometry and elasticity
    "b": 0.286e-9,            # Burgers vector [m]
    "Omega": 1.66e-29,        # atomic volume [m^3]
    "G_300": 25.4e9,          # shear modulus at 300 K [Pa]
    "G_T_coeff": 0.5,         # -(T_m/G_300) dG/dT
    "T_m": 933.0,            # melting temperature [K]
    "nu": 0.34,               # Poisson's ratio
    "M": 3.06,                # Taylor factor

    # Self-diffusion
    "D0": 1.7e-4,             # pre-exponential [m^2/s]
    "Q_SD_eV": 1.47,          # activation energy [eV]

    # Obstacles and structure
    "attack_freq": 1e11,      # attempt frequency [s^-1]
    # obstacle energy [eV]: peak force 0.8 nN times width b
    "dG0_obstacle_eV": 0.8e-9 * 0.286e-9 / 1.602176634e-19,
    "N_g": 3,                 # number of active slip directions
    "N_dip": 32,              # number of dipole height bins
    "d_min_factor_e": 6.0,    # edge spontaneous annihilation distance / b
    "d_min_factor_s": 6.0,    # screw, / b (PLACEHOLDER)
    "k_Lambda": 30.0,         # mean free path constant
    "f_mob": 1e-4,            # mobile fraction of single dislocations
    "alpha": 0.19,            # dislocation interaction coefficient
    "damp_fac": 0.9,          # dipole decomposition damping

    # Edge drag (PLACEHOLDERS, not sourced values for Al)
    "B0e": 0.0,
    "B1e": 6e-8,
}

# Screw mobility (PLACEHOLDERS shared with the BCC set, not values for Al)
for _key in ("B0s", "B1s", "Bk", "H0", "T0", "tau_P", "p_kink", "q_kink", "a0", "a1"):
    PARAMS_TEST[_key] = PARAMS_BCC[_key]
