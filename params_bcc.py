import numpy as np

_a = 2.87e-10  # lattice parameter [m]

PARAMS_BCC = {
    # ==========================================================================
    # Crystallography
    # ==========================================================================
    "b": np.sqrt(3.0) * _a / 2.0,  # Burgers vector [m]
    "Omega": _a**3 / 2.0,          # atomic volume [m^3]
    "M": 3.06,                     # Taylor factor
    "N_g": 3,                      # number of active slip directions

    # ==========================================================================
    # Experiment / handbooks
    # ==========================================================================
    # Elasticity
    "G_300": 80e9,                 # shear modulus at 300 K [Pa]
    "G_T_coeff": 0.5,              # -(T_m/G_300) dG/dT
    "T_m": 1800.0,                 # melting temperature [K]
    "nu": 0.29,                    # Poisson's ratio

    # Self-diffusion
    "D0": 2e-4,                    # pre-exponential [m^2/s]
    "Q_SD_eV": 2.7,                # activation energy [eV]

    # ==========================================================================
    # Atomistics (MD, NEB, DFT)
    # ==========================================================================
    # Edge mobility (Po et al. law)
    # Drag from Queyreau et al. (2011), PRB 84, 064106: B(T) = 6.7e-7 T for
    # {110} edges, MD at 100-450 K with the Mendelev et al. (2003) Fe potential
    "B0e": 0.0,                    # [Pa s]
    "B1e": 6.7e-7,                 # [Pa s/K]

    # Screw mobility (Po et al.)
    "B0s": 1e-4,                   # [Pa s]
    "B1s": 1e-7,                   # [Pa s/K]
    "Bk": 8e-5,                    # kink drag [Pa s]
    "H0": 0.8,                     # kink-pair enthalpy [eV]
    "T0": 700.0,                   # [K]
    "tau_P": 1e9,                  # Peierls stress [Pa]
    "p_kink": 0.5,                 # kink-pair energy profile exponent
    "q_kink": 1.5,                 # kink-pair energy profile exponent
    "a0": 1.0,                     # yield criterion coefficient
    "a1": 0.0,                     # non-Schmid coefficient

    # Spontaneous annihilation distances, in units of b (PLACEHOLDERS)
    "d_min_factor_e": 6.0,
    "d_min_factor_s": 6.0,

    # ==========================================================================
    # Calibration (fit to experiment or DDD)
    # ==========================================================================
    "attack_freq": 1e11,           # attempt frequency [s^-1]
    # obstacle energy [eV]: 1 nN force times width b
    "dG0_obstacle_eV": 1e-9 * (np.sqrt(3.0) * _a / 2.0) / 1.602176634e-19,
    "k_Lambda": 30.0,              # mean free path constant
    "f_mob": 1e-4,                 # mobile fraction of single dislocations
    "alpha": 0.19,                 # dislocation interaction coefficient
    "damp_fac": 0.9,               # dipole decomposition damping

    # ==========================================================================
    # Numerical choice
    # ==========================================================================
    "N_dip": 32,                   # number of dipole height bins
}
