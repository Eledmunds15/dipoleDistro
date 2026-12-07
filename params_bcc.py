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
    # G_300, G_T_coeff, T_m, D0 and Q_SD_eV from Frost & Ashby (1982),
    # Deformation-Mechanism Maps, Table 8.1 (ferromagnetic alpha-Fe).
    # The table adds a non-linear modulus correction above 573 K, which is
    # not implemented here.

    # Elasticity
    "G_300": 64e9,                 # shear modulus at 300 K [Pa]
    "G_T_coeff": 0.81,             # -(T_m/G_300) dG/dT
    "T_m": 1810.0,                 # melting temperature [K]
    "nu": 0.29,                    # Poisson's ratio (not yet sourced)

    # Self-diffusion (lattice)
    "D0": 2e-4,                    # pre-exponential [m^2/s]
    "Q_SD_eV": 2.6,                # activation energy [eV], 251 kJ/mol

    # ==========================================================================
    # Atomistics (MD, NEB, DFT)
    # ==========================================================================
    # Edge mobility (Po et al. law)
    # Drag from Queyreau et al. (2011), PRB 84, 064106: B(T) = 6.7e-7 T for
    # {110} edges, MD at 100-450 K with the Mendelev et al. (2003) Fe potential
    "B0e": 0.0,                    # [Pa s]
    "B1e": 6.7e-7,                 # [Pa s/K]

    # Screw mobility (Po et al. law)
    # Kink-pair barrier from Allera et al. (2025), Nat. Commun. 16, 8367:
    # {110} screws in Fe, machine-learning potential trained on DFT (p.6).
    # Use these four together. This tau_P is over three times the experimental
    # value of about 0.45 GPa (Allera et al. 2026, PRM 10, 103603).
    "H0": 0.8,                     # kink-pair enthalpy [eV]
    "tau_P": 1.55e9,               # Peierls stress [Pa]
    "p_kink": 0.87,                # kink-pair energy profile exponent
    "q_kink": 1.33,                # kink-pair energy profile exponent
    # Activation entropy H0/T0 = 1.6 k_B, the same paper's variational value
    # above about 100 K (p.3). Its harmonic value, 6.3 k_B (T0 = 1470 K),
    # agrees much worse with its MD velocities when used in this mobility law.
    # Validated there only at high stress and up to about 400 K.
    "T0": 5800.0,                  # [K]
    # Kink drag from the screw kink friction, 1.83 m_u/ps, of Swinburne et al.
    # (2013), PRB 87, 064108, Table II (Gordon et al. potential), converted
    # here as Bk = friction / kink height (a*sqrt(2/3))
    "Bk": 1.3e-5,                  # [Pa s]
    # Straight-screw drag, not yet sourced (PLACEHOLDERS)
    "B0s": 1e-4,                   # [Pa s]
    "B1s": 1e-7,                   # [Pa s/K]
    # No non-Schmid effects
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
