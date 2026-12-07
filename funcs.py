from pathlib import Path

import numpy as np
import yaml
from scipy.integrate import solve_ivp
from scipy.optimize import root

K_B = 1.380649e-23  # Boltzmann constant [J/K]
EV = 1.602176634e-19  # 1 eV [J]


# ==============================================================================
# Parameter Loading (YAML)
# ==============================================================================


def load_params(path=Path(__file__).parent / "params.yaml"):
    """Read a parameter file and add the derived values the model needs.

    path : YAML file, by default params.yaml next to this module
    """
    with open(path) as file:
        p = yaml.safe_load(file)

    # PyYAML reads numbers like 1e-4 (no decimal point) as text, so convert them
    p = {k: float(v) if isinstance(v, str) else v for k, v in p.items()}

    # BCC geometry from the lattice parameter, if one is given
    if "a_lattice" in p:
        a = p.pop("a_lattice")
        p["b"] = float(np.sqrt(3.0) * a / 2.0)  # Burgers vector [m]
        p["Omega"] = a**3 / 2.0                 # atomic volume [m^3]

    # Obstacle energy [eV]: peak force times width b
    p["dG0_obstacle_eV"] = p.pop("F_obstacle") * p["b"] / EV

    return p


# ==============================================================================
# Solver
# ==============================================================================


def find_steady_state(T, sig_over_G, p, u_guess=None, t_end=1e7, verbose=False):
    """
    Steady state at (T, sigma/G) for coupled edge and screw populations.

    State vector in log variables: u = ln[rho_e, chi_e (N), rho_s, chi_s (N)].
    1. Integrate the ODEs until the transient has died out (skipped if a
       warm-start guess u_guess is given).
    2. Refine with a root-find on the scaled log-space rates.

    Returns a dict, or None if no valid (flowing) steady state was found.
    """
    grid_e = init_grid(T, sig_over_G, p, "edge")
    grid_s = init_grid(T, sig_over_G, p, "screw")
    G, tau, sigma = grid_e[0], grid_e[1], grid_e[8]
    h_hat_e, dh_e = grid_e[3], grid_e[7]
    dh_s = grid_s[7]
    N = p["N_dip"]

    def unpack(u):
        y = np.exp(np.clip(u, -200.0, 200.0))
        return y[0], y[1 : N + 1], y[N + 1], y[N + 2 :]

    def dudt(u):
        drho_e, dchi_e, drho_s, dchi_s = compute_dydt(*unpack(u), T, grid_e, grid_s, p)
        dy = np.concatenate(([drho_e], dchi_e, [drho_s], dchi_s))
        return dy / np.exp(np.clip(u, -200.0, 200.0))

    def residual(u):
        # Scale by a characteristic rate (dimensionless residual)
        k = compute_kinetics(*unpack(u), T, grid_e, grid_s, p)
        gdot = k["gamma_dot_e"] + k["gamma_dot_s"]
        scale = max(
            2.0 * gdot / (p["b"] * p["N_g"]) * h_hat_e,
            np.max(2.0 * k["v_c"] / dh_e),
            np.max(2.0 * k["v_cs"] / dh_s),
            1e-30,
        )
        return dudt(u) / scale

    # ---- Stage 1: time integration from a low-density start ----
    if u_guess is None:
        rho0 = 0.005 * (tau / (p["alpha"] * G * p["b"])) ** 2
        u0 = []
        for grid in (grid_e, grid_s):
            h_spon, h_hat = grid[2], grid[3]
            chi0 = np.full(N, 1e-6 * rho0 / (h_hat - h_spon))
            u0.append(np.concatenate(([rho0], chi0)))
        u0 = np.log(np.concatenate(u0))

        sol = solve_ivp(
            lambda t, u: dudt(u), (0.0, t_end), u0, method="Radau", rtol=1e-6, atol=1e-8
        )
        if not sol.success:
            if verbose:
                print("integration failed:", sol.message)
            return None
        u_guess = sol.y[:, -1]

    # ---- Stage 2: root refinement ----
    sol_r = root(residual, u_guess, method="hybr", tol=1e-12)
    u_ss = sol_r.x if sol_r.success else u_guess
    res = np.max(np.abs(residual(u_ss)))

    # ---- Evaluate the state ----
    rho_e, chi_e, rho_s, chi_s = unpack(u_ss)
    k = compute_kinetics(rho_e, chi_e, rho_s, chi_s, T, grid_e, grid_s, p)
    tau_star = tau - p["alpha"] * G * p["b"] * np.sqrt(k["rho_tot"])
    eps_dot = (k["gamma_dot_e"] + k["gamma_dot_s"]) / p["M"]

    # Reject locked states (essentially no flow) and unconverged results
    if tau_star <= 0 or eps_dot < 1e-12 or res > 1e-6:
        if verbose:
            print(
                f"rejected: tau*={tau_star:.3e}, eps_dot={eps_dot:.3e}, residual={res:.1e}"
            )
        return None

    return dict(
        T=T,
        sig_over_G=sig_over_G,
        sigma=sigma,
        eps_dot=eps_dot,
        rho_sgl=rho_e + rho_s,
        rho_dip=k["rho_dip_e"] + k["rho_dip_s"],
        rho_tot=k["rho_tot"],
        rho_e=rho_e,
        rho_s=rho_s,
        rho_dip_e=k["rho_dip_e"],
        rho_dip_s=k["rho_dip_s"],
        chi_e=chi_e,
        chi_s=chi_s,
        tau_star=tau_star,
        residual=res,
        u=u_ss,
        grid_e=grid_e,
        grid_s=grid_s,
    )


# ==============================================================================
# Model Assembly
# ==============================================================================


def init_grid(T, sigma_over_G, p, character="edge"):
    """Compute temperature dependent shear modulus and initialise the dipole height grid
    for one character, "edge" or "screw"."""

    G = g_modulus(T, p)
    b = p["b"]

    sigma = sigma_over_G * G

    tau = sigma / p["M"]

    h_hat = dipole_capture_height(tau, G, p, character)  # also rejects a bad character
    h_spon = p["d_min_factor_e" if character == "edge" else "d_min_factor_s"] * b

    if h_hat <= h_spon:
        raise ValueError(f"Applied stress {sigma}Pa exceeds dipole stability")

    delta = h_hat / h_spon
    i = np.arange(1, p["N_dip"] + 1)

    h_l = h_spon * (delta) ** ((i - 1) / p["N_dip"])
    h_u = h_spon * (delta) ** ((i) / p["N_dip"])
    dh = h_u - h_l

    return G, tau, h_spon, h_hat, delta, h_l, h_u, dh, sigma


def compute_kinetics(rho_e, chi_e, rho_s, chi_s, T, grid_e, grid_s, p):
    """Shared structure quantities and per-character velocities and shear rates."""
    G, tau, _, _, _, h_l_e, h_u_e, dh_e, _ = grid_e
    h_l_s, h_u_s, dh_s = grid_s[5], grid_s[6], grid_s[7]  # screw bins

    b = p["b"]

    # Densities: each chi is integrated on its own grid
    rho_dip_e = np.sum(chi_e * dh_e)
    rho_dip_s = np.sum(chi_s * dh_s)

    rho_sgl = rho_e + rho_s
    rho_dip = rho_dip_e + rho_dip_s
    rho_tot = rho_sgl + rho_dip

    # Shared by both characters (mean field)
    Lambda = mean_free_path(rho_tot, p)
    tau_eff = max(tau - p["alpha"] * G * b * rho_tot**0.5, 0)

    # Same obstacles, different free glide laws
    v_e = avg_glide_velocity(tau_eff, T, rho_sgl, rho_dip, G, p, "edge")
    v_s = avg_glide_velocity(tau_eff, T, rho_sgl, rho_dip, G, p, "screw")

    gamma_dot_e = p["f_mob"] * rho_e * b * v_e
    gamma_dot_s = p["f_mob"] * rho_s * b * v_s

    # Climb: edge only
    v_c = avg_climb_velocity(h_l_e, h_u_e, T, G, p)

    # Screw partners approach by cross-slip
    h_s = (h_u_s - h_l_s) / np.log(h_u_s / h_l_s)  # same bin average of 1/h as climb
    L = calc_ell0(rho_sgl, rho_dip, p["N_g"])  # assumed kink-pair segment length
    v_cs = avg_crossslip_velocity(h_s, T, G, L, p)

    return dict(
        rho_dip_e=rho_dip_e, rho_dip_s=rho_dip_s, rho_tot=rho_tot,
        Lambda=Lambda, tau_eff=tau_eff, v_e=v_e, v_s=v_s,
        gamma_dot_e=gamma_dot_e, gamma_dot_s=gamma_dot_s, v_c=v_c, v_cs=v_cs,
    )


def compute_dydt(rho_e, chi_e, rho_s, chi_s, T, grid_e, grid_s, p):
    """Time derivatives of both populations, with cross multiplication."""
    k = compute_kinetics(rho_e, chi_e, rho_s, chi_s, T, grid_e, grid_s, p)

    # Cross multiplication: each character is generated by the other one moving
    gen_e = k["gamma_dot_s"] / (p["b"] * k["Lambda"])
    gen_s = k["gamma_dot_e"] / (p["b"] * k["Lambda"])

    drho_e, dchi_e = population_rates(
        rho_e, chi_e, grid_e, k["gamma_dot_e"], gen_e, k["v_c"], p
    )
    drho_s, dchi_s = population_rates(
        rho_s, chi_s, grid_s, k["gamma_dot_s"], gen_s, k["v_cs"], p
    )

    return drho_e, dchi_e, drho_s, dchi_s


# ==============================================================================
# Population Balance
# ==============================================================================


def population_rates(rho_sgl, chi, grid_data, gamma_dot, gen_rate, v_c, p):
    G, tau, h_spon, h_hat, delta, h_l, h_u, dh, sigma = grid_data

    damp_fac = p["damp_fac"]  # damping factor (footnote 2)

    pref = 2.0 * gamma_dot / (p["b"] * p["N_g"])

    # Bin edges in reduced height r = h/h_hat
    r_u = h_u / h_hat
    r_l = h_l / h_hat
    dr = r_u - r_l
    dln = np.log((1.0 - damp_fac * r_u) / (1.0 - damp_fac * r_l))  # Δ ln(1 - a r) across each bin

    # ---------- chi_i : glide-induced reactions (Eq. 6 bracket, bin-averaged) ----------
    bin_rho = chi * dh  # dipole density in each bin
    wider = np.cumsum(bin_rho[::-1])[::-1] - bin_rho  # sum over k > i
    exchange_gain = wider + 0.5 * bin_rho  # <∫_h^ĥ chi dh'> over bin i

    # <h / (1 - a h/ĥ)> over bin i  = exchange loss + decomposition loss
    h_eff = h_hat * (-1.0 / damp_fac - dln / (damp_fac**2 * dr))

    dchi_glide = pref * (rho_sgl + exchange_gain - chi * h_eff)

    if v_c is None:                     # no out-of-plane motion
        dchi_climb = 0.0
    else:
        flux = chi * v_c
        flux_in = np.append(flux[1:], 0.0)
        dchi_climb = 2.0 * (flux_in - flux) / dh

    form = -h_hat * rho_sgl  # dipole formation
    w = -(dr / damp_fac + dln / damp_fac**2 + 0.5 * (r_u**2 - r_l**2))
    decomp = h_hat**2 * np.sum(chi * w)  # decomposition -> singles

    drho_sgl_dt = gen_rate + pref * (form + decomp)
    return drho_sgl_dt, dchi_glide + dchi_climb


# ==============================================================================
# Material and Geometry
# ==============================================================================


def g_modulus(T, p):
    """H.J. Frost, M.F. Ashby, Deformation-Mechanism Maps, Pergamon  Press, Oxford, 1982"""
    return p["G_300"] * (1.0 - p["G_T_coeff"] * (T - 300.0) / p["T_m"])


def dipole_capture_height(tau, G, p, character):
    """Largest stable dipole glide plane separation [m], Roters (2011), Eq. 4.31.

    tau       : resolved shear stress [Pa]
    G         : shear modulus [Pa]
    character : "edge" (Eq. 4.31a) or "screw" (Eq. 4.31b)
    """
    h_hat = (G * p["b"]) / (8.0 * np.pi * np.abs(tau))

    if character == "edge":
        return h_hat / (1.0 - p["nu"])
    if character == "screw":
        return h_hat
    raise ValueError(f"character must be 'edge' or 'screw', got {character!r}")


def mean_free_path(rho_tot, p):
    """Mean-field dislocation mean free path [m], Eisenlohr 2004, Eq. 2.16.

    rho_tot : total dislocation density, all characters, singles and dipoles [m^-2]
    """
    rho_forest = (p["N_g"] - 1) / p["N_g"] * rho_tot

    return p["k_Lambda"] / np.sqrt(rho_forest)


def calc_ell0(rho_sgl, rho_dip, N_g):
    """Calculate the average are per themal obstacles as per Eisenlohr 2004, Eq. 2.63.

    tau_eff : resolved shear stress on the {110} glide plane [Pa]
    T       : temperature [K]
    L       : screw segment length [m]

    rho_sgl : single dislocation density [m^-2]
    rho_dip : dipole dislocation density [m^-2]
    N_g     : 
    
    """

    return ( 1.0 / ((rho_sgl + 0.5 * rho_dip) * (N_g - 1) / N_g) ) ** 0.5


def calc_ell(ell0, G, b, tau_eff):
    """Calculate the average mean spacing along a dislocation line, as per Eisenlohr 2004 and Freidel 1964.
    
    """

    return ell0 * ((G * b) / (tau_eff * ell0)) ** (1/3)


# ==============================================================================
# Mobility Laws
# ==============================================================================


def edge_mobility(tau_eff, T, p):
    """Edge dislocation velocity [m/s], Po et al. (2016), Eqs. 3, 4.

    tau_eff : resolved shear stress on the {110} glide plane [Pa]
    T       : temperature [K]
    """

    B = p['B0e'] + p['B1e']*T

    return tau_eff * p['b'] / B # Eq 5. Po et al


def screw_mobility(tau_eff, T, L, p):
    """Screw dislocation velocity [m/s], kink pair and phonon drag in series.

    Kink-pair terms follow Po et al. (2016), Eqs. 25, 35, 36. Combining the two
    mobilities in series replaces their regime blending (a modification), so the
    velocity is continuous and never exceeds the drag-limited value.

    tau_eff : resolved shear stress on the {110} glide plane [Pa]
    T       : temperature [K]
    L       : screw segment length [m]
    """
    if tau_eff <= 0.0:
        return 0.0

    # Stress ratio for pure glide-plane shear (no non-glide stresses), Eq. 39
    theta = tau_eff * (1.0 + 0.5 * p["a1"]) / (p["a0"] * p["tau_P"])
    theta = min(theta, 1.0)

    # Kink-pair free energy [J], Eq. 25, with no barrier left once it reaches zero
    H0 = p["H0"] * EV  # eV -> J
    dG = H0 * ((1.0 - theta ** p["p_kink"]) ** p["q_kink"] - T / p["T0"])
    dG = max(dG, 0.0)

    a_lat = 2.0 * p["b"] / np.sqrt(3.0)  # lattice constant
    h = a_lat * np.sqrt(2.0 / 3.0)       # kink height
    y = np.exp(-dG / (2.0 * K_B * T))

    # Mobilities [1/(Pa s)]. Eq. 36 is rearranged so exp(+dG/2kT) cannot overflow
    M_kink = (2.0 * h * L * y**2) / (a_lat * p["Bk"] * (2.0 * a_lat + L * y))
    M_drag = 1.0 / (p["B0s"] + p["B1s"] * T)
    M = M_kink * M_drag / (M_kink + M_drag)

    return tau_eff * p["b"] * M  # Eq. 35


# ==============================================================================
# Average Velocities
# ==============================================================================


def avg_glide_velocity(tau_eff, T, rho_sgl, rho_dip, G, p, character):
    """Average glide velocity [m/s] with obstacle waiting and free glide in series.

    Waiting follows Eisenlohr 2004, Eqs. 2.57-2.59 and 2.63-2.65. Free glide
    between obstacles follows edge_mobility() or screw_mobility() (Po et al.).

    tau_eff : effective (thermal) resolved shear stress [Pa]
    T       : temperature [K]
    rho_sgl : single dislocation density [m^-2]
    rho_dip : dipole dislocation density [m^-2]
    G       : shear modulus [Pa]
    character : "edge" or "screw"
    """
    if character not in ("edge", "screw"):
        raise ValueError(f"character must be 'edge' or 'screw', got {character!r}")

    if tau_eff <= 0.0:
        return 0.0

    b = p["b"]

    ell0 = calc_ell0(rho_sgl, rho_dip, p["N_g"])  # Eq. 2.63
    ell = calc_ell(ell0, G, b, tau_eff)           # Eq. 2.64
    d_adv = ell0**2 / ell                         # advance per release, Eq. 2.65

    delta_x = b                                   # box obstacle width
    dG = p["dG0_obstacle_eV"] * EV - tau_eff * b * ell * delta_x  # Eqs. 2.57, 2.59
    dG = max(dG, 0.0)  # barrier cannot be negative (guard, not in Eisenlohr)

    # Net release rate (forward minus backward jumps), Eq. 2.58
    nu_surmount = p["attack_freq"] * np.exp(-dG / (K_B * T)) * -np.expm1(
        -tau_eff * b * ell0**2 / (K_B * T)
    )

    if character == "edge":
        v_free = edge_mobility(tau_eff, T, p)
    else:
        v_free = screw_mobility(tau_eff, T, ell, p)

    if nu_surmount <= 0.0 or v_free <= 0.0:
        return 0.0

    # Series: the times add
    t_wait = 1.0 / nu_surmount
    t_glide = d_adv / v_free

    return d_adv / (t_wait + t_glide)


def avg_climb_velocity(h_l, h_u, T, G, p):
    """Average climb velocity [m/s] of edge dipole constituents in each height bin.

    Roters (2011), Eq. 4.43 / 7.56, with the average of 1/h taken over each bin
    as in Eisenlohr 2004, Eq. 2.71. Linearised, for undissociated dislocations.

    h_l, h_u : lower and upper bin heights [m] (scalars or arrays)
    T        : temperature [K]
    G        : shear modulus [Pa]
    """
    D_SD = p["D0"] * np.exp(-p["Q_SD_eV"] * EV / (K_B * T))

    inv_h = np.log(h_u / h_l) / (h_u - h_l)  # bin average of 1/h

    return (D_SD * p["Omega"] * G * inv_h) / (
        2.0 * np.pi * (1.0 - p["nu"]) * K_B * T
    )


def avg_crossslip_velocity(h, T, G, L, p):
    """Velocity [m/s] of screw dipole partners towards each other.

    Alternating kink pairs on the two {110} planes at +/-30 deg to {112}
    (mechanism of Gilbert et al. 2011, mobility of Po et al. 2016).

    h : dipole height per bin [m] (array)
    T : temperature [K]
    G : shear modulus [Pa]
    L : kink-pair segment length [m]
    """
    tau = G * p["b"] / (2.0 * np.pi * h)  # attraction from the partner

    v_kink = np.array(
        [np.sqrt(3.0) * screw_mobility(np.sqrt(3.0) / 2.0 * t, T, L, p) for t in tau]
    )
    v_drag = tau * p["b"] / (p["B0s"] + p["B1s"] * T)

    return np.minimum(v_kink, v_drag)  # never faster than free drag
