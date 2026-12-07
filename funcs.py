import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

# ==============================================================================
# Main Loop
# ==============================================================================

def init_grid(T, sigma_over_G, p):
    """Compute temperature dependent shear modulus and initialise the grid for dipole distribution"""

    G = g_modulus(T, p)
    b = p["b"]

    sigma = sigma_over_G * G

    tau = sigma / p["M"]

    h_spon = p["h_spon_factor"] * b
    h_hat = dipole_capture_height(tau, G, p, "edge")

    if h_hat <= h_spon:
        raise ValueError(f"Applied stress {sigma}Pa exceeds dipole stability")

    delta = h_hat / h_spon
    i = np.arange(1, p["N_dip"] + 1)

    h_l = h_spon * (delta) ** ((i - 1) / p["N_dip"])
    h_u = h_spon * (delta) ** ((i) / p["N_dip"])
    dh = h_u - h_l

    return G, tau, h_spon, h_hat, delta, h_l, h_u, dh, sigma


def compute_kinetics(rho_sgl, chi, T, grid_data, p):
    """Compute densities, climb velocity array v_c, glide velocity, v_g, and shear rate gamma_dot"""

    G, tau, h_spon, h_hat, delta, h_l, h_u, dh, sigma = grid_data

    b = p["b"]
    k_B = p["k_B"]
    N_g = p["N_g"]

    # Get the total desities of dislocations
    rho_dip = np.sum(chi * dh)  # Eq. 2 (chi = drho_dip/dh)
    rho_tot = rho_sgl + rho_dip

    # Mean Free Path
    Lambda = mean_free_path(rho_tot, p)

    # Effective thermal stress
    tau_eff = max(tau - p["alpha"] * G * b * (rho_tot) ** 0.5, 0)

    # Calculate the glide velocity
    if tau_eff <= 0.0:
        v_g = 0.0
    else:
        ell0_sq = 1.0 / ((rho_sgl + 0.5 * rho_dip) * (N_g - 1) / N_g)
        ell0 = ell0_sq**0.5

        ell = ell0 * ((G * b) / (tau_eff * ell0)) ** (1 / 3)

        delta_x = b  # width of forest dislocation is equal to burgers vector
        delta_G0 = p["F_hat_box"] * delta_x

        v_g1 = p["nu_g"] * (ell0_sq / ell) * np.exp((-1 * delta_G0) / (k_B * T))
        # v_g2 = np.exp((tau_eff*b*ell*delta_x)/(k_B*T))-(np.exp((tau_eff*b)/(k_B*T))*(ell*delta_x-ell0_sq))
        v_g2 = np.exp(tau_eff * b * ell * delta_x / (k_B * T)) - np.exp(
            tau_eff * b * (ell * delta_x - ell0_sq) / (k_B * T)
        )

        v_g = v_g1 * v_g2  # Eq. 11
        v_g = max(v_g, 0.0)  # Make sure that glide velocity can't be negative

    gamma_dot = p["f_mob"] * rho_sgl * b * v_g  # Eq. 13

    D_SD = p["D0"] * np.exp(-p["Q_SD"] / (k_B * T))

    v_c1 = p["A_prime"] / (2 * np.pi * (1 - p["nu"]))
    v_c2 = np.exp((-1 * G * b**3) / (10 * k_B * T)) + (
        2 * (N_g - 1) * Lambda * b * rho_tot
    ) / (N_g)

    # v_c3 = (p['gamma_SF']**2*D_SD*b*np.log(delta))/(G*k_B*T*(h_u-h_l)) #
    v_c3 = (p["gamma_SF"] ** 2 * D_SD * b * np.log(h_u / h_l)) / (
        G * k_B * T * (h_u - h_l)
    )

    v_c = v_c1 * v_c2 * v_c3  # Eq. 10

    return rho_dip, rho_tot, Lambda, v_g, gamma_dot, v_c


def compute_dydt(rho_sgl, chi, T, grid_data, p):
    """Time derivatives of rho_sgl and chi_i (Eqs. 6-7, discretized as in Appendix A)."""
    G, tau, h_spon, h_hat, delta, h_l, h_u, dh, sigma = grid_data
    b, N_g = p["b"], p["N_g"]
    a = 0.9  # damping factor (footnote 2)

    rho_dip, rho_tot, Lambda, v_g, gamma_dot, v_c = compute_kinetics(
        rho_sgl, chi, T, grid_data, p
    )

    pref = 2.0 * gamma_dot / (b * N_g)  # common glide prefactor 2*gamma_dot/(b N_g)

    # Bin edges in reduced height r = h/h_hat
    r_u = h_u / h_hat
    r_l = h_l / h_hat
    dr = r_u - r_l
    dln = np.log((1.0 - a * r_u) / (1.0 - a * r_l))  # Δ ln(1 - a r) across each bin

    # ---------- chi_i : glide-induced reactions (Eq. 6 bracket, bin-averaged) ----------
    bin_rho = chi * dh  # dipole density in each bin
    wider = np.cumsum(bin_rho[::-1])[::-1] - bin_rho  # sum over k > i
    exchange_gain = wider + 0.5 * bin_rho  # <∫_h^ĥ chi dh'> over bin i

    # <h / (1 - a h/ĥ)> over bin i  = exchange loss + decomposition loss
    h_eff = h_hat * (-1.0 / a - dln / (a**2 * dr))

    dchi_glide = pref * (rho_sgl + exchange_gain - chi * h_eff)

    # ---------- chi_i : climb (upwind flux toward smaller h) ----------
    flux = chi * v_c  # flux through lower edge of bin i
    flux_in = np.append(flux[1:], 0.0)  # from bin i+1; nothing above ĥ
    dchi_climb = 2.0 * (flux_in - flux) / dh  # outflow of bin 1 = annihilation

    dchi_dt = dchi_glide + dchi_climb

    # ---------- rho_sgl (Eq. 7) ----------
    gen = N_g / (2.0 * Lambda)  # generation
    form = -h_hat * rho_sgl  # dipole formation
    # ∫_bin r (1/(1 - a r) - 1) dr, times ĥ² to return to h
    w = -(dr / a + dln / a**2 + 0.5 * (r_u**2 - r_l**2))
    decomp = h_hat**2 * np.sum(chi * w)  # decomposition -> singles

    drho_sgl_dt = pref * (gen + form + decomp)

    return drho_sgl_dt, dchi_dt


def find_steady_state(T, sig_over_G, p, u_guess=None, t_end=1e10, verbose=False):
    """
    Steady state at (T, sigma/G).

    1. Integrate the ODEs in log variables u = ln[rho_sgl, chi_1..chi_N] until
       the transient has died out (skipped if a warm-start guess u_guess is given).
    2. Refine with a root-find on the scaled log-space rates.

    Returns a dict, or None if no valid (flowing) steady state was found.
    """
    grid = init_grid(T, sig_over_G, p)
    G, tau, h_spon, h_hat, delta, h_l, h_u, dh, sigma = grid
    N = p["N_dip"]

    def dudt(u):
        y = np.exp(np.clip(u, -200.0, 200.0))
        drho, dchi = compute_dydt(y[0], y[1:], T, grid, p)
        return np.concatenate(([drho], dchi)) / y

    def residual(u):
        # Scale by a characteristic rate so glide- and climb-dominated
        # states are judged on the same footing (dimensionless residual).
        y = np.exp(np.clip(u, -200.0, 200.0))
        *_, gdot, v_c = compute_kinetics(y[0], y[1:], T, grid, p)
        scale = max(
            2.0 * gdot / (p["b"] * p["N_g"]) * h_hat, np.max(2.0 * v_c / dh), 1e-30
        )
        return dudt(u) / scale

    # ---- Stage 1: time integration from a low-density start ----
    if u_guess is None:
        rho_taylor = (tau / (p["alpha"] * G * p["b"])) ** 2
        rho_sgl0 = 0.01 * rho_taylor
        chi0 = np.full(N, 1e-6 * rho_sgl0 / (h_hat - h_spon))
        u0 = np.log(np.concatenate(([rho_sgl0], chi0)))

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
    y = np.exp(u_ss)
    rho_sgl, chi = y[0], y[1:]
    rho_dip, rho_tot, Lambda, v_g, gamma_dot, v_c = compute_kinetics(
        rho_sgl, chi, T, grid, p
    )
    tau_star = tau - p["alpha"] * G * p["b"] * np.sqrt(rho_tot)
    eps_dot = gamma_dot / p["M"]

    # Reject the trivial hardened state (tau* = 0 -> no flow) and unconverged results
    if tau_star <= 0 or eps_dot < 1e-20 or res > 1e-6:
        if verbose:
            print(
                f"rejected: tau*={tau_star:.3e}, eps_dot={eps_dot:.3e}, residual={res:.1e}"
            )
        return None

    return dict(
        T=T,
        sig_over_G=sig_over_G,
        eps_dot=eps_dot,
        rho_sgl=rho_sgl,
        rho_dip=rho_dip,
        rho_tot=rho_tot,
        chi=chi,
        tau_star=tau_star,
        residual=res,
        u=u_ss,
        grid=grid,
        sigma=sigma,
    )

# ==============================================================================
# Physics Equations
# ==============================================================================

def g_modulus(T, p):
    """H.J. Frost, M.F. Ashby, Deformation-Mechanism Maps, Pergamon  Press, Oxford, 1982"""
    return p["G_300"] * (1.0 - 0.5 * (T - 300.0) / p["T_m"])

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

def edge_mobility(tau_eff, T, p):
    """Edge dislocation velocity [m/s], Po et al. (2016), Eqs. 3, 4.

    tau_eff : resolved shear stress on the {110} glide plane [Pa]
    T       : temperature [K]
    """

    B = p['B0e'] + p['B1e']*T

    return tau_eff * p['b'] / B # Eq 5. Po et al

def screw_mobility(tau_eff, T, L, p):
    """Screw dislocation velocity [m/s], Po et al. (2016), Eqs. 25, 35, 36.

    tau_eff : resolved shear stress on the {110} glide plane [Pa]
    T       : temperature [K]
    L       : screw segment length [m]
    """
    if tau_eff <= 0.0:
        return 0.0

    # Stress ratio for pure glide-plane shear (no non-glide stresses), Eq. 39
    theta = tau_eff * (1.0 + 0.5 * p["a1"]) / (p["a0"] * p["tau_P"])
    theta = min(theta, 1.0)

    # Kink-pair free energy [J], Eq. 25
    H0 = p["H0"] * 1.602176634e-19  # eV -> J
    dG = H0 * ((1.0 - theta ** p["p_kink"]) ** p["q_kink"] - T / p["T0"])

    # Phonon drag regime
    if dG <= 0.0:
        return tau_eff * p["b"] / (p["B0s"] + p["B1s"] * T)

    # Kink-pair regime
    a_lat = 2.0 * p["b"] / np.sqrt(3.0)  # lattice constant
    h = a_lat * np.sqrt(2.0 / 3.0)       # kink height
    y = np.exp(-dG / (2.0 * p["k_B"] * T))

    # Eq. 36, rearranged so that exp(+dG/2kT) cannot overflow
    inv_B = (2.0 * h * L * y) / (a_lat * p["Bk"] * (2.0 * a_lat + L * y))

    return tau_eff * p["b"] * inv_B * y  # Eq. 35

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

    b, k_B = p["b"], p["k_B"]

    ell0 = calc_ell0(rho_sgl, rho_dip, p["N_g"])  # Eq. 2.63
    ell = calc_ell(ell0, G, b, tau_eff)           # Eq. 2.64
    d_adv = ell0**2 / ell                         # advance per release, Eq. 2.65

    delta_x = b                                   # box obstacle width
    dG = p["F_hat_box"] * delta_x - tau_eff * b * ell * delta_x  # Eqs. 2.57, 2.59

    # Net release rate (forward minus backward jumps), Eq. 2.58
    nu_surmount = p["nu_g"] * np.exp(-dG / (k_B * T)) * -np.expm1(
        -tau_eff * b * ell0**2 / (k_B * T)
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
    D_SD = p["D0"] * np.exp(-p["Q_SD"] / (p["k_B"] * T))

    inv_h = np.log(h_u / h_l) / (h_u - h_l)  # bin average of 1/h

    return (D_SD * p["Omega"] * G * inv_h) / (
        2.0 * np.pi * (1.0 - p["nu"]) * p["k_B"] * T
    )
