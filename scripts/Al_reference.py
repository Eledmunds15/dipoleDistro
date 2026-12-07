import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root
import matplotlib.pyplot as plt
from pathlib import Path

"""
[1] P. Eisenlohr and W. Blum, “Bridging steady-state deformation behavior at low and high temperature by considering dislocation dipole annihilation,” Materials Science and Engineering: A, vol. 400–401, pp. 175–181, Jul. 2005, doi: 10.1016/j.msea.2005.01.069.

"""

# ==============================================================================
# Paths & Options
# ==============================================================================
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "output" / "output_Al_reference"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# Parameters
# ==============================================================================

PARAMS = {
    # Material constants for pure Al (Table 1)
    "b": 0.286e-9,  # Burgers vector [m]
    "Omega": 1.66e-29,  # Atomic volume [m^3]
    "G_300": 25.4e9,  # Shear modulus at 300 K [Pa]
    "T_m": 933.0,  # Melting temperature [K]
    "nu": 0.34,  # Poisson's ratio
    "nu_g": 1e11,  # Attempt frequency [s^-1]
    "D0": 1.7e-4,  # Self-diffusion pre-exponential [m^2/s]
    "Q_SD": 1.47 * 1.602176634e-19,  # 1.47 eV in Joules
    "gamma_SF": 0.166,  # Stacking fault energy [J/m^2]
    "k_B": 1.380649e-23,  # Boltzmann constant [J/K]
    "M": 3.06,  # Taylor factor
    # Thesis Case (i) parameters (Table 2)
    "F_hat_box": 0.8e-9,  # Peak obstacle force [N]
    "N_g": 3,  # Number of active slip systems
    "N_dip": 32,  # Number of dipole height bins
    "h_spon_factor": 6.0,  # d_spon = 6 * b
    "k_Lambda": 30.0,  # Mean free path constant
    "f_mob": 1e-4,  # Mobile fraction of single dislocations
    "alpha": 0.19,  # Dislocation interaction coefficient
    "C_dip": 1.0,  # Dipole strength factor in athermal stress
    "A_prime": 1e3,  # Climb prefactor (Eq. 10)
    "damp_fac": 0.9,  # Damping factor (assumed to be 0.9)
}

# ==============================================================================
# Main Simulation Machinery
# ==============================================================================


def init_grid(T, sigma_over_G, p=PARAMS):
    """Compute temperature dependent shear modulus and initialise the grid for dipole distribution"""

    G = (
        p["G_300"] * (1.0 - 0.5 * (T - 300.0) / p["T_m"])
    )  # From H.J. Frost, M.F. Ashby, Deformation-Mechanism Maps, Pergamon  Press, Oxford, 1982
    b = p["b"]

    sigma = sigma_over_G * G

    tau = sigma / p["M"]

    h_spon = p["h_spon_factor"] * b
    h_hat = (G * b) / (8.0 * np.pi * (1.0 - p["nu"]) * tau)

    if h_hat <= h_spon:
        raise ValueError(f"Applied stress {sigma}Pa exceeds dipole stability")

    delta = h_hat / h_spon
    i = np.arange(1, p["N_dip"] + 1)

    h_l = h_spon * (delta) ** ((i - 1) / p["N_dip"])
    h_u = h_spon * (delta) ** ((i) / p["N_dip"])
    dh = h_u - h_l

    return G, tau, h_spon, h_hat, delta, h_l, h_u, dh, sigma


def compute_kinetics(rho_sgl, chi, T, grid_data, p=PARAMS):
    """Compute densities, climb velocity array v_c, glide velocity, v_g, and shear rate gamma_dot"""

    G, tau, h_spon, h_hat, delta, h_l, h_u, dh, sigma = grid_data

    b = p["b"]
    k_B = p["k_B"]
    N_g = p["N_g"]

    # Get the total desities of dislocations
    rho_dip = np.sum(chi * dh)  # Eq. 2 (chi = drho_dip/dh)
    rho_tot = rho_sgl + rho_dip

    # Mean Free Path
    Lambda = p["k_Lambda"] * (rho_tot**-0.5)  # Eq. 8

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


def compute_dydt(rho_sgl, chi, T, grid_data, p=PARAMS):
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


def find_steady_state(T, sig_over_G, p=PARAMS, u_guess=None, t_end=1e10, verbose=False):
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
# Functions for plotting
# ==============================================================================


def g_modulus(T, p=PARAMS):
    return p["G_300"] * (1.0 - 0.5 * (T - 300.0) / p["T_m"])


def sweep_isotherm(T, sig_grid, p=PARAMS, eps_max=1e3, verbose=False):
    """Steady-state eps_dot vs sigma/G at fixed T, warm-starting each point."""
    out = {"sg": [], "eps": [], "rho_tot": []}
    u_guess = None
    for sg in sig_grid:
        try:
            ss = find_steady_state(T, sg, p=p, u_guess=u_guess, verbose=verbose)
            if ss is None and u_guess is not None:  # warm start failed -> cold start
                ss = find_steady_state(T, sg, p=p, verbose=verbose)
        except ValueError:  # h_hat <= h_spon
            break
        if ss is None:
            u_guess = None
            continue
        out["sg"].append(sg)
        out["eps"].append(ss["eps_dot"])
        out["rho_tot"].append(ss["rho_tot"])
        u_guess = ss["u"]
        if ss["eps_dot"] > eps_max:
            break
    return {k: np.array(v) for k, v in out.items()}


def run_sweeps(p=PARAMS, temps=(200.0, 400.0, 600.0, 800.0), n_pts=40):
    """Steady-state sweeps for all isotherms; shared input for Figs. 1 and 2."""
    sig_grid = np.logspace(-6, -2, n_pts)
    data = {}
    for T in temps:
        data[T] = sweep_isotherm(T, sig_grid, p=p)
        print(f"T = {T:.0f} K: {len(data[T]['sg'])} points")
    return data


def reproduce_fig1(data, p=PARAMS):
    fig, ax = plt.subplots(figsize=(5, 4))

    # Generate a color gradient based on the number of temperature curves
    # 'viridis', 'plasma', or 'coolwarm' are great choices for temperature
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(data)))

    for (T, d), color in zip(data.items(), colors):
        # Use the color from the gradient and pass the temperature to `label`
        ax.loglog(d["sg"], d["eps"], "-", color=color, lw=1.5, label=f"{T:.0f} K")

    ax.set(
        xlim=(1e-6, 1e-2),
        ylim=(1e-10, 1e2),
        xlabel=r"$\sigma/G$",
        ylabel=r"$\dot\varepsilon_s$ / s$^{-1}$",
    )

    # Add the legend at the top left
    ax.legend(
        title=r"$T$", loc="upper left", frameon=False, fontsize=9, title_fontsize=10
    )

    ax.tick_params(which="both", direction="in", top=True, right=True)
    fig.tight_layout()
    plt.savefig(OUTPUT_PATH / "Figure1_Al.png")

    print(f"\nFinished plot 1...")


def reproduce_fig2(data, p=PARAMS, eps0=1e7):
    k_B, b = p["k_B"], p["b"]
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(10, 6))

    # Generate color gradient across temperatures
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(data)))

    for (T, d), color in zip(data.items(), colors):
        G = g_modulus(T, p)
        D_SD = p["D0"] * np.exp(-p["Q_SD"] / (k_B * T))
        y_a = d["eps"] * k_B * T / (D_SD * G * b)  # (a) Mukherjee-Bird-Dorn
        y_b = np.log(eps0 / d["eps"]) * k_B * T / (G * b**3)  # (b) Kocks-Mecking

        # Apply matching colors to both subplots; add label to axa for the legend
        axa.loglog(d["sg"], y_a, "-", color=color, lw=1.5, label=f"{T:.0f} K")
        axb.semilogx(d["sg"], y_b, "-", color=color, lw=1.5)

    # (a) natural creep law, slope 3
    s = np.logspace(-6, -2, 50)
    axa.loglog(s, s**3, "k--", lw=0.8)
    axa.set(
        xlim=(1e-6, 1e-2),
        ylim=(1e-18, 1e6),
        xlabel=r"$\sigma/G$",
        ylabel=r"$\dot\varepsilon_s\,k_B T\,/\,D_{SD}\,G\,b$",
    )

    # Legend at the top left of panel (a)
    axa.legend(
        title=r"$T$", loc="upper left", frameon=False, fontsize=9, title_fontsize=10
    )
    axa.text(0.95, 0.05, "pure Al", transform=axa.transAxes, ha="right", va="bottom")
    axa.set_title("(a)", loc="left", y=-0.12)

    # (b) Q_SD/Gb^3 at 400 and 800 K
    for T_ref in (400.0, 800.0):
        axb.axhline(
            p["Q_SD"] / (g_modulus(T_ref, p) * b**3), color="k", ls="--", lw=0.8
        )
    axb.set(xlim=(1e-6, 1e-2), ylim=(1.2, 0.0), xlabel=r"$\sigma/G$")
    axb.yaxis.tick_right()
    axb.yaxis.set_label_position("right")
    axb.set_ylabel(r"$\ln(\dot\varepsilon_0/\dot\varepsilon_s)\cdot k_B T / G b^3$")

    # Note: In axb, ylim is inverted (1.2 at bottom, 0.0 at top), so y=0.95 is near the bottom-left
    axb.text(0.05, 0.95, "pure Al", transform=axb.transAxes, va="top")
    axb.set_title("(b)", loc="left", y=-0.12)

    for ax in (axa, axb):
        ax.tick_params(which="both", direction="in", top=True, right=True, left=True)
    fig.tight_layout()
    plt.savefig(OUTPUT_PATH / "Figure2_Al.png", dpi=300)

    print("\nFinished plot 2...")


def reproduce_fig3(p=PARAMS):
    fig, ax = plt.subplots(figsize=(5, 6))
    b = p["b"]

    cases = [
        (800.0, 7.8e-5, "#B2182B"),  # Deep red for 800 K
        (400.0, 5.7e-3, "#2166AC"),  # Deep blue for 400 K
    ]

    for i, (T, sg, color) in enumerate(cases):
        ss = find_steady_state(T, sg, p=p, verbose=True)
        if ss is None:
            print(f"T = {T} K, sigma/G = {sg}: no valid steady state")
            continue

        print(f"\n--- Simulation Results: T = {T:.1f} K | sigma/G = {sg:.2e} ---")
        print(f"{'Applied Stress (sigma):':<30} {ss['sigma']:.3e} Pa")
        print(f"{'Single Dislocation Density:':<30} {ss['rho_sgl']:.3e} m^-2")
        print(f"{'Dislocation Dipole Density:':<30} {ss['rho_dip']:.3e} m^-2")
        print(f"{'Strain Rate (eps_dot):':<30} {ss['eps_dot']:.3e} s^-1")
        print(f"{'Solver Residual:':<30} {ss['residual']:.1e}")

        G, tau, h_spon, h_hat, delta, h_l, h_u, dh, sigma = ss["grid"]
        chi = ss["chi"]

        # Thick steps, closed down to the axis at h_spon and h_hat
        edges = np.append(h_l, h_u[-1])
        ax.stairs(
            chi, edges, baseline=None, lw=2, label=f"{sg:.1e} @ {T:.0f}", color=color
        )

        if i == 0:
            ax.axvline(
                h_spon, color="k", ls="--", lw=0.8, label="Minimum Dipole Height"
            )
        ax.axvline(
            h_hat,
            color="k",
            ls="-.",
            lw=0.8,
            label="Maximum Dipole Height" if i == 0 else "_nolegend_",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-9, 1e-5)
    ax.set_ylim(1e15, 1e25)
    ax.set_xlabel("h / m")
    ax.set_ylabel(r"$\chi$ / m$^{-4}$")
    ax.legend(title=r"$\sigma/G$ @ T / K")

    # Secondary top axis in units of b
    top = ax.secondary_xaxis("top", functions=(lambda h: h / b, lambda x: x * b))
    top.set_xlabel("h / b")

    ax.tick_params(which="both", direction="in", top=False, right=True)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / "Figure3_Al.png")
    print(f"\nFinished plot 3...")


def main():

    data = run_sweeps(n_pts=15)

    reproduce_fig1(data)
    reproduce_fig2(data)
    reproduce_fig3()

    return None


if __name__ == "__main__":
    main()
