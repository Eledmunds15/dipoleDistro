"""Workflow for alpha-Fe

Run from the project folder with:
    .venv/bin/python scripts/Fe_workflow.py        # all plots
    .venv/bin/python scripts/Fe_workflow.py 1      # mobility laws only
    .venv/bin/python scripts/Fe_workflow.py 2      # dipole distribution only
    .venv/bin/python scripts/Fe_workflow.py 3      # velocity comparison only
    .venv/bin/python scripts/Fe_workflow.py 4      # creep rate (slow)
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

# One maths thread per process, so parallel solves don't compete (set before numpy loads)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np

# funcs.py is in the folder above this script
sys.path.append(str(Path(__file__).resolve().parent.parent))

import funcs

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "output" / "output_Fe"
CADEK_PATH = Path(__file__).resolve().parent.parent / "experiments" / "CadekCreepAlphaIron"
KGF_PER_MM2 = 9.80665e6  # 1 kgf/mm^2 [Pa]


def plot_1(p):
    """Mobility laws: free glide, obstacle bypass and the two in series."""
    temperatures = [300, 600, 900]      # [K]
    tau_eff = np.logspace(5, 8, 300)    # effective resolved shear stress [Pa]

    # Fixed dislocation structure [1/m^2], about the 800 K, 30 MPa steady state
    rho_sgl = 7e12
    rho_dip = 7e12

    # With (almost) no drag, edge free glide takes no time, leaving only the obstacles
    no_drag = dict(p, B0e=0.0, B1e=1e-30)

    fig, axes = plt.subplots(1, len(temperatures), figsize=(13, 4.8), sharey=True)

    for ax, T in zip(axes, temperatures):
        G = funcs.g_modulus(T, p)
        ell0 = funcs.calc_ell0(rho_sgl, rho_dip, p["N_g"])

        # Free glide laws. The screw law also needs a segment length.
        free_edge = [funcs.edge_mobility(t, T, p) for t in tau_eff]
        free_screw = [funcs.screw_mobility(t, T, funcs.calc_ell(ell0, G, p["b"], t), p)
                      for t in tau_eff]

        # Obstacle bypass alone, then each character in series with the obstacles
        def series(character, params):
            return [funcs.avg_glide_velocity(t, T, rho_sgl, rho_dip, G, params, character)
                    for t in tau_eff]

        x = tau_eff / 1e6  # [MPa]
        ax.loglog(x, free_edge, "--", color="C0", label="edge: free glide")
        ax.loglog(x, free_screw, "--", color="C3", label="screw: free glide")
        ax.loglog(x, series("edge", no_drag), ":", color="k", label="obstacle bypass only")
        ax.loglog(x, series("edge", p), "-", color="C0", label="edge: in series")
        ax.loglog(x, series("screw", p), "-", color="C3", label="screw: in series")

        ax.set_title(f"{T} K")
        ax.set_xlabel(r"$\tau_{eff}$ [MPa]")
        ax.set_ylim(1e-12, 1e4)

    axes[0].set_ylabel("velocity [m/s]")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH / "mobility_laws.png", dpi=200)


def plot_2(p):
    """Steady-state dipole height distributions, edge and screw."""
    T = 800                       # [K]
    stresses = [15e6, 30e6, 60e6]  # applied stress [Pa]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)

    for i, stress in enumerate(stresses):
        result = funcs.find_steady_state(T, stress / funcs.g_modulus(T, p), p)
        if result is None:
            print(f"No steady state at {stress / 1e6:.0f} MPa")
            continue

        for ax, c in zip(axes, ("e", "s")):  # edge, screw
            grid = result[f"grid_{c}"]
            h_min, h_max, h_l, h_u = grid[2], grid[3], grid[5], grid[6]
            edges = np.append(h_l, h_u[-1]) * 1e9  # bin edges [nm]

            ax.stairs(result[f"chi_{c}"], edges, baseline=None, lw=2, color=f"C{i}",
                      label=f"{stress / 1e6:.0f} MPa")
            ax.axvline(h_max * 1e9, color=f"C{i}", ls="-.", lw=0.8)  # largest stable height

    for ax, c, title in zip(axes, ("e", "s"), ("edge", "screw")):
        h_min = p[f"d_min_factor_{c}"] * p["b"]
        ax.axvline(h_min * 1e9, color="k", ls="--", lw=0.8)  # spontaneous annihilation
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("dipole height h [nm]")
        ax.set_title(f"{title}, {T} K")

    axes[0].set_ylabel(r"$\chi$ [m$^{-3}$]")
    axes[0].legend(title="applied stress\n(-- min, -. max height)")
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH / f"dipole_distribution_{T}.png", dpi=200)

    T = 300                       # [K]
    stresses = [150e6, 300e6, 600e6]  # applied stress [Pa]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)

    for i, stress in enumerate(stresses):
        result = funcs.find_steady_state(T, stress / funcs.g_modulus(T, p), p)
        if result is None:
            print(f"No steady state at {stress / 1e6:.0f} MPa")
            continue

        for ax, c in zip(axes, ("e", "s")):  # edge, screw
            grid = result[f"grid_{c}"]
            h_min, h_max, h_l, h_u = grid[2], grid[3], grid[5], grid[6]
            edges = np.append(h_l, h_u[-1]) * 1e9  # bin edges [nm]

            ax.stairs(result[f"chi_{c}"], edges, baseline=None, lw=2, color=f"C{i}",
                        label=f"{stress / 1e6:.0f} MPa")
            ax.axvline(h_max * 1e9, color=f"C{i}", ls="-.", lw=0.8)  # largest stable height

    for ax, c, title in zip(axes, ("e", "s"), ("edge", "screw")):
        h_min = p[f"d_min_factor_{c}"] * p["b"]
        ax.axvline(h_min * 1e9, color="k", ls="--", lw=0.8)  # spontaneous annihilation
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("dipole height h [nm]")
        ax.set_title(f"{title}, {T} K")

    axes[0].set_ylabel(r"$\chi$ [m$^{-3}$]")
    axes[0].legend(title="applied stress\n(-- min, -. max height)")
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH / f"dipole_distribution_{T}.png", dpi=200)

def plot_3(p):
    """Glide, climb and cross-slip velocities against temperature."""
    temperatures = np.linspace(500, 1000, 100)  # [K]
    tau_eff = 1e6      # effective stress driving glide [Pa]
    h = 10e-9          # dipole height for climb and cross-slip [m]
    rho_sgl = 7e12     # fixed dislocation structure [1/m^2]
    rho_dip = 7e12

    L = funcs.calc_ell0(rho_sgl, rho_dip, p["N_g"])  # segment length, as in the model

    v_edge, v_screw, v_climb, v_cross = [], [], [], []
    for T in temperatures:
        G = funcs.g_modulus(T, p)
        v_edge.append(funcs.avg_glide_velocity(tau_eff, T, rho_sgl, rho_dip, G, p, "edge"))
        v_screw.append(funcs.avg_glide_velocity(tau_eff, T, rho_sgl, rho_dip, G, p, "screw"))
        # A very narrow bin around h gives the climb velocity at that height
        v_climb.append(funcs.avg_climb_velocity(0.999 * h, 1.001 * h, T, G, p))
        v_cross.append(funcs.avg_crossslip_velocity(np.array([h]), T, G, L, p)[0])

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.semilogy(temperatures, v_edge, "-", color="C0", label="edge glide")
    ax.semilogy(temperatures, v_screw, "--", color="C3", label="screw glide")
    ax.semilogy(temperatures, v_climb, "-", color="C2", label="climb (edge dipoles)")
    ax.semilogy(temperatures, v_cross, "-", color="C1", label="cross-slip (screw dipoles)")

    ax.set_xlabel("temperature [K]")
    ax.set_ylabel("velocity [m/s]")
    ax.set_title(rf"glide: $\tau_{{eff}}$ = {tau_eff / 1e6:g} MPa;  "
                 rf"climb, cross-slip: h = {h * 1e9:g} nm", fontsize=10)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH / "velocities.png", dpi=200)


def strain_rate(T, sig_over_G, p):
    """Steady-state strain rate, or NaN if no steady state is found."""
    result = funcs.find_steady_state(T, sig_over_G, p)
    return np.nan if result is None else result["eps_dot"]


def plot_4(p):
    """Normalised steady-state strain rate against stress, with experiments."""
    temperatures = [600, 700, 800, 900, 1000]                   # [K]
    sig_over_G = np.logspace(-4, np.log10(5e-3), 15)

    # Every (T, stress) point is independent, so solve them all in parallel
    job_T, job_s = zip(*[(T, x) for T in temperatures for x in sig_over_G])
    print(f"Solving {len(job_T)} points, this takes a while...", flush=True)
    with ProcessPoolExecutor() as pool:
        rates = list(pool.map(strain_rate, job_T, job_s, repeat(p)))
    rates = np.reshape(rates, (len(temperatures), len(sig_over_G)))

    def normalise(T, eps_dot):
        """eps_dot kB T / (D_SD G b)"""
        D_SD = p["D0"] * np.exp(-p["Q_SD_eV"] * funcs.EV / (funcs.K_B * T))
        return eps_dot * funcs.K_B * T / (D_SD * funcs.g_modulus(T, p) * p["b"])

    fig, ax = plt.subplots(figsize=(7, 6.5))

    for i, T in enumerate(temperatures):
        print(f"T = {T} K: solved {np.isfinite(rates[i]).sum()} of {len(sig_over_G)}")
        ax.loglog(sig_over_G, normalise(T, rates[i]), "-", color=f"C{i}", label=f"{T} K")

        # Cadek and Milicka (1968), Fig. 5: tensile stress [kgf/mm^2], strain rate [1/s]
        stress, eps_dot = np.loadtxt(CADEK_PATH / f"fig5_{T}.csv", delimiter=",", unpack=True)
        ax.loglog(stress * KGF_PER_MM2 / funcs.g_modulus(T, p), normalise(T, eps_dot),
                  "o", ms=4, color=f"C{i}")

    ax.set_xlabel(r"$\sigma / G$")
    ax.set_ylabel(r"$\dot{\varepsilon}_s k_B T / (D_{SD} G b)$")
    ax.legend(title="lines: model\npoints: Cadek and Milicka")
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH / "creep_rate.png", dpi=200)


# Add new plot functions here to make them available on the command line
PLOTS = {"1": plot_1, "2": plot_2, "3": plot_3, "4": plot_4}


def main():
    parser = argparse.ArgumentParser(description="Plots for the alpha-Fe model.")
    parser.add_argument("plot", nargs="?", default="all", choices=["all", *PLOTS],
                        help="1: mobility laws, 2: dipole distribution, 3: velocities, 4: creep rate (default: all)")
    args = parser.parse_args()

    p = funcs.load_params()
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    selected = PLOTS if args.plot == "all" else [args.plot]
    for key in selected:
        PLOTS[key](p)

    print(f"Figures saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
