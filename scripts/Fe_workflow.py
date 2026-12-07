"""Workflow for alpha-Fe

Run from the project folder with:  .venv/bin/python scripts/Fe_workflow.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# funcs.py is in the folder above this script
sys.path.append(str(Path(__file__).resolve().parent.parent))

import funcs

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "output" / "output_Fe"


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


def main():
    p = funcs.load_params()
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    plot_1(p)

    print(f"Figures saved to {OUTPUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
