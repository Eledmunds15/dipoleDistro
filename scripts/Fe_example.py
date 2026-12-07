"""Example: one steady-state run for BCC alpha-Fe.

Run from the project folder with:  .venv/bin/python scripts/Fe_example.py
"""

import sys
from pathlib import Path

# funcs.py is in the folder above this script
sys.path.append(str(Path(__file__).resolve().parent.parent))

import funcs


def main():
    # 1. Load the material parameters (params.yaml)
    p = funcs.load_params()

    # 2. Choose the conditions
    T = 800.0             # temperature [K]
    stress = 30e6         # applied stress [Pa]
    sig_over_G = stress / funcs.g_modulus(T, p)  # the model takes sigma/G

    # 3. Solve for the steady state
    result = funcs.find_steady_state(T, sig_over_G, p)

    if result is None:
        print("No flowing steady state found")
        return

    # 4. Look at the results
    print(f"Temperature:         {T:.0f} K")
    print(f"Stress:              {result['sigma'] / 1e6:.1f} MPa")
    print(f"Strain rate:         {result['eps_dot']:.3e} 1/s")
    print(f"Single dislocations: {result['rho_sgl']:.3e} 1/m^2")
    print(f"Dipole dislocations: {result['rho_dip']:.3e} 1/m^2")


if __name__ == "__main__":
    main()
