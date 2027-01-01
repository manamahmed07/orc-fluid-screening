"""Exhaust-gas heat recovery: effect of a recuperator and of a stack-temperature limit.

Source: 5 kg/s of exhaust gas at 300 C (cp = 1.10 kJ/kg-K), condensing at
40 C, 20 K evaporator pinch.  Four cases are compared for a set of
higher-critical-temperature fluids:

    A  no outlet limit, no recuperator
    B  no outlet limit, recuperator effectiveness 0.8
    C  source outlet >= 120 C, no recuperator
    D  source outlet >= 120 C, recuperator effectiveness 0.8

Without an outlet-temperature limit a recuperator raises the cycle
efficiency but also raises the evaporator inlet temperature, so less heat
is taken from the source.  When the pinch sits at the bubble point the
working-fluid flow, and therefore the net power, does not change at all.
With a limit the recovered heat is capped anyway and the efficiency gain
turns into power.

Note: the model does not check the thermal stability of the fluids at the
film temperatures of a direct exhaust-gas evaporator.

Run from the repository root:

    python examples/02_exhaust_gas_recuperator.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing

from orcscreen import (  # noqa: E402
    CycleError,
    CycleParameters,
    FluidError,
    HeatSource,
    evaluate_orc,
    format_table,
    pressure_bounds,
    screen_fluids,
)

OUT = Path(__file__).resolve().parent / "output"
K = 273.15
FLUIDS = ["Toluene", "Cyclopentane", "n-Pentane", "Isopentane", "R1233zd(E)", "R245fa"]
T_COND = 40.0 + K
PINCH = 20.0


def main() -> None:
    free = HeatSource(m_dot=5.0, cp=1100.0, T_in=300.0 + K)
    limited = HeatSource(m_dot=5.0, cp=1100.0, T_in=300.0 + K, T_out_min=120.0 + K)
    plain = CycleParameters(eta_pump=0.70, eta_turbine=0.80)
    recup = CycleParameters(eta_pump=0.70, eta_turbine=0.80, recuperator_effectiveness=0.8)

    cases = {
        "A": (free, plain),
        "B": (free, recup),
        "C": (limited, plain),
        "D": (limited, recup),
    }
    results = {key: screen_fluids(src, T_COND, fluids=FLUIDS, params=prm, pinch=PINCH)
               for key, (src, prm) in cases.items()}

    print("Net power [kW] / thermal efficiency [%] / source outlet temperature [C]")
    print("A: no limit, no recuperator   B: no limit, recuperator 0.8")
    print("C: outlet >= 120 C, no recup. D: outlet >= 120 C, recuperator 0.8\n")
    print(f"{'Fluid':<13}" + "".join(f"{'case ' + k:>22}" for k in cases))
    for name in FLUIDS:
        cells = []
        for key in cases:
            rec = next((r for r in results[key].records() if r["fluid"] == name), None)
            cells.append(f"{'skipped':>22}" if rec is None else
                         f"{rec['W_net_kW']:>8.1f} /{rec['eta_thermal_pct']:>5.1f} /{rec['T_source_out_C']:>5.0f}")
        print(f"{name:<13}" + "".join(cells))

    print("\nFull table, case D:\n")
    print(format_table(results["D"]))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed: skipping the pressure-sweep plot")
        return

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for name in ("Toluene", "Cyclopentane", "n-Pentane"):
        p_lo, p_hi, _ = pressure_bounds(name, free, T_COND, pinch=PINCH)
        p_sweep, w_sweep = [], []
        for p in np.geomspace(p_lo, p_hi, 60):
            try:
                w = evaluate_orc(name, free, float(p), T_COND, params=plain, pinch=PINCH,
                                 n_expansion_check=0).W_net
            except (CycleError, FluidError):
                continue
            p_sweep.append(p / 1e5)
            w_sweep.append(w / 1e3)
        line, = ax.plot(p_sweep, w_sweep, label=name)
        opt = next(r for r in results["A"].rows if r.fluid == name).opt
        ax.plot(opt.p_evap / 1e5, opt.result.W_net / 1e3, "o", color=line.get_color())
    ax.set_xscale("log")
    ax.set_xlabel("Evaporation pressure [bar]")
    ax.set_ylabel("Net power [kW]")
    ax.set_title("Case A: net power vs evaporation pressure (dots: optimiser result)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "exhaust_pressure_sweep.png", dpi=150)
    print("\nPlot written to examples/output/exhaust_pressure_sweep.png")


if __name__ == "__main__":
    main()
