"""Screen the default working fluids for a 150 C pressurised hot-water source.

Source: 10 kg/s of water at 150 C (cp = 4.18 kJ/kg-K), condensing at 30 C,
10 K evaporator pinch, saturated-vapour turbine inlet.

Run from the repository root:

    python examples/01_hot_water_screening.py

Prints the ranked table and the state points of the best fluid, writes
examples/output/hot_water_screening.csv and, if matplotlib is installed,
examples/output/hot_water_TQ.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing

from orcscreen import (  # noqa: E402
    CycleParameters,
    HeatSource,
    evaporator_profile,
    format_table,
    screen_fluids,
    write_csv,
)

OUT = Path(__file__).resolve().parent / "output"
K = 273.15


def main() -> None:
    source = HeatSource(m_dot=10.0, cp=4180.0, T_in=150.0 + K)
    params = CycleParameters(eta_pump=0.70, eta_turbine=0.80)
    result = screen_fluids(source, T_cond=30.0 + K, params=params, pinch=10.0, T0=25.0 + K)

    print(format_table(result))
    csv_path = write_csv(result, OUT / "hot_water_screening.csv")
    print(f"\nCSV written to {csv_path.relative_to(Path(__file__).resolve().parents[1])}")

    # State points of the best fluid whose expansion stays dry.
    best = next(r for r in result.rows if r.opt.result.cycle.expansion == "dry")
    res = best.opt.result
    cyc = res.cycle
    print(f"\nState points, {best.fluid} (best fluid with a dry expansion), "
          f"m_wf = {res.m_dot_wf:.2f} kg/s")
    print(f"{'state':<6}{'T [C]':>9}{'p [bar]':>10}{'h [kJ/kg]':>12}{'s [kJ/kg-K]':>13}{'quality':>9}")
    for key in ("1", "2", "3", "4"):
        st = cyc.states[key]
        q = "-" if st.quality is None else f"{st.quality:.3f}"
        print(f"{key:<6}{st.T - K:>9.2f}{st.p / 1e5:>10.3f}{st.h / 1e3:>12.2f}"
              f"{st.s / 1e3:>13.4f}{q:>9}")
    print(f"turbine {res.W_turbine / 1e3:.1f} kW, pump {res.W_pump / 1e3:.1f} kW, "
          f"net {res.W_net / 1e3:.1f} kW, evaporator {res.Q_in / 1e3:.0f} kW, "
          f"condenser {res.Q_out / 1e3:.0f} kW")
    print(f"pinch {res.coupling.min_dT:.2f} K at the {res.coupling.pinch_location}, "
          f"turbine outlet volume flow {res.V_turbine_out:.3f} m3/s")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed: skipping the T-Q plot")
        return

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for row, color in zip(result.rows[:1] + [best], ("tab:red", "tab:blue")):
        r = row.opt.result
        prof = evaporator_profile(source, r.cycle, r.m_dot_wf)
        ax.plot(prof.Q / 1e3, prof.T_source - K, color=color, ls="--")
        ax.plot(prof.Q / 1e3, prof.T_wf - K, color=color,
                label=f"{row.fluid}: {r.W_net / 1e3:.0f} kW, p_evap {r.cycle.p_evap / 1e5:.1f} bar")
    ax.set_xlabel("Heat transferred from working-fluid inlet [kW]")
    ax.set_ylabel("Temperature [C]")
    ax.set_title("Evaporator T-Q diagram (dashed: source, solid: working fluid)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "hot_water_TQ.png", dpi=150)
    print("\nPlot written to examples/output/hot_water_TQ.png")


if __name__ == "__main__":
    main()
