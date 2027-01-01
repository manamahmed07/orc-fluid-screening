"""Compare the model with the published design point of a real ORC plant.

Plant: one PureCycle module (R134a) of the Chena Hot Springs geothermal
power plant, Alaska.  Data: G. Holdmann, "The Chena Hot Springs 400kW
Geothermal Power Plant: Experience Gained During the First Year of
Operation", GRC Transactions, Vol. 31, 2007, p. 516, transcribed in
data/chena/chena_design_point.csv (see data/SOURCES.md).

The reported pressures, working-fluid flow and source conditions are fed to
the model; power, efficiency, heat duties and source outlet temperature are
computed and compared with the reported values.  Nothing is fitted.

Inputs that the paper does not give and that are therefore ASSUMED:

* turbine inlet is saturated vapour (no superheat), condenser outlet is
  saturated liquid (no subcooling), no pressure drops;
* turbine and pump isentropic efficiencies are the package defaults
  (0.80 and 0.70);
* the "turbine gross power" of the paper is compared with the model's
  turbine shaft power (no generator/gearbox efficiency is applied);
* water flows in gpm are converted with the liquid density at the respective
  inlet temperature, and cp is taken at the mean temperature (CoolProp,
  pure water).

Run from the repository root:

    python examples/real_case.py
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

from CoolProp.CoolProp import PropsSI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run without installing

from orcscreen import (  # noqa: E402
    CycleParameters,
    HeatSource,
    optimise_evaporation_pressure,
    rate_orc,
    solve_cycle,
)
from orcscreen.units import (  # noqa: E402
    PSI,
    K_to_degF,
    degF_to_K,
    gpm_to_m3_per_s,
    lbm_per_s_to_kg_per_s,
    psia_to_Pa,
)

DATA = ROOT / "data" / "chena" / "chena_design_point.csv"


def load(path: Path = DATA) -> dict[str, float]:
    """Read the transcribed design point (values in the units of the paper)."""
    with path.open(newline="", encoding="utf-8") as fh:
        return {row["key"]: float(row["value"]) for row in csv.DictReader(fh)}


def water_stream(T_in: float, T_out: float, gpm: float) -> tuple[float, float]:
    """Mass flow [kg/s] and mean cp [J/(kg K)] of a liquid-water stream."""
    rho = PropsSI("D", "T", T_in, "P", 3.0e5, "Water")
    cp = PropsSI("C", "T", 0.5 * (T_in + T_out), "P", 3.0e5, "Water")
    return gpm_to_m3_per_s(gpm) * rho, cp


def main() -> None:
    d = load()
    Ts_in, Ts_out = degF_to_K(d["source_T_in"]), degF_to_K(d["source_T_out"])
    Tc_in, Tc_out = degF_to_K(d["sink_T_in"]), degF_to_K(d["sink_T_out"])
    m_s, cp_s = water_stream(Ts_in, Ts_out, d["source_flow"])
    m_c, cp_c = water_stream(Tc_in, Tc_out, d["sink_flow"])
    m_wf = lbm_per_s_to_kg_per_s(d["wf_mass_flow"])
    p_evap, p_cond = psia_to_Pa(d["p_evap"]), psia_to_Pa(d["p_cond"])

    source = HeatSource(m_dot=m_s, cp=cp_s, T_in=Ts_in)
    params = CycleParameters()                       # package defaults: 0.80 / 0.70
    r = rate_orc("R134a", source, p_evap, m_wf, p_cond=p_cond, params=params)
    cyc = r.cycle

    # Quantities derived from the reported values only (no model involved).
    Q_in_rep_wf = d["net_power"] / (d["thermal_efficiency"] / 100.0)          # kW
    Q_in_rep_water = m_s * cp_s * (Ts_in - Ts_out) / 1e3                      # kW
    Q_out_rep_water = m_c * cp_c * (Tc_out - Tc_in) / 1e3                     # kW

    print("Chena Hot Springs PureCycle module (R134a), design point of Holdmann (2007), p. 516")
    print(f"inputs: source {Ts_in - 273.15:.2f} C, {m_s:.2f} kg/s, cp {cp_s:.0f} J/kg-K; "
          f"p_evap {p_evap / 1e5:.3f} bar, p_cond {p_cond / 1e5:.3f} bar, m_wf {m_wf:.3f} kg/s")
    print(f"assumed: saturated turbine inlet, eta_turbine {params.eta_turbine}, "
          f"eta_pump {params.eta_pump}, no pressure drops\n")

    rows = [
        ("Turbine gross power [kW]", d["turbine_gross_power"], r.W_turbine / 1e3),
        ("Pump power [kW]", d["pump_power"], r.W_pump / 1e3),
        ("Net power [kW]", d["net_power"], r.W_net / 1e3),
        ("Thermal efficiency [%]", d["thermal_efficiency"], 100.0 * r.eta_thermal),
        ("Evaporator duty, = reported net/eta [kW]", Q_in_rep_wf, r.Q_in / 1e3),
        ("Evaporator duty, reported water side [kW]", Q_in_rep_water, r.Q_in / 1e3),
        ("Condenser duty, reported water side [kW]", Q_out_rep_water, r.Q_out / 1e3),
        ("Source temperature drop [K]", Ts_in - Ts_out, Ts_in - r.T_source_out),
    ]
    print(f"{'Quantity':<44}{'reported':>10}{'computed':>10}{'diff %':>9}")
    print("-" * 73)
    for name, rep, comp in rows:
        nd = 2 if "efficiency" in name else 1
        print(f"{name:<44}{rep:>10.{nd}f}{comp:>10.{nd}f}{100.0 * (comp - rep) / rep:>+9.1f}")
    print(f"{'Source outlet temperature [F]':<44}{d['source_T_out']:>10.1f}"
          f"{K_to_degF(r.T_source_out):>10.1f}{'':>9}  "
          f"({r.T_source_out - Ts_out:+.1f} K)")

    # Diagnostics implied by the reported data.
    ideal = solve_cycle("R134a", p_evap, p_cond=p_cond,
                        params=CycleParameters(eta_pump=1.0, eta_turbine=1.0))
    print("\nImplied by the reported data (saturated turbine inlet assumed):")
    print(f"  turbine isentropic efficiency (gross/isentropic) "
          f"{d['turbine_gross_power'] * 1e3 / (m_wf * ideal.w_turbine):.3f}")
    print(f"  pump efficiency (isentropic/reported power)       "
          f"{m_wf * ideal.w_pump / (d['pump_power'] * 1e3):.3f}")
    print(f"  evaporator pinch at the reported flows            "
          f"{r.coupling.min_dT:.1f} K at the {r.coupling.pinch_location}")
    print(f"  evaporation / condensing temperature              "
          f"{cyc.T_evap - 273.15:.1f} C / {cyc.T_cond - 273.15:.1f} C "
          f"(cooling water leaves at {Tc_out - 273.15:.1f} C)")
    print(f"  net power with the reported pump power            "
          f"{r.W_turbine / 1e3 - d['pump_power']:.1f} kW "
          f"(efficiency {100.0 * (r.W_turbine / 1e3 - d['pump_power']) / (r.Q_in / 1e3):.2f} %)")

    # Reversible limit quoted in the paper ("just under 18 %").
    T0 = (Tc_out - Tc_in) / math.log(Tc_out / Tc_in)           # log-mean sink temperature
    eta_rev = (source.exergy_rate(T0) - source.exergy_rate(T0, Ts_out)) / source.heat_rate(Ts_out)
    print(f"  reversible efficiency between the reported glides "
          f"{100.0 * eta_rev:.1f} %  (paper: 'just under 18%')")

    # What the screening optimiser would do with the same source (information only).
    opt = optimise_evaporation_pressure("R134a", source, cyc.T_cond, params=params,
                                        pinch=r.coupling.min_dT)
    o = opt.result
    print("\nMaximum-net-power optimum of the model for the same source, condensing temperature")
    print(f"and the implied pinch of {r.coupling.min_dT:.1f} K (not a comparison with measurements):")
    print(f"  p_evap {opt.p_evap / PSI:.0f} psia (plant: {d['p_evap']:.0f}), "
          f"m_wf {o.m_dot_wf:.1f} kg/s (plant: {m_wf:.1f}), "
          f"source outlet {K_to_degF(o.T_source_out):.0f} F (plant: {d['source_T_out']:.0f}), "
          f"net {o.W_net / 1e3:.0f} kW")


if __name__ == "__main__":
    main()
