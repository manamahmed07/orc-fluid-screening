"""Comparison with published data of a real ORC plant (runs offline).

Data: design point of one PureCycle module (R134a) of the Chena Hot Springs
geothermal power plant, transcribed from G. Holdmann, GRC Transactions,
Vol. 31, 2007, p. 516 into data/chena/chena_design_point.csv (citation and
terms in data/SOURCES.md).

The reported source conditions, pressures and working-fluid flow are model
inputs.  Not reported and therefore assumed: saturated-vapour turbine inlet,
no subcooling, no pressure drops, and the package-default isentropic
efficiencies (turbine 0.80, pump 0.70).  No input is fitted to the data.

The tolerance bands below are round numbers that enclose the differences
actually observed (given in the comments and in the README); they guard
against regressions and are not accuracy claims.  One test documents a
quantity the model does NOT reproduce (pump power).
"""

import csv
import math
from pathlib import Path

import pytest
from CoolProp.CoolProp import PropsSI

from orcscreen import CycleParameters, HeatSource, rate_orc, solve_cycle
from orcscreen.units import (
    degF_to_K,
    gpm_to_m3_per_s,
    K_to_degF,
    lbm_per_s_to_kg_per_s,
    psia_to_Pa,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "chena" / "chena_design_point.csv"

EXPECTED_KEYS = {
    "source_T_in", "source_T_out", "source_flow", "sink_T_in", "sink_T_out", "sink_flow",
    "wf_mass_flow", "p_evap", "p_cond", "turbine_gross_power", "pump_power", "net_power",
    "thermal_efficiency",
}


def _water_stream(T_in, T_out, gpm):
    """Mass flow [kg/s] and mean cp [J/(kg K)]; density at inlet, cp at mean temperature."""
    rho = PropsSI("D", "T", T_in, "P", 3.0e5, "Water")
    cp = PropsSI("C", "T", 0.5 * (T_in + T_out), "P", 3.0e5, "Water")
    return gpm_to_m3_per_s(gpm) * rho, cp


@pytest.fixture(scope="module")
def chena():
    with DATA.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    d = {row["key"]: float(row["value"]) for row in rows}
    units = {row["key"]: row["unit"] for row in rows}
    Ts_in, Ts_out = degF_to_K(d["source_T_in"]), degF_to_K(d["source_T_out"])
    m_s, cp_s = _water_stream(Ts_in, Ts_out, d["source_flow"])
    source = HeatSource(m_dot=m_s, cp=cp_s, T_in=Ts_in)
    m_wf = lbm_per_s_to_kg_per_s(d["wf_mass_flow"])
    result = rate_orc("R134a", source, psia_to_Pa(d["p_evap"]), m_wf,
                      p_cond=psia_to_Pa(d["p_cond"]), params=CycleParameters())
    return {"d": d, "units": units, "source": source, "m_wf": m_wf, "r": result,
            "Ts_out": Ts_out}


def test_data_file_is_complete_and_in_source_units(chena):
    assert set(chena["d"]) == EXPECTED_KEYS
    u = chena["units"]
    assert u["source_T_in"] == "degF" and u["p_evap"] == "psia"
    assert u["wf_mass_flow"] == "lbm/s" and u["source_flow"] == "US gpm"
    d = chena["d"]
    # the reported powers are mutually consistent: gross - pump = net
    assert d["turbine_gross_power"] - d["pump_power"] == pytest.approx(d["net_power"])
    # unit conversions of the inputs
    assert chena["source"].T_in - 273.15 == pytest.approx(73.33, abs=0.01)
    assert chena["m_wf"] == pytest.approx(12.156, abs=0.001)
    assert chena["r"].cycle.p_evap / 1e5 == pytest.approx(15.996, abs=0.001)


def test_evaporator_duty_matches_reported_net_power_over_efficiency(chena):
    """Q_in = m_wf (h3 - h2): reported 210 kW / 8.2 % = 2561 kW, computed 2538 kW (-0.9 %)."""
    d, r = chena["d"], chena["r"]
    Q_reported = d["net_power"] / (d["thermal_efficiency"] / 100.0)
    assert r.Q_in / 1e3 == pytest.approx(Q_reported, rel=0.03)


def test_turbine_gross_power(chena):
    """Reported 250 kW, computed 251.4 kW (+0.6 %) with the default eta_turbine = 0.80."""
    d, r = chena["d"], chena["r"]
    assert r.W_turbine / 1e3 == pytest.approx(d["turbine_gross_power"], rel=0.05)
    # isentropic efficiency implied by the reported gross power lies in a plausible range
    ideal = solve_cycle("R134a", r.cycle.p_evap, p_cond=r.cycle.p_cond,
                        params=CycleParameters(eta_pump=1.0, eta_turbine=1.0))
    eta_implied = d["turbine_gross_power"] * 1e3 / (chena["m_wf"] * ideal.w_turbine)
    assert 0.70 < eta_implied < 0.90          # 0.795


def test_pump_power_is_not_reproduced_with_default_efficiency(chena):
    """Known discrepancy: reported 40 kW, computed 16.0 kW (-60 %).

    The reported pump power corresponds to an overall efficiency of about
    0.28 relative to the isentropic work between the reported condenser and
    evaporator pressures.  The model (constant eta_pump = 0.70, no pressure
    drops, no motor losses) underpredicts it by more than a factor of two.
    """
    d, r = chena["d"], chena["r"]
    assert r.W_pump / 1e3 < 0.5 * d["pump_power"]
    ideal = solve_cycle("R134a", r.cycle.p_evap, p_cond=r.cycle.p_cond,
                        params=CycleParameters(eta_pump=1.0, eta_turbine=1.0))
    eta_implied = chena["m_wf"] * ideal.w_pump / (d["pump_power"] * 1e3)
    assert eta_implied == pytest.approx(0.28, abs=0.02)


def test_net_power_and_thermal_efficiency(chena):
    """Net: reported 210 kW, computed 235.4 kW (+12.1 %); efficiency 8.2 % vs 9.27 %.

    The overprediction is the pump-power discrepancy: with the reported pump
    power the computed net power is 211.4 kW (+0.7 %) and the efficiency 8.33 %.
    """
    d, r = chena["d"], chena["r"]
    assert r.W_net / 1e3 == pytest.approx(d["net_power"], rel=0.15)
    assert r.W_net / 1e3 > d["net_power"]                       # overprediction, see docstring
    assert 100.0 * r.eta_thermal == pytest.approx(d["thermal_efficiency"], abs=1.5)
    net_with_reported_pump = r.W_turbine / 1e3 - d["pump_power"]
    assert net_with_reported_pump == pytest.approx(d["net_power"], rel=0.03)
    assert 100.0 * net_with_reported_pump / (r.Q_in / 1e3) == pytest.approx(
        d["thermal_efficiency"], abs=0.3)


def test_source_outlet_temperature(chena):
    """Reported 135 F, computed 130.6 F (2.5 K lower).

    The reported water-side duty (530 gpm, 164 -> 135 F: about 2200 kW) is
    about 14 % below the refrigerant-side duty implied by the reported net
    power and efficiency (2561 kW), so a model that closes the energy balance
    cannot match both.
    """
    d, r, source = chena["d"], chena["r"], chena["source"]
    assert r.T_source_out == pytest.approx(chena["Ts_out"], abs=3.5)
    assert K_to_degF(r.T_source_out) < d["source_T_out"]
    Q_water = source.heat_rate(chena["Ts_out"]) / 1e3
    Q_refrigerant = d["net_power"] / (d["thermal_efficiency"] / 100.0)
    assert Q_water / Q_refrigerant == pytest.approx(0.86, abs=0.02)   # inconsistency in the data
    # the model's own balance closes exactly
    assert source.heat_rate(r.T_source_out) == pytest.approx(r.Q_in, rel=1e-12)


def test_reported_point_is_thermodynamically_feasible_in_the_model(chena):
    """No temperature cross in the evaporator; condensing above the cooling-water outlet."""
    d, r = chena["d"], chena["r"]
    assert 1.0 < r.coupling.min_dT < 6.0                  # implied pinch 2.8 K
    assert r.coupling.pinch_location == "bubble point"
    approach = r.cycle.T_cond - degF_to_K(d["sink_T_out"])
    assert 0.5 < approach < 6.0                           # 2.2 K
    assert 0.0 < r.eta_second_law < 1.0


def test_condenser_duty_against_cooling_water_side(chena):
    """Cooling water 1614 gpm, 40 -> 49 F: about 2139 kW; computed 2303 kW (+7.7 %)."""
    d, r = chena["d"], chena["r"]
    Tc_in, Tc_out = degF_to_K(d["sink_T_in"]), degF_to_K(d["sink_T_out"])
    m_c, cp_c = _water_stream(Tc_in, Tc_out, d["sink_flow"])
    Q_water = m_c * cp_c * (Tc_out - Tc_in)
    assert r.Q_out == pytest.approx(Q_water, rel=0.10)


def test_reversible_efficiency_quoted_in_the_paper(chena):
    """Paper: a reversible cycle between the same glides has 'just under 18%'; computed 17.2 %."""
    d, source = chena["d"], chena["source"]
    Tc_in, Tc_out = degF_to_K(d["sink_T_in"]), degF_to_K(d["sink_T_out"])
    T0 = (Tc_out - Tc_in) / math.log(Tc_out / Tc_in)      # log-mean sink temperature
    Ts_out = chena["Ts_out"]
    eta_rev = (source.exergy_rate(T0) - source.exergy_rate(T0, Ts_out)) / source.heat_rate(Ts_out)
    assert 0.165 < eta_rev < 0.18
