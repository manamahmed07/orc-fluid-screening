"""Heat-source coupling tests: pinch constraint, energy balance, exergy."""

import math

import numpy as np
import pytest
from CoolProp.CoolProp import PropsSI
from scipy.integrate import quad

from orcscreen import (
    COOLPROP_NAMES,
    CycleError,
    CycleParameters,
    HeatSource,
    couple_to_source,
    evaluate_orc,
    evaporator_profile,
    optimise_evaporation_pressure,
    rate_orc,
    solve_cycle,
)

HOT_WATER = HeatSource(m_dot=10.0, cp=4180.0, T_in=423.15)
EXHAUST = HeatSource(m_dot=5.0, cp=1100.0, T_in=573.15)


def test_exergy_rate_matches_carnot_integral():
    """Ex = C[(T - T0) - T0 ln(T/T0)] equals the integral of C (1 - T0/T) dT."""
    T0 = 298.15
    for src in (HOT_WATER, EXHAUST):
        numeric, _ = quad(lambda T: src.capacity_rate * (1.0 - T0 / T), T0, src.T_in)
        assert src.exergy_rate(T0) == pytest.approx(numeric, rel=1e-10)
    # hand calculation for 10 kg/s, 4.18 kJ/kg-K, 150 C, T0 = 25 C
    expected = 41800.0 * (125.0 - 298.15 * math.log(423.15 / 298.15))
    assert HOT_WATER.exergy_rate(T0) == pytest.approx(expected, rel=1e-12)
    assert HOT_WATER.exergy_rate(T0, T0) == pytest.approx(0.0, abs=1e-9)


def test_mass_flow_closed_form_for_bubble_point_pinch():
    """With the pinch at the bubble point: m = C (T_in - dT - T_evap) / (h3 - h_f)."""
    fluid, p_evap, pinch = "R245fa", 8.0e5, 10.0
    cyc = solve_cycle(fluid, p_evap, T_cond=303.15)
    cpl = couple_to_source(HOT_WATER, cyc, pinch)
    T_evap = PropsSI("T", "P", p_evap, "Q", 0, fluid)
    h_f = PropsSI("H", "P", p_evap, "Q", 0, fluid)
    h_g = PropsSI("H", "P", p_evap, "Q", 1, fluid)
    m_expected = HOT_WATER.capacity_rate * (HOT_WATER.T_in - pinch - T_evap) / (h_g - h_f)
    assert cpl.pinch_location == "bubble point"
    assert cpl.limited_by == "pinch"
    assert cpl.m_dot_wf == pytest.approx(m_expected, rel=1e-9)
    assert cpl.min_dT == pytest.approx(pinch, abs=1e-9)
    # source-side energy balance
    assert HOT_WATER.heat_rate(cpl.T_source_out) == pytest.approx(cpl.Q_evap, rel=1e-12)
    assert cpl.Q_evap == pytest.approx(cpl.m_dot_wf * cyc.q_in, rel=1e-12)


PINCH_CASES = [
    # (fluid, source, T_cond, pinch, superheat, recuperator)
    ("R245fa", HOT_WATER, 303.15, 10.0, 0.0, 0.0),
    ("R134a", HOT_WATER, 303.15, 10.0, 0.0, 0.0),        # optimum at 0.9 p_crit, preheater pinch
    ("R1234ze(E)", HOT_WATER, 303.15, 5.0, 10.0, 0.0),
    ("Isobutane", HOT_WATER, 313.15, 8.0, 5.0, 0.0),
    ("n-Pentane", EXHAUST, 313.15, 20.0, 0.0, 0.8),
    ("Cyclopentane", EXHAUST, 313.15, 20.0, 15.0, 0.8),
    ("Toluene", EXHAUST, 313.15, 15.0, 0.0, 0.0),
    ("R245fa", EXHAUST, 303.15, 10.0, 0.0, 0.0),         # near-critical, preheater pinch
    ("Water", EXHAUST, 313.15, 15.0, 30.0, 0.0),
]


@pytest.mark.parametrize("fluid, source, T_cond, pinch, superheat, eps", PINCH_CASES)
def test_pinch_respected_along_profile(fluid, source, T_cond, pinch, superheat, eps):
    """min dT on an independent, finer T-Q profile is >= pinch and the constraint is active."""
    prm = CycleParameters(superheat=superheat, recuperator_effectiveness=eps)
    opt = optimise_evaporation_pressure(fluid, source, T_cond, params=prm, pinch=pinch)
    res = opt.result
    prof = evaporator_profile(source, res.cycle, res.m_dot_wf,
                              n_preheat=600, n_boil=50, n_superheat=150)
    assert prof.min_dT >= pinch - 1e-3
    assert prof.min_dT == pytest.approx(pinch, abs=0.01)       # constraint is active
    assert res.coupling.min_dT == pytest.approx(pinch, abs=1e-6)
    # profile end points and monotonicity
    assert prof.T_source[-1] == pytest.approx(source.T_in)
    assert prof.T_source[0] == pytest.approx(res.T_source_out)
    assert prof.Q[-1] == pytest.approx(res.Q_in, rel=1e-12)
    assert np.all(np.diff(prof.Q) >= 0.0)
    assert np.all(np.diff(prof.T_wf) >= -1e-9)
    # second law for the heat exchanger: source is hotter everywhere
    assert np.all(prof.dT > 0.0)


def test_preheater_pinch_is_found_near_critical_pressure():
    """At 0.9 p_crit the pinch of R134a lies inside the preheater, not at the bubble point."""
    p_evap = 0.9 * PropsSI("pcrit", "R134a")
    cyc = solve_cycle("R134a", p_evap, T_cond=303.15)
    cpl = couple_to_source(HOT_WATER, cyc, 10.0)
    assert cpl.pinch_location == "preheater"
    # the bubble-point-only formula would give a larger (pinch-violating) mass flow
    h_f = PropsSI("H", "P", p_evap, "Q", 0, "R134a")
    m_bubble_only = HOT_WATER.capacity_rate * (HOT_WATER.T_in - 10.0 - cyc.T_evap) / (
        cyc.states["3"].h - h_f)
    assert cpl.m_dot_wf < m_bubble_only
    bad = evaporator_profile(HOT_WATER, cyc, m_bubble_only)
    good = evaporator_profile(HOT_WATER, cyc, cpl.m_dot_wf)
    assert bad.min_dT < 10.0 - 0.05
    assert good.min_dT >= 10.0 - 1e-3


def test_source_outlet_temperature_limit():
    src = HeatSource(m_dot=5.0, cp=1100.0, T_in=573.15, T_out_min=393.15)
    cyc = solve_cycle("Toluene", 3.0e5, T_cond=313.15)
    cpl = couple_to_source(src, cyc, 20.0)
    assert cpl.limited_by == "source outlet temperature"
    assert cpl.T_source_out == pytest.approx(393.15, abs=1e-9)
    assert cpl.min_dT > 20.0
    unlimited = couple_to_source(EXHAUST, cyc, 20.0)
    assert unlimited.T_source_out < 393.15
    assert unlimited.m_dot_wf > cpl.m_dot_wf


def test_turbine_inlet_hotter_than_source_is_rejected():
    cyc = solve_cycle("R245fa", 2.0e6, T_cond=303.15)          # T_evap about 117 C
    cold_source = HeatSource(m_dot=10.0, cp=4180.0, T_in=373.15)
    with pytest.raises(CycleError):
        couple_to_source(cold_source, cyc, 10.0)


@pytest.mark.parametrize("fluid", ["R245fa", "R1233zd(E)", "R134a", "Isobutane", "n-Pentane",
                                   "Toluene", "Water"])
def test_system_energy_and_efficiency_bounds(fluid):
    T_cond, T0, pinch = 303.15, 298.15, 10.0
    p_evap = PropsSI("P", "T", 353.15, "Q", 0, COOLPROP_NAMES.get(fluid, fluid))
    r = evaluate_orc(fluid, HOT_WATER, p_evap, T_cond, pinch=pinch, T0=T0)
    # first law for the whole system, to round-off
    assert r.Q_in - r.Q_out == pytest.approx(r.W_net, rel=1e-10)
    assert r.W_net == pytest.approx(r.W_turbine - r.W_pump, rel=1e-12)
    assert r.Q_in == pytest.approx(HOT_WATER.heat_rate(r.T_source_out), rel=1e-12)
    # thermal efficiency below Carnot between source inlet and condensing temperature
    assert 0.0 < r.eta_thermal < 1.0 - T_cond / HOT_WATER.T_in
    # second-law efficiencies between 0 and 1; using only part of the exergy is "easier"
    assert 0.0 < r.eta_second_law < 1.0
    assert 0.0 < r.eta_second_law_used < 1.0
    assert r.eta_second_law < r.eta_second_law_used
    assert 0.0 < r.heat_recovery_fraction < 1.0
    assert r.T_source_out >= r.cycle.states["2r"].T + pinch - 1e-6


def test_net_power_scales_linearly_with_source_flow():
    p_evap = 8.0e5
    r1 = evaluate_orc("R245fa", HOT_WATER, p_evap, 303.15)
    r3 = evaluate_orc("R245fa", HeatSource(30.0, 4180.0, 423.15), p_evap, 303.15)
    assert r3.W_net == pytest.approx(3.0 * r1.W_net, rel=1e-10)
    assert r3.T_source_out == pytest.approx(r1.T_source_out, abs=1e-9)
    assert r3.eta_second_law == pytest.approx(r1.eta_second_law, rel=1e-10)


def test_heat_source_validation():
    with pytest.raises(ValueError):
        HeatSource(m_dot=-1.0, cp=4180.0, T_in=400.0)
    with pytest.raises(ValueError):
        HeatSource(m_dot=1.0, cp=4180.0, T_in=400.0, T_out_min=450.0)
    with pytest.raises(ValueError):
        evaluate_orc("R245fa", HOT_WATER, 8.0e5, 303.15, T0=500.0)


def test_rate_orc_is_consistent_with_evaluate_orc():
    """Rating at the pinch-limited mass flow reproduces the pinch-based result."""
    p_evap, pinch = 8.0e5, 10.0
    ref = evaluate_orc("R245fa", HOT_WATER, p_evap, 303.15, pinch=pinch)
    rated = rate_orc("R245fa", HOT_WATER, p_evap, ref.m_dot_wf, T_cond=303.15)
    assert rated.W_net == pytest.approx(ref.W_net, rel=1e-12)
    assert rated.T_source_out == pytest.approx(ref.T_source_out, abs=1e-9)
    assert rated.coupling.min_dT == pytest.approx(pinch, abs=1e-6)
    assert rated.coupling.pinch_location == "bubble point"
    assert rated.coupling.limited_by == "specified mass flow"
    # same operating point specified through the condensing pressure
    by_p = rate_orc("R245fa", HOT_WATER, p_evap, ref.m_dot_wf, p_cond=ref.cycle.p_cond)
    assert by_p.W_net == pytest.approx(ref.W_net, rel=1e-9)


def test_rate_orc_reports_temperature_cross_for_excessive_flow():
    ref = evaluate_orc("R245fa", HOT_WATER, 8.0e5, 303.15, pinch=10.0)
    low = rate_orc("R245fa", HOT_WATER, 8.0e5, 0.5 * ref.m_dot_wf, T_cond=303.15)
    assert low.coupling.min_dT > 10.0
    high = rate_orc("R245fa", HOT_WATER, 8.0e5, 2.0 * ref.m_dot_wf, T_cond=303.15)
    assert high.coupling.min_dT < 0.0               # infeasible: flagged, not hidden
    with pytest.raises(ValueError):
        rate_orc("R245fa", HOT_WATER, 8.0e5, -1.0, T_cond=303.15)


def test_unit_conversions():
    from orcscreen.units import (degF_to_K, gpm_to_m3_per_s, K_to_degF,
                                 lbm_per_s_to_kg_per_s, psia_to_Pa)
    assert degF_to_K(32.0) == pytest.approx(273.15)
    assert degF_to_K(212.0) == pytest.approx(373.15)
    assert K_to_degF(degF_to_K(164.0)) == pytest.approx(164.0)
    assert psia_to_Pa(14.695948775513) == pytest.approx(101325.0, rel=1e-9)   # 1 atm
    assert lbm_per_s_to_kg_per_s(1.0) == pytest.approx(0.45359237)
    assert gpm_to_m3_per_s(60.0) == pytest.approx(3.785411784e-3)
