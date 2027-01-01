"""Cycle-model tests: textbook steam Rankine benchmarks and conservation checks."""

import math

import pytest
from CoolProp.CoolProp import PropsSI

from orcscreen import CycleError, CycleParameters, solve_cycle

IDEAL = CycleParameters(eta_pump=1.0, eta_turbine=1.0)

FLUIDS = ["R245fa", "R1233zd(E)", "R134a", "R1234ze(E)", "Isobutane", "n-Butane",
          "n-Pentane", "Isopentane", "Cyclopentane", "Toluene", "Water"]


# ---------------------------------------------------------------------------
# Textbook benchmark: Cengel & Boles, Thermodynamics: An Engineering Approach,
# Example 10-1 (simple ideal Rankine cycle, steam, 3 MPa / 350 C / 75 kPa).
# Book values: w_pump = 3.03 kJ/kg, q_in = 2728.6 kJ/kg, q_out = 2018.6 kJ/kg,
# w_net = 710.0 kJ/kg, x4 = 0.8861, eta_th = 26.0 %.
# ---------------------------------------------------------------------------
def test_cengel_example_10_1_ideal_steam_rankine():
    c = solve_cycle("Water", 3.0e6, p_cond=75.0e3, T_turbine_in=350.0 + 273.15, params=IDEAL)
    assert abs(100.0 * c.eta_thermal - 26.0) < 0.3          # required tolerance
    assert abs(100.0 * c.eta_thermal - 26.0) < 0.05         # achieved
    assert c.w_net / 1e3 == pytest.approx(710.0, abs=1.0)
    assert c.q_in / 1e3 == pytest.approx(2728.6, abs=1.5)
    assert c.q_out / 1e3 == pytest.approx(2018.6, abs=1.5)
    assert c.w_pump / 1e3 == pytest.approx(3.03, abs=0.02)
    assert c.turbine_exit_quality == pytest.approx(0.8861, abs=0.001)
    assert c.expansion == "wet"
    # condenser saturation temperature at 75 kPa is 91.76 C in the steam tables
    assert c.T_cond - 273.15 == pytest.approx(91.76, abs=0.05)


# Cengel & Boles, Example 10-3 (effect of condenser pressure, superheat and
# boiler pressure on the ideal Rankine cycle; condenser at 10 kPa).
# Book values: (a) 33.4 %, (b) 37.3 %, (c) 43.0 %.
@pytest.mark.parametrize(
    "p_boiler, T_in_C, eta_book_pct",
    [(3.0e6, 350.0, 33.4), (3.0e6, 600.0, 37.3), (15.0e6, 600.0, 43.0)],
)
def test_cengel_example_10_3_ideal_steam_rankine(p_boiler, T_in_C, eta_book_pct):
    c = solve_cycle("Water", p_boiler, p_cond=10.0e3, T_turbine_in=T_in_C + 273.15, params=IDEAL)
    assert abs(100.0 * c.eta_thermal - eta_book_pct) < 0.1


# ---------------------------------------------------------------------------
# Conservation laws
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fluid", FLUIDS)
@pytest.mark.parametrize("eps", [0.0, 0.7])
def test_first_law_closure(fluid, eps):
    """q_in - q_out = w_net to round-off, with and without recuperator."""
    prm = CycleParameters(eta_pump=0.7, eta_turbine=0.8, superheat=5.0,
                          recuperator_effectiveness=eps, subcooling=2.0)
    T_cond = 313.15
    p_evap = 0.5 * PropsSI("pcrit", _cp(fluid))
    c = solve_cycle(fluid, p_evap, T_cond=T_cond, params=prm)
    assert c.q_in - c.q_out == pytest.approx(c.w_net, rel=1e-12)
    assert c.w_net == pytest.approx(c.w_turbine - c.w_pump, rel=1e-12)
    assert c.eta_thermal == pytest.approx(c.w_net / c.q_in, rel=1e-12)
    # recuperator energy balance
    s = c.states
    assert s["2r"].h - s["2"].h == pytest.approx(s["4"].h - s["4r"].h, rel=1e-12, abs=1e-9)
    assert s["2r"].h - s["2"].h == pytest.approx(c.q_recuperator, rel=1e-12, abs=1e-9)
    # below Carnot between the highest and lowest cycle temperatures
    assert 0.0 < c.eta_thermal < 1.0 - s["1"].T / s["3"].T


def _cp(name: str) -> str:
    from orcscreen import COOLPROP_NAMES
    return COOLPROP_NAMES.get(name, name)


@pytest.mark.parametrize("fluid", ["R245fa", "Isobutane", "Toluene", "Water"])
def test_second_law_entropy_generation(fluid):
    """Isentropic machines conserve entropy; real machines generate it."""
    p_evap = PropsSI("P", "T", 373.15, "Q", 0, _cp(fluid))
    ideal = solve_cycle(fluid, p_evap, T_cond=303.15, params=IDEAL).states
    # (entropy of states 2 and 4 is recomputed by CoolProp from (p, h): flash tolerance)
    assert ideal["2"].s == pytest.approx(ideal["1"].s, rel=1e-8)
    assert ideal["4"].s == pytest.approx(ideal["3"].s, rel=1e-8)
    real = solve_cycle(fluid, p_evap, T_cond=303.15,
                       params=CycleParameters(eta_pump=0.7, eta_turbine=0.8)).states
    assert real["2"].s > real["1"].s
    assert real["4"].s > real["3"].s


def test_isentropic_efficiency_definitions():
    prm = CycleParameters(eta_pump=0.65, eta_turbine=0.85)
    p_evap = 1.0e6
    c = solve_cycle("R245fa", p_evap, T_cond=303.15, params=prm)
    i = solve_cycle("R245fa", p_evap, T_cond=303.15, params=IDEAL)
    assert c.w_turbine == pytest.approx(0.85 * i.w_turbine, rel=1e-10)
    assert c.w_pump == pytest.approx(i.w_pump / 0.65, rel=1e-10)


def test_ideal_pump_work_matches_v_dp():
    """Ideal pump work of a nearly incompressible liquid: w = v1 (p2 - p1) within 1 %."""
    c = solve_cycle("Water", 3.0e6, p_cond=75.0e3, T_turbine_in=623.15, params=IDEAL)
    assert c.w_pump == pytest.approx(c.states["1"].v * (3.0e6 - 75.0e3), rel=0.01)


def test_cycle_against_independent_propssi_calculation():
    """Re-derive an R245fa cycle with CoolProp's high-level interface."""
    f, p_evap, T_cond, eta_t, eta_p, sh = "R245fa", 1.2e6, 303.15, 0.8, 0.7, 8.0
    p_cond = PropsSI("P", "T", T_cond, "Q", 0, f)
    h1 = PropsSI("H", "T", T_cond, "Q", 0, f)
    s1 = PropsSI("S", "T", T_cond, "Q", 0, f)
    h2 = h1 + (PropsSI("H", "P", p_evap, "S", s1, f) - h1) / eta_p
    T3 = PropsSI("T", "P", p_evap, "Q", 1, f) + sh
    h3 = PropsSI("H", "P", p_evap, "T", T3, f)
    s3 = PropsSI("S", "P", p_evap, "T", T3, f)
    h4 = h3 - eta_t * (h3 - PropsSI("H", "P", p_cond, "S", s3, f))
    eta = ((h3 - h4) - (h2 - h1)) / (h3 - h2)
    vfr = PropsSI("D", "P", p_evap, "T", T3, f) / PropsSI("D", "P", p_cond, "H", h4, f)
    c = solve_cycle(f, p_evap, T_cond=T_cond,
                    params=CycleParameters(eta_pump=eta_p, eta_turbine=eta_t, superheat=sh))
    assert c.eta_thermal == pytest.approx(eta, rel=1e-9)
    assert c.w_net == pytest.approx((h3 - h4) - (h2 - h1), rel=1e-9)
    assert c.volume_flow_ratio == pytest.approx(vfr, rel=1e-9)
    assert c.p_cond == pytest.approx(p_cond, rel=1e-12)


# ---------------------------------------------------------------------------
# Recuperator
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fluid", ["Toluene", "Cyclopentane", "n-Pentane", "R245fa"])
def test_recuperator_limits_and_benefit(fluid):
    p_evap = 0.4 * PropsSI("pcrit", _cp(fluid))
    base = solve_cycle(fluid, p_evap, T_cond=313.15, params=CycleParameters())
    assert base.expansion == "dry" and base.turbine_exit_superheat > 5.0
    full = solve_cycle(fluid, p_evap, T_cond=313.15,
                       params=CycleParameters(recuperator_effectiveness=1.0))
    s = full.states
    # no temperature cross, and with effectiveness 1 one terminal difference vanishes
    assert s["4r"].T >= s["2"].T - 1e-6
    assert s["2r"].T <= s["4"].T + 1e-6
    assert min(s["4r"].T - s["2"].T, s["4"].T - s["2r"].T) == pytest.approx(0.0, abs=1e-4)
    # internal heat recovery leaves the work unchanged and lowers the heat input
    assert full.w_net == pytest.approx(base.w_net, rel=1e-12)
    assert full.q_in < base.q_in
    assert full.eta_thermal > base.eta_thermal
    half = solve_cycle(fluid, p_evap, T_cond=313.15,
                       params=CycleParameters(recuperator_effectiveness=0.5))
    assert half.q_recuperator == pytest.approx(0.5 * full.q_recuperator, rel=1e-9)


def test_recuperator_inactive_for_wet_turbine_exit():
    prm = CycleParameters(recuperator_effectiveness=0.8)
    c = solve_cycle("Water", 1.0e6, T_cond=313.15, params=prm)
    assert c.expansion == "wet"
    assert c.q_recuperator == 0.0
    assert c.states["2r"] == c.states["2"]


# ---------------------------------------------------------------------------
# Expansion classification, flags, input validation
# ---------------------------------------------------------------------------
def test_wet_and_dry_expansion_classification():
    dry = solve_cycle("R245fa", 1.0e6, T_cond=303.15)
    assert dry.expansion == "dry"
    assert dry.turbine_exit_quality is None and dry.turbine_exit_superheat > 0.0
    wet = solve_cycle("R134a", PropsSI("P", "T", 353.15, "Q", 0, "R134a"), T_cond=303.15,
                      params=IDEAL)
    assert wet.expansion == "wet"
    assert 0.0 < wet.turbine_exit_quality < 1.0 and wet.turbine_exit_superheat == 0.0


def test_subatmospheric_condenser_flag():
    assert solve_cycle("Toluene", 2.0e5, T_cond=303.15).subatmospheric_condenser
    assert not solve_cycle("R245fa", 1.0e6, T_cond=303.15).subatmospheric_condenser


def test_volume_flow_ratio_and_pressure_ratio():
    c = solve_cycle("Isobutane", 1.5e6, T_cond=303.15)
    assert c.volume_flow_ratio == pytest.approx(c.states["3"].rho / c.states["4"].rho)
    assert c.volume_flow_ratio > 1.0
    assert c.pressure_ratio == pytest.approx(1.5e6 / c.p_cond)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        solve_cycle("R245fa", 1.0e6)                                  # no condenser spec
    with pytest.raises(ValueError):
        solve_cycle("R245fa", 1.0e6, T_cond=303.15, p_cond=2.0e5)     # both given
    with pytest.raises(CycleError):
        solve_cycle("R245fa", 5.0e6, T_cond=303.15)                   # supercritical
    with pytest.raises(CycleError):
        solve_cycle("R245fa", 1.0e5, T_cond=303.15)                   # below p_cond
    with pytest.raises(CycleError):
        solve_cycle("R134a", 3.0e6, T_cond=400.0)                     # T_cond > T_crit
    with pytest.raises(CycleError):
        solve_cycle("Water", 3.0e6, p_cond=75e3, T_turbine_in=400.0)  # below T_sat
    with pytest.raises(ValueError):
        CycleParameters(eta_turbine=1.2)
    with pytest.raises(ValueError):
        CycleParameters(recuperator_effectiveness=-0.1)
    assert math.isfinite(solve_cycle("Water", 3.0e6, p_cond=75e3).eta_thermal)
