"""Optimiser tests: bounds and optimality against an independent coarse grid."""

import numpy as np
import pytest

from orcscreen import (
    CycleError,
    CycleParameters,
    FluidError,
    HeatSource,
    evaluate_orc,
    get_fluid,
    optimise_evaporation_pressure,
    pressure_bounds,
)

HOT_WATER = HeatSource(m_dot=10.0, cp=4180.0, T_in=423.15)
COOL_WATER = HeatSource(m_dot=10.0, cp=4180.0, T_in=373.15)
EXHAUST = HeatSource(m_dot=5.0, cp=1100.0, T_in=573.15)
EXHAUST_LIMITED = HeatSource(m_dot=5.0, cp=1100.0, T_in=573.15, T_out_min=393.15)

CASES = [
    ("R245fa", HOT_WATER, 0.0),
    ("R1233zd(E)", HOT_WATER, 0.0),
    ("R134a", HOT_WATER, 0.0),
    ("R1234ze(E)", COOL_WATER, 0.0),
    ("Isobutane", HOT_WATER, 5.0),
    ("n-Butane", COOL_WATER, 0.0),
    ("n-Pentane", EXHAUST, 0.0),
    ("Isopentane", EXHAUST_LIMITED, 0.0),
    ("Cyclopentane", EXHAUST, 10.0),
    ("Toluene", EXHAUST_LIMITED, 0.0),
    ("Water", EXHAUST, 20.0),
]


@pytest.mark.parametrize("fluid, source, superheat", CASES)
def test_optimum_inside_bounds_and_not_below_grid(fluid, source, superheat):
    T_cond, pinch = 303.15, 10.0
    prm = CycleParameters(superheat=superheat)
    opt = optimise_evaporation_pressure(fluid, source, T_cond, params=prm, pinch=pinch)
    fl = get_fluid(fluid)
    p_cond = fl.p_sat(T_cond)

    # bounds: above the condenser pressure, at or below 0.9 p_crit
    assert opt.p_lo > p_cond
    assert opt.p_hi <= 0.9 * fl.p_crit * (1.0 + 1e-12)
    assert opt.p_lo <= opt.p_evap <= opt.p_hi
    assert p_cond < opt.p_evap <= 0.9 * fl.p_crit * (1.0 + 1e-12)
    assert opt.result.W_net > 0.0

    # independent coarse grid of pressures (geometric spacing, different from the
    # optimiser's own temperature-uniform scan)
    best_grid = 0.0
    for p in np.geomspace(opt.p_lo, opt.p_hi, 31):
        try:
            w = evaluate_orc(fluid, source, float(p), T_cond, params=prm, pinch=pinch,
                             n_expansion_check=0).W_net
        except (CycleError, FluidError):
            continue
        best_grid = max(best_grid, w)
    assert best_grid > 0.0
    assert opt.result.W_net >= best_grid * (1.0 - 1e-9)


def test_interior_optimum_is_stationary():
    """For R245fa on 150 C water the optimum is interior: both neighbours give less power."""
    opt = optimise_evaporation_pressure("R245fa", HOT_WATER, 303.15)
    assert not opt.at_upper_bound
    p = opt.p_evap
    w0 = opt.result.W_net
    for factor in (0.97, 1.03):
        assert evaluate_orc("R245fa", HOT_WATER, factor * p, 303.15).W_net < w0


def test_upper_bound_types():
    fl = get_fluid("R134a")
    p_lo, p_hi, kind = pressure_bounds("R134a", HOT_WATER, 303.15, pinch=10.0)
    assert kind == "0.9 p_crit" and p_hi == pytest.approx(0.9 * fl.p_crit)
    assert p_lo == pytest.approx(1.01 * fl.p_sat(303.15))
    p_lo, p_hi, kind = pressure_bounds("Toluene", HOT_WATER, 303.15, pinch=10.0, superheat=5.0)
    assert kind == "source temperature"
    assert get_fluid("Toluene").T_sat(p_hi) == pytest.approx(423.15 - 10.0 - 5.0, abs=1e-6)
    opt = optimise_evaporation_pressure("R134a", HOT_WATER, 303.15)
    assert opt.at_upper_bound and opt.upper_bound_type == "0.9 p_crit"


def test_infeasible_conditions_raise():
    too_cold = HeatSource(m_dot=10.0, cp=4180.0, T_in=313.15)
    with pytest.raises(CycleError, match="source too cold"):
        optimise_evaporation_pressure("R245fa", too_cold, 303.15, pinch=10.0)
    with pytest.raises(CycleError, match="saturation range"):
        optimise_evaporation_pressure("R134a", HOT_WATER, 383.15)      # T_cond > T_crit
    with pytest.raises(FluidError):
        optimise_evaporation_pressure("NotAFluid", HOT_WATER, 303.15)
