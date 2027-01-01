"""orcscreen: working-fluid screening for subcritical Organic Rankine Cycles.

The package models a subcritical (organic) Rankine cycle with CoolProp
properties, couples it to a sensible heat source through an evaporator pinch
constraint, optimises the evaporation pressure for maximum net power and
ranks candidate working fluids.

Library functions use SI units (K, Pa, kg/s, J/(kg K), W); the command-line
tool and the screening table use deg C, bar and kW.
"""

from .cycle import CycleError, CycleParameters, CycleResult, solve_cycle
from .fluids import COOLPROP_NAMES, DEFAULT_CANDIDATES, Fluid, FluidError, State, get_fluid
from .optimize import OptimisationResult, optimise_evaporation_pressure, pressure_bounds
from .screening import (
    CSV_COLUMNS,
    ScreeningResult,
    ScreeningRow,
    format_table,
    screen_fluids,
    write_csv,
)
from .source import (
    EvaporatorCoupling,
    EvaporatorProfile,
    HeatSource,
    couple_to_source,
    coupling_at_mass_flow,
    evaporator_profile,
)
from . import units
from .system import ORCResult, evaluate_orc, rate_orc

__version__ = "0.1.0"

__all__ = [
    "COOLPROP_NAMES",
    "CSV_COLUMNS",
    "CycleError",
    "CycleParameters",
    "CycleResult",
    "DEFAULT_CANDIDATES",
    "EvaporatorCoupling",
    "EvaporatorProfile",
    "Fluid",
    "FluidError",
    "HeatSource",
    "ORCResult",
    "OptimisationResult",
    "ScreeningResult",
    "ScreeningRow",
    "State",
    "couple_to_source",
    "coupling_at_mass_flow",
    "evaluate_orc",
    "evaporator_profile",
    "format_table",
    "get_fluid",
    "optimise_evaporation_pressure",
    "pressure_bounds",
    "rate_orc",
    "screen_fluids",
    "solve_cycle",
    "units",
    "write_csv",
    "__version__",
]
