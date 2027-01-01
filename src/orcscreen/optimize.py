"""Evaporation-pressure optimisation for maximum net power on a given source.

For a sensible heat source, raising the evaporation pressure increases the
cycle efficiency but (through the pinch constraint) reduces the heat that can
be recovered, so the net power ``W_net(p_evap)`` has an interior maximum or is
limited by one of the bounds.

Bounds
------
::

    p_lo = 1.01 * p_cond
    p_hi = min( 0.9 * p_crit ,  p_sat(T_s,in - dT_pinch - dT_superheat) )

The second term of ``p_hi`` keeps the turbine inlet temperature at or below
the source inlet temperature minus the pinch.

Method
------
``W_net`` is first evaluated on a coarse grid that is uniform in evaporation
temperature; the best grid point is then refined with
``scipy.optimize.minimize_scalar(method="bounded")`` between its two
neighbours.  The grid makes the search robust against the kinks that appear
in ``W_net(p_evap)`` when the pinch location changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from .cycle import CycleError, CycleParameters
from .fluids import Fluid, FluidError, get_fluid
from .source import HeatSource
from .system import T0_DEFAULT, ORCResult, evaluate_orc

__all__ = ["OptimisationResult", "pressure_bounds", "optimise_evaporation_pressure"]

#: Upper limit of the evaporation pressure as a fraction of the critical pressure.
MAX_REDUCED_PRESSURE = 0.9


@dataclass(frozen=True)
class OptimisationResult:
    """Optimum operating point of one fluid.

    Attributes
    ----------
    result : ORCResult
        Performance at the optimum evaporation pressure.
    p_lo, p_hi : float
        Bounds of the evaporation pressure used in the search [Pa].
    upper_bound_type : str
        What sets ``p_hi``: ``"0.9 p_crit"`` or ``"source temperature"``.
    at_upper_bound : bool
        True if the optimum lies on ``p_hi`` (within 0.1 %), i.e. the fluid is
        constrained by that bound rather than by the power trade-off.
    n_evaluations : int
        Number of cycle evaluations used.
    """

    result: ORCResult
    p_lo: float
    p_hi: float
    upper_bound_type: str
    at_upper_bound: bool
    n_evaluations: int

    @property
    def p_evap(self) -> float:
        """Optimum evaporation pressure [Pa]."""
        return self.result.cycle.p_evap


def pressure_bounds(
    fluid: str | Fluid,
    source: HeatSource,
    T_cond: float,
    *,
    pinch: float = 10.0,
    superheat: float = 0.0,
) -> tuple[float, float, str]:
    """Admissible evaporation-pressure interval for a fluid and source.

    Returns
    -------
    (p_lo, p_hi, upper_bound_type) : tuple[float, float, str]
        Pressures in Pa; ``upper_bound_type`` is ``"0.9 p_crit"`` or
        ``"source temperature"``.

    Raises
    ------
    CycleError
        If the interval is empty (condensing temperature not subcritical, or
        source too cold for the requested pinch and superheat).
    """
    fl = get_fluid(fluid) if isinstance(fluid, str) else fluid
    if not (fl.T_triple < T_cond < fl.T_crit):
        raise CycleError(
            f"condensing temperature {T_cond - 273.15:.1f} C is outside the saturation range "
            f"of {fl.name} ({fl.T_triple - 273.15:.1f} to {fl.T_crit - 273.15:.1f} C)"
        )
    p_cond = fl.p_sat(T_cond)
    p_lo = 1.01 * p_cond
    p_hi = MAX_REDUCED_PRESSURE * fl.p_crit
    kind = "0.9 p_crit"
    T_evap_max = source.T_in - pinch - superheat
    if T_evap_max < fl.T_sat(p_hi):
        if T_evap_max <= fl.T_triple:
            raise CycleError("source temperature minus pinch is below the triple point")
        p_hi = fl.p_sat(T_evap_max)
        kind = "source temperature"
    if p_hi <= p_lo:
        if kind == "0.9 p_crit":
            raise CycleError(
                f"condensing pressure {p_cond / 1e5:.2f} bar is too close to the upper "
                f"pressure limit 0.9 p_crit = {p_hi / 1e5:.2f} bar of {fl.name}"
            )
        raise CycleError(
            f"source too cold: maximum evaporation temperature {T_evap_max - 273.15:.1f} C "
            f"(source inlet - pinch - superheat) does not exceed the condensing "
            f"temperature {T_cond - 273.15:.1f} C"
        )
    return p_lo, p_hi, kind


def optimise_evaporation_pressure(
    fluid: str | Fluid,
    source: HeatSource,
    T_cond: float,
    *,
    params: CycleParameters | None = None,
    pinch: float = 10.0,
    T0: float = T0_DEFAULT,
    n_grid: int = 25,
    rel_tol: float = 1e-5,
) -> OptimisationResult:
    """Find the evaporation pressure that maximises net power.

    Parameters
    ----------
    fluid : str or Fluid
        Working fluid.
    source : HeatSource
        Heat source.
    T_cond : float
        Condensing temperature [K].
    params : CycleParameters, optional
        Component parameters (superheat is held fixed during the search).
    pinch : float
        Minimum evaporator temperature difference [K].
    T0 : float
        Dead-state temperature [K].
    n_grid : int
        Number of points in the coarse scan (>= 3).
    rel_tol : float
        Pressure tolerance of the refinement relative to ``p_hi``.

    Returns
    -------
    OptimisationResult

    Raises
    ------
    CycleError
        If no feasible operating point exists.
    """
    fl = get_fluid(fluid) if isinstance(fluid, str) else fluid
    prm = params if params is not None else CycleParameters()
    p_lo, p_hi, kind = pressure_bounds(fl, source, T_cond, pinch=pinch, superheat=prm.superheat)

    n_eval = 0
    last_error: Exception | None = None

    def net_power(p: float) -> float:
        nonlocal n_eval, last_error
        n_eval += 1
        try:
            return evaluate_orc(fl, source, float(p), T_cond, params=prm, pinch=pinch,
                                T0=T0, n_expansion_check=0).W_net
        except (CycleError, FluidError) as exc:
            last_error = exc
            return 0.0  # infeasible point: no power

    # Coarse scan, uniform in saturation temperature.
    T_grid = np.linspace(fl.T_sat(p_lo), fl.T_sat(p_hi), max(n_grid, 3))
    p_grid = np.array([fl.p_sat(float(T)) for T in T_grid])
    p_grid[0], p_grid[-1] = p_lo, p_hi
    w_grid = np.array([net_power(p) for p in p_grid])
    i_best = int(np.argmax(w_grid))
    p_best, w_best = float(p_grid[i_best]), float(w_grid[i_best])

    # Local refinement between the neighbours of the best grid point.
    a = float(p_grid[max(i_best - 1, 0)])
    b = float(p_grid[min(i_best + 1, len(p_grid) - 1)])
    res = minimize_scalar(lambda p: -net_power(p), bounds=(a, b), method="bounded",
                          options={"xatol": rel_tol * p_hi})
    if -res.fun > w_best:
        p_best, w_best = float(res.x), float(-res.fun)

    if w_best <= 0.0:
        detail = f" ({last_error})" if last_error is not None else ""
        raise CycleError(f"no operating point with positive net power{detail}")

    final = evaluate_orc(fl, source, p_best, T_cond, params=prm, pinch=pinch, T0=T0)
    return OptimisationResult(
        result=final,
        p_lo=p_lo,
        p_hi=p_hi,
        upper_bound_type=kind,
        at_upper_bound=p_best >= p_hi * (1.0 - 1e-3),
        n_evaluations=n_eval,
    )
