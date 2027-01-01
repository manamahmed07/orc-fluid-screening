"""System-level evaluation: cycle + heat source -> power and efficiencies.

Definitions
-----------
::

    W_net   = m_wf * w_net                                   net cycle power [W]
    Q_in    = m_wf * q_in = C (T_s,in - T_s,out)             heat recovered [W]
    eta_th  = W_net / Q_in                                   first-law (thermal) efficiency
    Ex_in   = C [ (T_s,in - T0) - T0 ln(T_s,in / T0) ]       source exergy rate at inlet [W]
    eta_II  = W_net / Ex_in                                  second-law efficiency relative to
                                                             the total exergy of the source
    eta_II,used = W_net / (Ex_in - Ex_out)                   second-law efficiency relative to
                                                             the exergy actually extracted
    phi     = Q_in / [ C (T_s,in - T0) ]                     heat-recovery fraction

``W_net`` is the net shaft power of the cycle (turbine minus working-fluid
pump).  Generator/mechanical losses and the power of source-side or
cooling-side pumps and fans are not included.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cycle import CycleParameters, CycleResult, solve_cycle
from .fluids import Fluid
from .source import EvaporatorCoupling, HeatSource, couple_to_source, coupling_at_mass_flow

__all__ = ["ORCResult", "evaluate_orc", "rate_orc"]

T0_DEFAULT = 298.15  # K


@dataclass(frozen=True)
class ORCResult:
    """Performance of one fluid at one operating point on a given heat source.

    Attributes
    ----------
    cycle : CycleResult
        Specific cycle solution.
    coupling : EvaporatorCoupling
        Mass flow, source outlet temperature and pinch information.
    W_net, W_turbine, W_pump : float
        Net, turbine and pump power [W].
    Q_in, Q_out : float
        Evaporator duty and condenser duty [W].
    eta_thermal : float
        ``W_net / Q_in`` [-].
    eta_second_law : float
        ``W_net / Ex_in`` with ``Ex_in`` the source exergy rate at its inlet
        temperature relative to ``T0`` [-].
    eta_second_law_used : float
        ``W_net / (Ex_in - Ex_out)`` [-].
    exergy_in : float
        Source exergy rate at inlet relative to ``T0`` [W].
    heat_recovery_fraction : float
        ``Q_in / (C (T_s,in - T0))`` [-].
    V_turbine_out : float
        Volume flow rate at the turbine outlet ``m_wf / rho4`` [m^3/s].
    T0 : float
        Dead-state temperature [K].
    """

    cycle: CycleResult
    coupling: EvaporatorCoupling
    W_net: float
    W_turbine: float
    W_pump: float
    Q_in: float
    Q_out: float
    eta_thermal: float
    eta_second_law: float
    eta_second_law_used: float
    exergy_in: float
    heat_recovery_fraction: float
    V_turbine_out: float
    T0: float

    @property
    def m_dot_wf(self) -> float:
        """Working-fluid mass flow rate [kg/s]."""
        return self.coupling.m_dot_wf

    @property
    def T_source_out(self) -> float:
        """Source outlet temperature [K]."""
        return self.coupling.T_source_out


def evaluate_orc(
    fluid: str | Fluid,
    source: HeatSource,
    p_evap: float,
    T_cond: float,
    *,
    params: CycleParameters | None = None,
    pinch: float = 10.0,
    T0: float = T0_DEFAULT,
    n_expansion_check: int = 8,
) -> ORCResult:
    """Evaluate an ORC on a sensible heat source at a given evaporation pressure.

    Parameters
    ----------
    fluid : str or Fluid
        Working fluid.
    source : HeatSource
        Heat source.
    p_evap : float
        Evaporation pressure [Pa].
    T_cond : float
        Condensing temperature [K].
    params : CycleParameters, optional
        Component parameters.
    pinch : float
        Minimum evaporator temperature difference [K].
    T0 : float
        Dead-state temperature for the exergy analysis [K].  ``eta_second_law``
        is bounded by 1 only if ``T0 <= T_cond``.
    n_expansion_check : int
        Passed to :func:`orcscreen.cycle.solve_cycle`.

    Returns
    -------
    ORCResult

    Raises
    ------
    CycleError, FluidError
        If the operating point is infeasible for this fluid and source.
    """
    if T0 >= source.T_in:
        raise ValueError("dead-state temperature T0 must be below the source inlet temperature")
    cyc = solve_cycle(fluid, p_evap, T_cond=T_cond, params=params,
                      n_expansion_check=n_expansion_check)
    return _assemble(cyc, couple_to_source(source, cyc, pinch), source, T0)


def rate_orc(
    fluid: str | Fluid,
    source: HeatSource,
    p_evap: float,
    m_dot_wf: float,
    *,
    T_cond: float | None = None,
    p_cond: float | None = None,
    params: CycleParameters | None = None,
    T_turbine_in: float | None = None,
    T0: float = T0_DEFAULT,
) -> ORCResult:
    """Rate a known operating point: pressures and working-fluid flow are given.

    Unlike :func:`evaluate_orc`, the mass flow is an input and the evaporator
    pinch is a result (``result.coupling.min_dT``, negative if the data imply
    a temperature cross).  Intended for comparing the model with published
    design or operating data of an existing plant.

    Parameters
    ----------
    fluid : str or Fluid
        Working fluid.
    source : HeatSource
        Heat source (its ``T_out_min`` is ignored).
    p_evap : float
        Evaporation pressure [Pa].
    m_dot_wf : float
        Working-fluid mass flow rate [kg/s].
    T_cond, p_cond : float, optional
        Condensing temperature [K] or pressure [Pa]; give exactly one.
    params : CycleParameters, optional
        Component parameters.
    T_turbine_in : float, optional
        Turbine inlet temperature [K]; overrides ``params.superheat``.
    T0 : float
        Dead-state temperature [K].

    Returns
    -------
    ORCResult
    """
    if T0 >= source.T_in:
        raise ValueError("dead-state temperature T0 must be below the source inlet temperature")
    cyc = solve_cycle(fluid, p_evap, T_cond=T_cond, p_cond=p_cond, params=params,
                      T_turbine_in=T_turbine_in)
    return _assemble(cyc, coupling_at_mass_flow(source, cyc, m_dot_wf), source, T0)


def _assemble(cyc: CycleResult, cpl: EvaporatorCoupling, source: HeatSource,
              T0: float) -> ORCResult:
    """Combine a cycle and its source coupling into system-level results."""
    m = cpl.m_dot_wf
    W_net = m * cyc.w_net
    ex_in = source.exergy_rate(T0)
    ex_out = source.exergy_rate(T0, cpl.T_source_out)
    ex_used = ex_in - ex_out
    return ORCResult(
        cycle=cyc,
        coupling=cpl,
        W_net=W_net,
        W_turbine=m * cyc.w_turbine,
        W_pump=m * cyc.w_pump,
        Q_in=m * cyc.q_in,
        Q_out=m * cyc.q_out,
        eta_thermal=cyc.eta_thermal,
        eta_second_law=W_net / ex_in,
        eta_second_law_used=W_net / ex_used if ex_used > 0.0 else 0.0,
        exergy_in=ex_in,
        heat_recovery_fraction=m * cyc.q_in / (source.capacity_rate * (source.T_in - T0)),
        V_turbine_out=m / cyc.states["4"].rho,
        T0=T0,
    )
