"""Sensible heat source and its coupling to the evaporator through a pinch constraint.

The source is a single-phase stream with constant specific heat (hot water,
thermal oil, exhaust gas) cooled in a counter-flow evaporator (preheater +
boiler + optional superheater).

Counter-flow energy balance
---------------------------
With ``C = m_s * cp_s`` [W/K] the source capacity rate and ``h`` the local
working-fluid enthalpy (``h_in`` at the evaporator inlet, ``h3`` at the
turbine inlet), the source temperature facing the working fluid at ``h`` is::

    T_s(h) = T_s,in - m_wf * (h3 - h) / C

The pinch constraint ``T_s(h) - T_wf(h) >= dT_pinch`` for all ``h`` gives the
largest admissible working-fluid mass flow in closed form::

    m_wf = C * min_h [ (T_s,in - dT_pinch - T_wf(h)) / (h3 - h) ]

The minimum is searched over a discretised T-h profile of the working fluid
(inlet, preheater, bubble point, dew point, superheater) and refined locally
with a bounded scalar minimisation, so that pinch points inside the preheater
(which occur close to the critical pressure where the liquid heat capacity
rises steeply) are found as well as the usual bubble-point pinch.

Units: SI (K, Pa, kg/s, J/(kg K), W).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from .cycle import CycleError, CycleResult
from .fluids import Fluid, get_fluid

__all__ = [
    "HeatSource",
    "EvaporatorCoupling",
    "EvaporatorProfile",
    "couple_to_source",
    "coupling_at_mass_flow",
    "evaporator_profile",
]


@dataclass(frozen=True)
class HeatSource:
    """Sensible heat source with constant specific heat.

    Attributes
    ----------
    m_dot : float
        Source mass flow rate [kg/s].
    cp : float
        Source specific heat capacity, assumed constant [J/(kg K)].
    T_in : float
        Source inlet temperature [K].
    T_out_min : float or None
        Optional lower limit on the source outlet temperature [K], e.g. an
        acid dew-point limit for exhaust gas or a required return temperature.
    """

    m_dot: float
    cp: float
    T_in: float
    T_out_min: float | None = None

    def __post_init__(self) -> None:
        if self.m_dot <= 0.0 or self.cp <= 0.0:
            raise ValueError("source m_dot and cp must be positive")
        if self.T_in <= 0.0:
            raise ValueError("source T_in must be an absolute temperature in K")
        if self.T_out_min is not None and not (0.0 < self.T_out_min < self.T_in):
            raise ValueError("source T_out_min must be below T_in")

    @property
    def capacity_rate(self) -> float:
        """Heat capacity rate ``C = m_dot * cp`` [W/K]."""
        return self.m_dot * self.cp

    def heat_rate(self, T_out: float) -> float:
        """Heat released when the source is cooled to ``T_out``: ``C (T_in - T_out)`` [W]."""
        return self.capacity_rate * (self.T_in - T_out)

    def exergy_rate(self, T0: float, T: float | None = None) -> float:
        """Flow exergy of the source at temperature ``T`` relative to dead state ``T0`` [W].

        For a constant-cp stream at constant pressure::

            Ex = C * [ (T - T0) - T0 * ln(T / T0) ]

        ``T`` defaults to the inlet temperature.
        """
        if T0 <= 0.0:
            raise ValueError("dead-state temperature T0 must be positive (K)")
        T_ = self.T_in if T is None else T
        return self.capacity_rate * ((T_ - T0) - T0 * math.log(T_ / T0))


@dataclass(frozen=True)
class EvaporatorCoupling:
    """Result of coupling a cycle to a heat source.

    Attributes
    ----------
    m_dot_wf : float
        Working-fluid mass flow rate [kg/s].
    Q_evap : float
        Evaporator duty ``m_wf (h3 - h_in)`` [W].
    T_source_out : float
        Source outlet temperature [K].
    min_dT : float
        Smallest source-to-working-fluid temperature difference found along
        the evaporator [K].
    T_wf_at_min_dT : float
        Working-fluid temperature at the location of ``min_dT`` [K].
    pinch_location : str
        ``"cold end"``, ``"preheater"``, ``"bubble point"``, ``"boiler"``,
        ``"superheater"`` or ``"hot end"``.
    limited_by : str
        ``"pinch"``, ``"source outlet temperature"`` or ``"specified mass flow"``.
    """

    m_dot_wf: float
    Q_evap: float
    T_source_out: float
    min_dT: float
    T_wf_at_min_dT: float
    pinch_location: str
    limited_by: str


@dataclass(frozen=True)
class EvaporatorProfile:
    """Discretised counter-flow temperature profile of the evaporator.

    Attributes
    ----------
    Q : numpy.ndarray
        Cumulative heat transferred to the working fluid, measured from the
        working-fluid inlet (= source outlet) [W].
    T_wf : numpy.ndarray
        Working-fluid temperature [K].
    T_source : numpy.ndarray
        Source temperature at the same location [K].
    """

    Q: np.ndarray
    T_wf: np.ndarray
    T_source: np.ndarray

    @property
    def dT(self) -> np.ndarray:
        """Local temperature difference ``T_source - T_wf`` [K]."""
        return self.T_source - self.T_wf

    @property
    def min_dT(self) -> float:
        """Smallest temperature difference on the profile [K]."""
        return float(np.min(self.dT))


class _WFProfile:
    """Working-fluid temperature as a function of enthalpy at the evaporation pressure."""

    def __init__(self, fluid: Fluid, cycle: CycleResult) -> None:
        self.fluid = fluid
        self.p = cycle.p_evap
        self.T_evap = cycle.T_evap
        self.h_in = cycle.states["2r"].h
        self.T_in = cycle.states["2r"].T
        self.h_out = cycle.states["3"].h
        self.T_out = cycle.states["3"].T
        self.h_f = fluid.state_pq(self.p, 0.0).h
        self.h_g = fluid.state_pq(self.p, 1.0).h

    def T(self, h: float) -> float:
        if h <= self.h_in:
            return self.T_in
        if h >= self.h_out:
            return self.T_out
        if self.h_f <= h <= self.h_g:
            return self.T_evap
        return self.fluid.state_ph(self.p, h).T

    def grid(self, n_preheat: int, n_superheat: int) -> np.ndarray:
        """Enthalpy nodes: inlet..bubble point, dew point..outlet (inclusive)."""
        pre = np.linspace(self.h_in, self.h_f, max(n_preheat, 1) + 1)
        if self.h_out > self.h_g + 1e-9:
            sh = np.linspace(self.h_g, self.h_out, max(n_superheat, 1) + 1)
        else:
            sh = np.array([self.h_out])
        return np.concatenate([pre, sh])


def couple_to_source(
    source: HeatSource,
    cycle: CycleResult,
    pinch: float,
    *,
    n_preheat: int = 40,
    n_superheat: int = 10,
) -> EvaporatorCoupling:
    """Working-fluid mass flow that satisfies the evaporator pinch constraint.

    Parameters
    ----------
    source : HeatSource
        Heat source (mass flow, cp, inlet temperature, optional outlet limit).
    cycle : CycleResult
        Solved cycle; the evaporator heats the fluid from state ``2r`` to ``3``.
    pinch : float
        Minimum allowed temperature difference in the evaporator [K], > 0.
    n_preheat, n_superheat : int
        Number of enthalpy intervals used to discretise the liquid preheating
        and vapour superheating sections.

    Returns
    -------
    EvaporatorCoupling

    Raises
    ------
    CycleError
        If the turbine inlet temperature exceeds ``T_source,in - pinch``.

    Notes
    -----
    ``m_wf = C * min_h (T_s,in - pinch - T_wf(h)) / (h3 - h)``; if the source
    has a minimum outlet temperature the additional bound
    ``m_wf <= C (T_s,in - T_out,min) / (h3 - h_in)`` is applied.
    """
    if pinch <= 0.0:
        raise ValueError("pinch must be positive (K)")
    fluid = get_fluid(cycle.fluid)
    prof = _WFProfile(fluid, cycle)
    C = source.capacity_rate
    T_hot = source.T_in - pinch  # highest working-fluid temperature allowed

    if prof.T_out > T_hot + 1e-9:
        raise CycleError(
            f"{cycle.fluid}: turbine inlet temperature {prof.T_out:.2f} K exceeds source inlet "
            f"temperature minus pinch ({T_hot:.2f} K)"
        )

    dh_total = prof.h_out - prof.h_in

    def ratio(h: float) -> float:
        return (T_hot - prof.T(h)) / (prof.h_out - h)

    h_nodes = prof.grid(n_preheat, n_superheat)[:-1]  # exclude h3 (ratio is 0/0 or +inf there)
    r_nodes = np.array([ratio(float(h)) for h in h_nodes])
    i_min = int(np.argmin(r_nodes))
    r_min = float(r_nodes[i_min])
    h_min = float(h_nodes[i_min])

    # Local refinement around the best node, staying inside its section
    # (liquid: nodes 0..n_pre, vapour: nodes n_pre+1..end).
    i_bub = max(n_preheat, 1)
    lo_i, hi_i = (0, i_bub) if i_min <= i_bub else (i_bub + 1, len(h_nodes) - 1)
    a = float(h_nodes[max(i_min - 1, lo_i)])
    b = float(h_nodes[min(i_min + 1, hi_i)])
    if b - a > 1e-9 * dh_total:
        res = minimize_scalar(ratio, bounds=(a, b), method="bounded",
                              options={"xatol": 1e-7 * dh_total})
        if res.fun < r_min:
            r_min, h_min = float(res.fun), float(res.x)

    # r_min * dh_total is the source temperature drop [K]; require a meaningful one.
    if r_min * dh_total <= 1e-9:
        raise CycleError(
            f"{cycle.fluid}: no positive working-fluid flow satisfies the {pinch:g} K pinch "
            f"(working fluid reaches the source inlet temperature minus pinch)"
        )

    m_wf = C * r_min
    limited_by = "pinch"
    if source.T_out_min is not None:
        m_limit = C * (source.T_in - source.T_out_min) / dh_total
        if m_limit < m_wf:
            m_wf = m_limit
            limited_by = "source outlet temperature"

    T_source_out = source.T_in - m_wf * dh_total / C

    # Actual minimum temperature difference and its location.
    cand_h = [h_min, prof.h_in, prof.h_f, prof.h_out]
    cand_dT = [source.T_in - m_wf * (prof.h_out - h) / C - prof.T(h) for h in cand_h]
    k = int(np.argmin(cand_dT))
    h_star, min_dT = cand_h[k], float(cand_dT[k])
    return EvaporatorCoupling(
        m_dot_wf=m_wf,
        Q_evap=m_wf * dh_total,
        T_source_out=T_source_out,
        min_dT=min_dT,
        T_wf_at_min_dT=prof.T(h_star),
        pinch_location=_locate(prof, h_star),
        limited_by=limited_by,
    )


def _locate(prof: _WFProfile, h_star: float) -> str:
    """Name of the evaporator location at working-fluid enthalpy ``h_star``."""
    tol = 1e-6 * (prof.h_out - prof.h_in)
    if h_star >= prof.h_out - tol:
        return "hot end"
    if h_star <= prof.h_in + tol:
        return "cold end"
    if abs(h_star - prof.h_f) <= tol:
        return "bubble point"
    if h_star < prof.h_f:
        return "preheater"
    if h_star <= prof.h_g + tol:
        return "boiler"
    return "superheater"


def coupling_at_mass_flow(
    source: HeatSource,
    cycle: CycleResult,
    m_dot_wf: float,
    *,
    n_preheat: int = 100,
    n_superheat: int = 40,
) -> EvaporatorCoupling:
    """Evaporator energy balance for a *specified* working-fluid mass flow.

    Use this to rate a reported operating point of an existing plant, where
    the mass flow is known and the pinch is a result rather than an input.

    Parameters
    ----------
    source : HeatSource
    cycle : CycleResult
    m_dot_wf : float
        Working-fluid mass flow rate [kg/s], > 0.
    n_preheat, n_superheat : int
        Discretisation of the preheating and superheating sections.

    Returns
    -------
    EvaporatorCoupling
        ``T_source_out = T_s,in - m_wf (h3 - h_in) / C`` and the smallest
        temperature difference on the profile.  ``min_dT`` is returned as
        computed and is negative if the specified flow implies a temperature
        cross (the reported data are then not consistent with a counter-flow
        evaporator).  ``limited_by`` is ``"specified mass flow"``.
    """
    if m_dot_wf <= 0.0:
        raise ValueError("m_dot_wf must be positive")
    prof = _WFProfile(get_fluid(cycle.fluid), cycle)
    C = source.capacity_rate
    h_nodes = prof.grid(n_preheat, n_superheat)
    dT = np.array([source.T_in - m_dot_wf * (prof.h_out - float(h)) / C - prof.T(float(h))
                   for h in h_nodes])
    k = int(np.argmin(dT))
    h_star = float(h_nodes[k])
    dh_total = prof.h_out - prof.h_in
    return EvaporatorCoupling(
        m_dot_wf=m_dot_wf,
        Q_evap=m_dot_wf * dh_total,
        T_source_out=source.T_in - m_dot_wf * dh_total / C,
        min_dT=float(dT[k]),
        T_wf_at_min_dT=prof.T(h_star),
        pinch_location=_locate(prof, h_star),
        limited_by="specified mass flow",
    )


def evaporator_profile(
    source: HeatSource,
    cycle: CycleResult,
    m_dot_wf: float,
    *,
    n_preheat: int = 100,
    n_boil: int = 20,
    n_superheat: int = 40,
) -> EvaporatorProfile:
    """Counter-flow T-Q profile of the evaporator for a given working-fluid flow.

    The profile is independent of :func:`couple_to_source` and can be used to
    verify the pinch constraint on a different (finer) discretisation.

    Parameters
    ----------
    source : HeatSource
    cycle : CycleResult
    m_dot_wf : float
        Working-fluid mass flow rate [kg/s].
    n_preheat, n_boil, n_superheat : int
        Number of intervals in the preheating, boiling and superheating sections.

    Returns
    -------
    EvaporatorProfile
        Arrays ordered from the working-fluid inlet (cold end) to the outlet
        (hot end).
    """
    fluid = get_fluid(cycle.fluid)
    prof = _WFProfile(fluid, cycle)
    parts = [np.linspace(prof.h_in, prof.h_f, n_preheat + 1)]
    h_boil_end = min(prof.h_g, prof.h_out)
    parts.append(np.linspace(prof.h_f, h_boil_end, n_boil + 1)[1:])
    if prof.h_out > prof.h_g + 1e-9:
        parts.append(np.linspace(prof.h_g, prof.h_out, n_superheat + 1)[1:])
    h = np.concatenate(parts)
    T_wf = np.array([prof.T(float(x)) for x in h])
    T_src = source.T_in - m_dot_wf * (prof.h_out - h) / source.capacity_rate
    return EvaporatorProfile(Q=m_dot_wf * (h - prof.h_in), T_wf=T_wf, T_source=T_src)
