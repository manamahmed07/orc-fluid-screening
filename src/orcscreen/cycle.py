"""Subcritical Rankine cycle model (per unit mass of working fluid).

State numbering
---------------
::

    1   condenser outlet / pump inlet      (saturated or subcooled liquid, p_cond)
    2   pump outlet                        (compressed liquid, p_evap)
    2r  recuperator cold-side outlet       (= evaporator inlet; equals 2 without recuperator)
    3   evaporator outlet / turbine inlet  (saturated or superheated vapour, p_evap)
    4   turbine outlet                     (p_cond; superheated vapour or wet mixture)
    4r  recuperator hot-side outlet        (= condenser inlet; equals 4 without recuperator)

Governing equations (specific quantities, J/kg)
-----------------------------------------------
::

    pump          h2  = h1 + (h(p_evap, s1) - h1) / eta_pump
    turbine       h4  = h3 - eta_turbine * (h3 - h(p_cond, s3))
    recuperator   q_rec = eps * min(h4 - h(p_cond, T_hot,min), h(p_evap, T_cold,max) - h2)
                  h2r = h2 + q_rec,   h4r = h4 - q_rec
    evaporator    q_in  = h3 - h2r
    condenser     q_out = h4r - h1
    work          w_net = (h3 - h4) - (h2 - h1)
    efficiency    eta_th = w_net / q_in

Pressure drops in heat exchangers and piping and heat losses are neglected.
All quantities are SI (K, Pa, J/kg, J/(kg K), kg/m^3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fluids import Fluid, FluidError, State, get_fluid

__all__ = ["CycleParameters", "CycleResult", "CycleError", "solve_cycle"]

P_ATM = 101_325.0  # Pa, standard atmosphere


class CycleError(ValueError):
    """Raised when the requested cycle is physically infeasible for the fluid."""


@dataclass(frozen=True)
class CycleParameters:
    """Component parameters of the cycle.

    Attributes
    ----------
    eta_pump : float
        Pump isentropic efficiency, ``(h2s - h1) / (h2 - h1)`` [-], 0 < eta <= 1.
    eta_turbine : float
        Turbine (expander) isentropic efficiency, ``(h3 - h4) / (h3 - h4s)`` [-],
        0 < eta <= 1.
    superheat : float
        Superheat at the turbine inlet above the evaporation temperature [K].
        ``0`` gives a saturated-vapour turbine inlet.
    recuperator_effectiveness : float
        Recuperator effectiveness [-], 0 (no recuperator) to 1.  Defined as the
        actual heat duty divided by the maximum duty allowed by the inlet
        temperatures, with the hot side restricted to desuperheating and the
        cold side restricted to the liquid phase.
    subcooling : float
        Subcooling at the condenser outlet below the condensing temperature [K].
    """

    eta_pump: float = 0.70
    eta_turbine: float = 0.80
    superheat: float = 0.0
    recuperator_effectiveness: float = 0.0
    subcooling: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 < self.eta_pump <= 1.0):
            raise ValueError("eta_pump must be in (0, 1]")
        if not (0.0 < self.eta_turbine <= 1.0):
            raise ValueError("eta_turbine must be in (0, 1]")
        if self.superheat < 0.0:
            raise ValueError("superheat must be >= 0 K")
        if not (0.0 <= self.recuperator_effectiveness <= 1.0):
            raise ValueError("recuperator_effectiveness must be in [0, 1]")
        if self.subcooling < 0.0:
            raise ValueError("subcooling must be >= 0 K")


@dataclass(frozen=True)
class CycleResult:
    """Solved cycle (specific quantities per kg of working fluid).

    Attributes
    ----------
    fluid : str
        Fluid name.
    states : dict[str, State]
        State points keyed ``"1", "2", "2r", "3", "4", "4r"``.
    p_evap, p_cond : float
        Evaporation and condensing pressure [Pa].
    T_evap, T_cond : float
        Saturation temperatures at ``p_evap`` and ``p_cond`` [K].
    w_pump, w_turbine, w_net : float
        Specific pump work input, turbine work output and net work [J/kg].
    q_in, q_out, q_recuperator : float
        Specific heat added in the evaporator, rejected in the condenser and
        exchanged internally in the recuperator [J/kg].
    eta_thermal : float
        First-law efficiency ``w_net / q_in`` [-].
    volume_flow_ratio : float
        Turbine outlet-to-inlet volume-flow ratio ``rho3 / rho4`` [-].
    turbine_exit_quality : float or None
        Vapour quality at the turbine outlet if it is two-phase, else ``None``.
    turbine_exit_superheat : float
        Superheat at the turbine outlet, ``T4 - T_cond`` [K] (0 if wet).
    min_expansion_quality : float or None
        Lowest vapour quality found along the expansion line (inlet, outlet and
        intermediate pressures), ``None`` if the line never enters the
        two-phase region.
    expansion : str
        ``"dry"`` (never two-phase), ``"wet"`` (two-phase at the outlet) or
        ``"wet-intermediate"`` (dry at the outlet but the expansion line
        crosses the two-phase region, which happens for retrograde fluids
        started close to the critical point).
    back_work_ratio : float
        ``w_pump / w_turbine`` [-].
    """

    fluid: str
    params: CycleParameters
    states: dict[str, State]
    p_evap: float
    p_cond: float
    T_evap: float
    T_cond: float
    w_pump: float
    w_turbine: float
    w_net: float
    q_in: float
    q_out: float
    q_recuperator: float
    eta_thermal: float
    volume_flow_ratio: float
    turbine_exit_quality: float | None
    turbine_exit_superheat: float
    min_expansion_quality: float | None
    expansion: str
    back_work_ratio: float

    @property
    def pressure_ratio(self) -> float:
        """Turbine pressure ratio ``p_evap / p_cond`` [-]."""
        return self.p_evap / self.p_cond

    @property
    def subatmospheric_condenser(self) -> bool:
        """True if the condensing pressure is below 101 325 Pa (air in-leakage risk)."""
        return self.p_cond < P_ATM


def _expansion_path_quality(
    fluid: Fluid, st3: State, p_cond: float, eta_turbine: float, n: int
) -> float | None:
    """Minimum quality at ``n`` intermediate pressures of the expansion line.

    The expansion line is approximated by applying the overall isentropic
    efficiency to every partial expansion from the inlet:
    ``h(p) = h3 - eta_turbine * (h3 - h(p, s3))``.
    Returns ``None`` if no intermediate point is two-phase.
    """
    if n <= 0:
        return None
    q_min: float | None = None
    for p in np.geomspace(st3.p, p_cond, n + 2)[1:-1]:
        try:
            h_s = fluid.state_ps(float(p), st3.s).h
            st = fluid.state_ph(float(p), st3.h - eta_turbine * (st3.h - h_s))
        except FluidError:
            continue
        if st.quality is not None and (q_min is None or st.quality < q_min):
            q_min = st.quality
    return q_min


def solve_cycle(
    fluid: str | Fluid,
    p_evap: float,
    *,
    T_cond: float | None = None,
    p_cond: float | None = None,
    params: CycleParameters | None = None,
    T_turbine_in: float | None = None,
    n_expansion_check: int = 8,
) -> CycleResult:
    """Solve a subcritical Rankine cycle for one working fluid.

    Parameters
    ----------
    fluid : str or Fluid
        Working fluid (any CoolProp pure fluid, including ``"Water"``).
    p_evap : float
        Evaporation pressure [Pa]; must satisfy ``p_cond < p_evap < p_crit``.
    T_cond : float, optional
        Condensing (saturation) temperature [K].  Give exactly one of
        ``T_cond`` and ``p_cond``.
    p_cond : float, optional
        Condensing pressure [Pa].
    params : CycleParameters, optional
        Component efficiencies, superheat, recuperator effectiveness and
        subcooling.  Defaults to ``CycleParameters()``.
    T_turbine_in : float, optional
        Turbine inlet temperature [K].  If given it overrides
        ``params.superheat``; it must not be below the evaporation temperature.
    n_expansion_check : int
        Number of intermediate pressures at which the expansion line is tested
        for two-phase states (0 disables the check).

    Returns
    -------
    CycleResult

    Raises
    ------
    CycleError
        If the pressures/temperatures do not define a feasible subcritical cycle.
    FluidError
        If CoolProp cannot evaluate a state (e.g. outside the EOS range).
    """
    fl = get_fluid(fluid) if isinstance(fluid, str) else fluid
    prm = params if params is not None else CycleParameters()

    if (T_cond is None) == (p_cond is None):
        raise ValueError("give exactly one of T_cond and p_cond")

    # ---- condenser saturation level ---------------------------------------
    if T_cond is not None:
        if not (fl.T_triple < T_cond < fl.T_crit):
            raise CycleError(
                f"{fl.name}: condensing temperature {T_cond:.2f} K is outside "
                f"({fl.T_triple:.2f}, {fl.T_crit:.2f}) K (triple point, critical point)"
            )
        sat1 = fl.state_tq(T_cond, 0.0)
        p_cond_ = sat1.p
        T_cond_ = T_cond
    else:
        assert p_cond is not None
        if not (0.0 < p_cond < fl.p_crit):
            raise CycleError(f"{fl.name}: condensing pressure {p_cond:.6g} Pa is not subcritical")
        sat1 = fl.state_pq(p_cond, 0.0)
        p_cond_ = p_cond
        T_cond_ = sat1.T

    if not (p_cond_ < p_evap < fl.p_crit):
        raise CycleError(
            f"{fl.name}: evaporation pressure {p_evap:.6g} Pa must lie between the "
            f"condensing pressure {p_cond_:.6g} Pa and the critical pressure {fl.p_crit:.6g} Pa"
        )

    # ---- state 1: pump inlet ------------------------------------------------
    if prm.subcooling > 0.0:
        st1 = fl.state_pT(p_cond_, T_cond_ - prm.subcooling)
    else:
        st1 = sat1

    # ---- state 2: pump outlet -------------------------------------------------
    h2s = fl.state_ps(p_evap, st1.s).h
    st2 = fl.state_ph(p_evap, st1.h + (h2s - st1.h) / prm.eta_pump)

    # ---- state 3: turbine inlet -------------------------------------------------
    sat_l = fl.state_pq(p_evap, 0.0)
    sat_v = fl.state_pq(p_evap, 1.0)
    T_evap = sat_l.T
    if T_turbine_in is not None:
        superheat = T_turbine_in - T_evap
        if superheat < -1e-6:
            raise CycleError(
                f"{fl.name}: turbine inlet temperature {T_turbine_in:.2f} K is below the "
                f"evaporation temperature {T_evap:.2f} K at {p_evap:.6g} Pa"
            )
    else:
        superheat = prm.superheat
    st3 = fl.state_pT(p_evap, T_evap + superheat) if superheat > 1e-6 else sat_v

    # ---- state 4: turbine outlet ----------------------------------------------
    h4s = fl.state_ps(p_cond_, st3.s).h
    st4 = fl.state_ph(p_cond_, st3.h - prm.eta_turbine * (st3.h - h4s))

    # ---- recuperator ------------------------------------------------------------
    q_rec = 0.0
    if prm.recuperator_effectiveness > 0.0 and st4.quality is None and st4.T > st2.T:
        # Hot side (vapour at p_cond) can at best be cooled to the cold inlet
        # temperature, but is not allowed to start condensing.
        if st2.T > T_cond_ + 1e-6:
            h_hot_min = fl.state_pT(p_cond_, st2.T).h
        else:
            h_hot_min = fl.state_pq(p_cond_, 1.0).h
        # Cold side (liquid at p_evap) can at best be heated to the hot inlet
        # temperature, but is not allowed to start boiling.
        if st4.T < T_evap - 1e-6:
            h_cold_max = fl.state_pT(p_evap, st4.T).h
        else:
            h_cold_max = sat_l.h
        q_max = min(st4.h - h_hot_min, h_cold_max - st2.h)
        q_rec = prm.recuperator_effectiveness * max(q_max, 0.0)

    if q_rec > 0.0:
        st2r = fl.state_ph(p_evap, st2.h + q_rec)
        st4r = fl.state_ph(p_cond_, st4.h - q_rec)
    else:
        st2r, st4r = st2, st4

    # ---- energy balances ----------------------------------------------------------
    w_pump = st2.h - st1.h
    w_turbine = st3.h - st4.h
    w_net = w_turbine - w_pump
    q_in = st3.h - st2r.h
    q_out = st4r.h - st1.h

    # ---- expansion characterisation ---------------------------------------------
    q_path = _expansion_path_quality(fl, st3, p_cond_, prm.eta_turbine, n_expansion_check)
    qualities = [q for q in (st4.quality, q_path) if q is not None]
    min_q = min(qualities) if qualities else None
    if st4.quality is not None and st4.quality < 1.0:
        expansion = "wet"
    elif q_path is not None and q_path < 1.0:
        expansion = "wet-intermediate"
    else:
        expansion = "dry"
        min_q = None

    return CycleResult(
        fluid=fl.name,
        params=prm,
        states={"1": st1, "2": st2, "2r": st2r, "3": st3, "4": st4, "4r": st4r},
        p_evap=p_evap,
        p_cond=p_cond_,
        T_evap=T_evap,
        T_cond=T_cond_,
        w_pump=w_pump,
        w_turbine=w_turbine,
        w_net=w_net,
        q_in=q_in,
        q_out=q_out,
        q_recuperator=q_rec,
        eta_thermal=w_net / q_in,
        volume_flow_ratio=st3.rho / st4.rho,
        turbine_exit_quality=st4.quality if (st4.quality is not None and st4.quality < 1.0) else None,
        turbine_exit_superheat=max(st4.T - T_cond_, 0.0) if st4.quality is None else 0.0,
        min_expansion_quality=min_q,
        expansion=expansion,
        back_work_ratio=w_pump / w_turbine if w_turbine > 0.0 else float("inf"),
    )
