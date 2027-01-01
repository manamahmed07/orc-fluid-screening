"""Thin, fluid-agnostic wrapper around CoolProp's Helmholtz-energy backend.

All quantities are SI: temperature in K, pressure in Pa, specific enthalpy in
J/kg, specific entropy in J/(kg K), density in kg/m^3.  Vapour quality is the
vapour mass fraction (0 = saturated liquid, 1 = saturated vapour) and is
``None`` for single-phase states.

Only pure (or pseudo-pure) fluids are supported; the package assumes that
boiling and condensation take place at constant temperature.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import CoolProp
from CoolProp import AbstractState

__all__ = [
    "DEFAULT_CANDIDATES",
    "COOLPROP_NAMES",
    "Fluid",
    "FluidError",
    "State",
    "get_fluid",
]

#: Display name -> CoolProp fluid identifier for the default candidate list.
COOLPROP_NAMES: dict[str, str] = {
    "R245fa": "R245fa",
    "R1233zd(E)": "R1233zd(E)",
    "R134a": "R134a",
    "R1234ze(E)": "R1234ze(E)",
    "Isobutane": "IsoButane",
    "n-Butane": "n-Butane",
    "n-Pentane": "n-Pentane",
    "Isopentane": "Isopentane",
    "Cyclopentane": "CycloPentane",
    "Toluene": "Toluene",
}

#: Default candidate working fluids screened by :func:`orcscreen.screen_fluids`.
DEFAULT_CANDIDATES: tuple[str, ...] = tuple(COOLPROP_NAMES)


class FluidError(ValueError):
    """Raised when a fluid is unknown to CoolProp or a state cannot be evaluated."""


@dataclass(frozen=True)
class State:
    """Thermodynamic state point.

    Attributes
    ----------
    T : float
        Temperature [K].
    p : float
        Pressure [Pa].
    h : float
        Specific enthalpy [J/kg].
    s : float
        Specific entropy [J/(kg K)].
    rho : float
        Mass density [kg/m^3].
    quality : float or None
        Vapour mass fraction for two-phase/saturated states, ``None`` if the
        state is single-phase.
    """

    T: float
    p: float
    h: float
    s: float
    rho: float
    quality: float | None

    @property
    def v(self) -> float:
        """Specific volume [m^3/kg]."""
        return 1.0 / self.rho


class Fluid:
    """Property interface for one pure working fluid.

    Parameters
    ----------
    name : str
        Display name or any identifier accepted by CoolProp (e.g. ``"R245fa"``,
        ``"Isobutane"``, ``"Water"``).

    Notes
    -----
    Properties come from CoolProp's ``HEOS`` backend (multiparameter Helmholtz
    equations of state).  The reference state for ``h`` and ``s`` is the
    CoolProp default of each fluid; only differences are used in this package.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.coolprop_name = COOLPROP_NAMES.get(name, name)
        try:
            self._as = AbstractState("HEOS", self.coolprop_name)
        except Exception as exc:  # CoolProp raises ValueError with a long message
            raise FluidError(f"fluid '{name}' is not available in CoolProp") from exc
        try:
            self.T_crit: float = self._as.T_critical()
            self.p_crit: float = self._as.p_critical()
            self.T_min: float = self._as.Tmin()
            self.T_max: float = self._as.Tmax()
            self.T_triple: float = self._as.Ttriple()
            self.molar_mass: float = self._as.molar_mass()  # kg/mol
        except Exception as exc:
            raise FluidError(
                f"fluid '{name}' has no critical/triple-point data in CoolProp"
            ) from exc

    def __repr__(self) -> str:
        return f"Fluid({self.name!r})"

    # ------------------------------------------------------------------
    # state constructors
    # ------------------------------------------------------------------
    def _snapshot(self) -> State:
        a = self._as
        if a.phase() == CoolProp.iphase_twophase:
            q: float | None = min(1.0, max(0.0, a.Q()))
        else:
            q = None
        return State(T=a.T(), p=a.p(), h=a.hmass(), s=a.smass(), rho=a.rhomass(), quality=q)

    def _update(self, pair: int, v1: float, v2: float, what: str) -> State:
        # The constructors below return the *specified* inputs unchanged (rather
        # than the values CoolProp recomputes after its flash iteration), so
        # that energy balances built from these states close to round-off.
        try:
            self._as.update(pair, v1, v2)
            return self._snapshot()
        except Exception as exc:
            raise FluidError(f"{self.name}: cannot evaluate state at {what}: {exc}") from exc

    def state_pq(self, p: float, q: float) -> State:
        """Saturated/two-phase state at pressure ``p`` [Pa] and quality ``q`` [-]."""
        st = self._update(CoolProp.PQ_INPUTS, p, q, f"p={p:.6g} Pa, q={q:g}")
        return State(st.T, float(p), st.h, st.s, st.rho, float(q))

    def state_tq(self, T: float, q: float) -> State:
        """Saturated/two-phase state at temperature ``T`` [K] and quality ``q`` [-]."""
        st = self._update(CoolProp.QT_INPUTS, q, T, f"T={T:.6g} K, q={q:g}")
        return State(float(T), st.p, st.h, st.s, st.rho, float(q))

    def state_pT(self, p: float, T: float) -> State:
        """Single-phase state at pressure ``p`` [Pa] and temperature ``T`` [K]."""
        st = self._update(CoolProp.PT_INPUTS, p, T, f"p={p:.6g} Pa, T={T:.6g} K")
        return State(float(T), float(p), st.h, st.s, st.rho, st.quality)

    def state_ph(self, p: float, h: float) -> State:
        """State at pressure ``p`` [Pa] and specific enthalpy ``h`` [J/kg]."""
        st = self._update(CoolProp.HmassP_INPUTS, h, p, f"p={p:.6g} Pa, h={h:.6g} J/kg")
        return State(st.T, float(p), float(h), st.s, st.rho, st.quality)

    def state_ps(self, p: float, s: float) -> State:
        """State at pressure ``p`` [Pa] and specific entropy ``s`` [J/(kg K)]."""
        st = self._update(CoolProp.PSmass_INPUTS, p, s, f"p={p:.6g} Pa, s={s:.6g} J/kg/K")
        return State(st.T, float(p), st.h, float(s), st.rho, st.quality)

    # ------------------------------------------------------------------
    # saturation helpers
    # ------------------------------------------------------------------
    def p_sat(self, T: float) -> float:
        """Saturation (bubble-point) pressure [Pa] at temperature ``T`` [K]."""
        if not (self.T_triple <= T < self.T_crit):
            raise FluidError(
                f"{self.name}: T={T:.2f} K is outside the saturation range "
                f"[{self.T_triple:.2f}, {self.T_crit:.2f}) K"
            )
        return self.state_tq(T, 0.0).p

    def T_sat(self, p: float) -> float:
        """Saturation (bubble-point) temperature [K] at pressure ``p`` [Pa]."""
        if not (0.0 < p < self.p_crit):
            raise FluidError(
                f"{self.name}: p={p:.6g} Pa is outside the subcritical range (0, {self.p_crit:.6g}) Pa"
            )
        return self.state_pq(p, 0.0).T


@lru_cache(maxsize=64)
def get_fluid(name: str) -> Fluid:
    """Return a cached :class:`Fluid` instance for ``name``.

    Raises
    ------
    FluidError
        If CoolProp does not know the fluid.
    """
    return Fluid(name)
