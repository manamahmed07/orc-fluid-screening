"""Conversions from US customary units to SI.

Provided for entering plant data that is published in degF, psia, lbm/s and
US gallons per minute.  All factors are exact by definition.
"""

from __future__ import annotations

__all__ = [
    "PSI",
    "LBM",
    "US_GALLON",
    "degF_to_K",
    "K_to_degF",
    "psia_to_Pa",
    "lbm_per_s_to_kg_per_s",
    "gpm_to_m3_per_s",
]

PSI = 6894.757293168361      #: Pa per psi (lbf/in^2)
LBM = 0.45359237             #: kg per pound-mass
US_GALLON = 3.785411784e-3   #: m^3 per US liquid gallon


def degF_to_K(t_f: float) -> float:
    """Temperature in degF -> K: ``T = (t_F - 32) / 1.8 + 273.15``."""
    return (t_f - 32.0) / 1.8 + 273.15


def K_to_degF(T: float) -> float:
    """Temperature in K -> degF: ``t_F = (T - 273.15) * 1.8 + 32``."""
    return (T - 273.15) * 1.8 + 32.0


def psia_to_Pa(p_psia: float) -> float:
    """Absolute pressure in psia -> Pa."""
    return p_psia * PSI


def lbm_per_s_to_kg_per_s(m: float) -> float:
    """Mass flow in lbm/s -> kg/s."""
    return m * LBM


def gpm_to_m3_per_s(v_gpm: float) -> float:
    """Volume flow in US gallons per minute -> m^3/s."""
    return v_gpm * US_GALLON / 60.0
