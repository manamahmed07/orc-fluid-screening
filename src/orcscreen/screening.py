"""Working-fluid screening: optimise every candidate and rank by net power.

The screening table uses engineering units (deg C, bar, kW, %) for reading
convenience; the underlying :class:`orcscreen.system.ORCResult` objects stay
in SI.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cycle import CycleError, CycleParameters
from .fluids import DEFAULT_CANDIDATES, FluidError, get_fluid
from .optimize import OptimisationResult, optimise_evaporation_pressure
from .source import HeatSource
from .system import T0_DEFAULT

__all__ = [
    "ScreeningRow",
    "ScreeningResult",
    "screen_fluids",
    "format_table",
    "write_csv",
    "CSV_COLUMNS",
]

_K = 273.15

#: Column names of the CSV export (see :meth:`ScreeningRow.as_dict`).
CSV_COLUMNS: tuple[str, ...] = (
    "rank",
    "fluid",
    "W_net_kW",
    "eta_thermal_pct",
    "eta_second_law_pct",
    "eta_second_law_used_pct",
    "T_source_out_C",
    "Q_in_kW",
    "Q_cond_kW",
    "m_dot_wf_kg_s",
    "T_evap_C",
    "p_evap_bar",
    "p_cond_bar",
    "pressure_ratio",
    "reduced_p_evap",
    "turbine_volume_flow_ratio",
    "V_turbine_out_m3_s",
    "expansion",
    "turbine_exit_quality",
    "turbine_exit_superheat_K",
    "min_expansion_quality",
    "condenser_subatmospheric",
    "p_evap_at_upper_bound",
    "upper_bound_type",
    "pinch_location",
    "min_dT_evaporator_K",
    "limited_by",
)


@dataclass(frozen=True)
class ScreeningRow:
    """One ranked fluid of a screening.

    Attributes
    ----------
    rank : int
        1 = highest net power.
    fluid : str
        Fluid display name.
    opt : OptimisationResult
        Optimum operating point (SI units).
    """

    rank: int
    fluid: str
    opt: OptimisationResult

    @property
    def W_net(self) -> float:
        """Net power [W]."""
        return self.opt.result.W_net

    def as_dict(self) -> dict[str, Any]:
        """Flat record in engineering units (keys = :data:`CSV_COLUMNS`)."""
        r = self.opt.result
        c = r.cycle
        fl = get_fluid(self.fluid)
        return {
            "rank": self.rank,
            "fluid": self.fluid,
            "W_net_kW": r.W_net / 1e3,
            "eta_thermal_pct": 100.0 * r.eta_thermal,
            "eta_second_law_pct": 100.0 * r.eta_second_law,
            "eta_second_law_used_pct": 100.0 * r.eta_second_law_used,
            "T_source_out_C": r.T_source_out - _K,
            "Q_in_kW": r.Q_in / 1e3,
            "Q_cond_kW": r.Q_out / 1e3,
            "m_dot_wf_kg_s": r.m_dot_wf,
            "T_evap_C": c.T_evap - _K,
            "p_evap_bar": c.p_evap / 1e5,
            "p_cond_bar": c.p_cond / 1e5,
            "pressure_ratio": c.pressure_ratio,
            "reduced_p_evap": c.p_evap / fl.p_crit,
            "turbine_volume_flow_ratio": c.volume_flow_ratio,
            "V_turbine_out_m3_s": r.V_turbine_out,
            "expansion": c.expansion,
            "turbine_exit_quality": c.turbine_exit_quality,
            "turbine_exit_superheat_K": c.turbine_exit_superheat,
            "min_expansion_quality": c.min_expansion_quality,
            "condenser_subatmospheric": c.subatmospheric_condenser,
            "p_evap_at_upper_bound": self.opt.at_upper_bound,
            "upper_bound_type": self.opt.upper_bound_type,
            "pinch_location": r.coupling.pinch_location,
            "min_dT_evaporator_K": r.coupling.min_dT,
            "limited_by": r.coupling.limited_by,
        }


@dataclass(frozen=True)
class ScreeningResult:
    """Outcome of a screening run.

    Attributes
    ----------
    rows : list[ScreeningRow]
        Feasible fluids sorted by decreasing net power.
    skipped : list[tuple[str, str]]
        ``(fluid, reason)`` for every candidate that could not be evaluated.
    source : HeatSource
    T_cond : float
        Condensing temperature [K].
    pinch : float
        Evaporator pinch [K].
    T0 : float
        Dead-state temperature [K].
    params : CycleParameters
    """

    rows: list[ScreeningRow]
    skipped: list[tuple[str, str]]
    source: HeatSource
    T_cond: float
    pinch: float
    T0: float
    params: CycleParameters = field(default_factory=CycleParameters)

    def records(self) -> list[dict[str, Any]]:
        """List of flat records (one per ranked fluid)."""
        return [row.as_dict() for row in self.rows]


def screen_fluids(
    source: HeatSource,
    T_cond: float,
    *,
    fluids: Iterable[str] = DEFAULT_CANDIDATES,
    params: CycleParameters | None = None,
    pinch: float = 10.0,
    T0: float = T0_DEFAULT,
    n_grid: int = 25,
) -> ScreeningResult:
    """Optimise each candidate fluid for maximum net power and rank them.

    Parameters
    ----------
    source : HeatSource
        Heat source.
    T_cond : float
        Condensing temperature [K].
    fluids : iterable of str
        Candidate fluids (display names of :data:`orcscreen.DEFAULT_CANDIDATES`
        or any CoolProp pure-fluid name).
    params : CycleParameters, optional
        Component parameters applied to every fluid.
    pinch : float
        Minimum evaporator temperature difference [K].
    T0 : float
        Dead-state temperature [K].
    n_grid : int
        Coarse-grid size of the pressure optimiser.

    Returns
    -------
    ScreeningResult
        Fluids that are unknown to CoolProp or cannot operate at the given
        conditions are listed in ``skipped`` with the reason instead of
        raising.
    """
    prm = params if params is not None else CycleParameters()
    done: list[tuple[str, OptimisationResult]] = []
    skipped: list[tuple[str, str]] = []
    for name in fluids:
        try:
            fl = get_fluid(name)
        except FluidError as exc:
            skipped.append((name, str(exc)))
            continue
        try:
            opt = optimise_evaporation_pressure(
                fl, source, T_cond, params=prm, pinch=pinch, T0=T0, n_grid=n_grid
            )
        except (CycleError, FluidError) as exc:
            skipped.append((name, str(exc)))
            continue
        done.append((name, opt))
    done.sort(key=lambda item: item[1].result.W_net, reverse=True)
    rows = [ScreeningRow(rank=i + 1, fluid=name, opt=opt) for i, (name, opt) in enumerate(done)]
    return ScreeningResult(rows=rows, skipped=skipped, source=source, T_cond=T_cond,
                           pinch=pinch, T0=T0, params=prm)


def _exit_text(rec: dict[str, Any]) -> str:
    if rec["expansion"] == "wet":
        return f"wet x={rec['turbine_exit_quality']:.3f}"
    text = f"dry +{rec['turbine_exit_superheat_K']:.1f} K"
    if rec["expansion"] == "wet-intermediate":
        text += "*"
    return text


def _notes(rec: dict[str, Any]) -> str:
    notes: list[str] = []
    if rec["condenser_subatmospheric"]:
        notes.append("p_cond<1atm")
    if rec["p_evap_at_upper_bound"]:
        notes.append("p_evap=0.9pc" if rec["upper_bound_type"] == "0.9 p_crit" else "T_evap=T_src-pinch")
    if rec["limited_by"] != "pinch":
        notes.append("src-out limit")
    return ", ".join(notes) if notes else "-"


def format_table(result: ScreeningResult) -> str:
    """Render the ranked screening table as plain text.

    Columns: rank, fluid, net power [kW], thermal efficiency [%], second-law
    efficiency relative to the source exergy [%], source outlet temperature
    [deg C], evaporation temperature [deg C], evaporation and condensing
    pressure [bar], turbine volume-flow ratio [-], turbine exit condition
    (``wet x=...`` quality or ``dry +... K`` superheat; a trailing ``*`` marks
    a dry outlet whose expansion line crosses the two-phase region),
    working-fluid mass flow [kg/s] and notes.
    """
    s = result.source
    prm = result.params
    lines = [
        "ORC working-fluid screening (subcritical, maximum net power)",
        f"Source: {s.T_in - _K:.1f} C, {s.m_dot:g} kg/s, cp {s.cp / 1e3:g} kJ/kg-K"
        + (f", min outlet {s.T_out_min - _K:.1f} C" if s.T_out_min is not None else "")
        + f" | exergy {s.exergy_rate(result.T0) / 1e3:.1f} kW at T0 = {result.T0 - _K:.1f} C",
        f"Cycle: T_cond {result.T_cond - _K:.1f} C, pinch {result.pinch:g} K, "
        f"superheat {prm.superheat:g} K, eta_turbine {prm.eta_turbine:g}, "
        f"eta_pump {prm.eta_pump:g}, recuperator eff. {prm.recuperator_effectiveness:g}",
        "",
    ]
    header = (
        f"{'#':>2} {'Fluid':<13}{'W_net':>8}{'eta_th':>8}{'eta_II':>8}{'T_s,out':>9}"
        f"{'T_evap':>8}{'p_evap':>8}{'p_cond':>8}{'VFR':>7}  {'Turbine exit':<15}{'m_wf':>7}  Notes"
    )
    units = (
        f"{'':>2} {'':<13}{'kW':>8}{'%':>8}{'%':>8}{'C':>9}"
        f"{'C':>8}{'bar':>8}{'bar':>8}{'-':>7}  {'':<15}{'kg/s':>7}"
    )
    lines += [header, units, "-" * len(header)]
    for rec in result.records():
        lines.append(
            f"{rec['rank']:>2} {rec['fluid']:<13}{rec['W_net_kW']:>8.1f}"
            f"{rec['eta_thermal_pct']:>8.2f}{rec['eta_second_law_pct']:>8.1f}"
            f"{rec['T_source_out_C']:>9.1f}{rec['T_evap_C']:>8.1f}"
            f"{rec['p_evap_bar']:>8.2f}{rec['p_cond_bar']:>8.3f}"
            f"{rec['turbine_volume_flow_ratio']:>7.1f}  {_exit_text(rec):<15}"
            f"{rec['m_dot_wf_kg_s']:>7.2f}  {_notes(rec)}"
        )
    if not result.rows:
        lines.append("(no feasible fluid)")
    if any(row.opt.result.cycle.expansion == "wet-intermediate" for row in result.rows):
        lines.append("* dry at the turbine outlet, but the expansion line crosses the two-phase region")
    if result.skipped:
        lines.append("")
        lines.append("Skipped:")
        for name, reason in result.skipped:
            lines.append(f"  {name}: {reason}")
    return "\n".join(lines)


def write_csv(result: ScreeningResult, path: str | Path,
              columns: Sequence[str] = CSV_COLUMNS) -> Path:
    """Write the ranked table to a CSV file (engineering units, full precision).

    Skipped fluids are appended as rows with ``rank`` empty and the reason in
    an extra ``skip_reason`` column.

    Returns
    -------
    pathlib.Path
        The path written.
    """
    path = Path(path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [*columns, "skip_reason"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for rec in result.records():
            row = {k: ("" if v is None else v) for k, v in rec.items()}
            row["skip_reason"] = ""
            writer.writerow(row)
        for name, reason in result.skipped:
            writer.writerow({"fluid": name, "skip_reason": reason})
    return path
