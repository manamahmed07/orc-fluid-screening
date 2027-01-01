"""Command-line interface: ``orc-screen``.

The CLI takes engineering units (deg C, kg/s, kJ/(kg K), K differences) and
converts them to SI for the library.

Example::

    orc-screen --source-temp 150 --source-flow 10 --source-cp 4.18 --cond-temp 30
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import __version__
from .cycle import CycleParameters
from .fluids import DEFAULT_CANDIDATES
from .screening import format_table, screen_fluids, write_csv
from .source import HeatSource

_K = 273.15


def build_parser() -> argparse.ArgumentParser:
    """Argument parser of the ``orc-screen`` command."""
    p = argparse.ArgumentParser(
        prog="orc-screen",
        description="Screen working fluids for a subcritical Organic Rankine Cycle on a "
        "sensible heat source. For every fluid the evaporation pressure is "
        "optimised for maximum net power subject to an evaporator pinch constraint.",
    )
    p.add_argument("--source-temp", type=float, required=True,
                   help="heat-source inlet temperature [deg C]")
    p.add_argument("--source-flow", type=float, required=True,
                   help="heat-source mass flow rate [kg/s]")
    p.add_argument("--source-cp", type=float, default=4.18,
                   help="heat-source specific heat [kJ/(kg K)] (default 4.18, liquid water; "
                   "about 1.0-1.1 for exhaust gas)")
    p.add_argument("--source-min-out-temp", type=float, default=None,
                   help="lower limit on the source outlet temperature [deg C] (optional)")
    p.add_argument("--cond-temp", type=float, required=True,
                   help="condensing temperature [deg C]")
    p.add_argument("--pinch", type=float, default=10.0,
                   help="minimum evaporator temperature difference [K] (default 10)")
    p.add_argument("--superheat", type=float, default=0.0,
                   help="turbine-inlet superheat [K] (default 0, saturated vapour)")
    p.add_argument("--subcooling", type=float, default=0.0,
                   help="condenser-outlet subcooling [K] (default 0)")
    p.add_argument("--eta-turbine", type=float, default=0.80,
                   help="turbine isentropic efficiency [-] (default 0.80)")
    p.add_argument("--eta-pump", type=float, default=0.70,
                   help="pump isentropic efficiency [-] (default 0.70)")
    p.add_argument("--recuperator", type=float, default=0.0,
                   help="recuperator effectiveness [-], 0 = none (default 0)")
    p.add_argument("--dead-state-temp", type=float, default=25.0,
                   help="dead-state temperature T0 for the exergy analysis [deg C] (default 25)")
    p.add_argument("--fluids", nargs="+", default=list(DEFAULT_CANDIDATES), metavar="FLUID",
                   help="candidate fluids (CoolProp names); default: " + ", ".join(DEFAULT_CANDIDATES))
    p.add_argument("--csv", default=None, metavar="FILE",
                   help="also write the full result table to this CSV file")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``orc-screen``. Returns the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        source = HeatSource(
            m_dot=args.source_flow,
            cp=args.source_cp * 1e3,
            T_in=args.source_temp + _K,
            T_out_min=None if args.source_min_out_temp is None else args.source_min_out_temp + _K,
        )
        params = CycleParameters(
            eta_pump=args.eta_pump,
            eta_turbine=args.eta_turbine,
            superheat=args.superheat,
            recuperator_effectiveness=args.recuperator,
            subcooling=args.subcooling,
        )
        if args.pinch <= 0.0:
            raise ValueError("pinch must be positive (K)")
        if args.dead_state_temp >= args.source_temp:
            raise ValueError("dead-state temperature must be below the source temperature")
    except ValueError as exc:
        parser.error(str(exc))

    result = screen_fluids(
        source,
        args.cond_temp + _K,
        fluids=args.fluids,
        params=params,
        pinch=args.pinch,
        T0=args.dead_state_temp + _K,
    )
    print(format_table(result))
    if args.csv:
        path = write_csv(result, args.csv)
        print(f"\nCSV written to {path}")
    return 0 if result.rows else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
