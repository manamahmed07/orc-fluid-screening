"""Screening table, CSV export and command-line interface."""

import csv

import pytest

from orcscreen import (
    CSV_COLUMNS,
    DEFAULT_CANDIDATES,
    CycleParameters,
    HeatSource,
    format_table,
    screen_fluids,
    write_csv,
)
from orcscreen.cli import main

HOT_WATER = HeatSource(m_dot=10.0, cp=4180.0, T_in=423.15)


@pytest.fixture(scope="module")
def default_screening():
    return screen_fluids(HOT_WATER, 303.15)


def test_default_list_is_screened_and_ranked(default_screening):
    res = default_screening
    assert len(DEFAULT_CANDIDATES) == 10
    assert {r.fluid for r in res.rows} == set(DEFAULT_CANDIDATES)
    assert res.skipped == []
    powers = [r.W_net for r in res.rows]
    assert powers == sorted(powers, reverse=True)
    assert [r.rank for r in res.rows] == list(range(1, 11))
    for rec in res.records():
        assert set(rec) == set(CSV_COLUMNS)
        assert rec["W_net_kW"] > 0.0
        assert 0.0 < rec["eta_thermal_pct"] < 100.0 * (1.0 - 303.15 / 423.15)
        assert 0.0 < rec["eta_second_law_pct"] < 100.0
        assert rec["T_source_out_C"] < 150.0
        assert rec["p_cond_bar"] < rec["p_evap_bar"]
        assert rec["reduced_p_evap"] <= 0.9 + 1e-9
        assert rec["turbine_volume_flow_ratio"] > 1.0
        assert rec["min_dT_evaporator_K"] == pytest.approx(10.0, abs=1e-6)


def test_flags_in_default_screening(default_screening):
    rec = {r["fluid"]: r for r in default_screening.records()}
    # condensing pressure at 30 C: toluene, cyclopentane and n-pentane are below 1 atm
    assert rec["Toluene"]["condenser_subatmospheric"]
    assert rec["Cyclopentane"]["condenser_subatmospheric"]
    assert rec["n-Pentane"]["condenser_subatmospheric"]
    assert not rec["R245fa"]["condenser_subatmospheric"]
    assert not rec["R134a"]["condenser_subatmospheric"]
    # R134a is a wet fluid: saturated-vapour expansion ends in the two-phase region
    assert rec["R134a"]["expansion"] == "wet"
    assert 0.0 < rec["R134a"]["turbine_exit_quality"] < 1.0
    # pentanes and toluene are dry fluids: superheated turbine exit
    for name in ("n-Pentane", "Isopentane", "Toluene", "R245fa"):
        assert rec[name]["expansion"] == "dry"
        assert rec[name]["turbine_exit_quality"] is None
        assert rec[name]["turbine_exit_superheat_K"] > 0.0
    # low-critical-temperature fluids hit the 0.9 p_crit limit on a 150 C source
    assert rec["R134a"]["p_evap_at_upper_bound"]
    assert not rec["R245fa"]["p_evap_at_upper_bound"]


def test_unknown_and_infeasible_fluids_are_skipped_with_reason():
    res = screen_fluids(HOT_WATER, 383.15, fluids=["R245fa", "NotAFluid", "R134a"])
    assert [r.fluid for r in res.rows] == ["R245fa"]
    skipped = dict(res.skipped)
    assert "not available in CoolProp" in skipped["NotAFluid"]
    assert "saturation range" in skipped["R134a"]       # T_cond 110 C > T_crit of R134a
    text = format_table(res)
    assert "Skipped:" in text and "NotAFluid" in text

    cold = screen_fluids(HeatSource(10.0, 4180.0, 313.15), 303.15, fluids=["R245fa"])
    assert cold.rows == [] and "source too cold" in cold.skipped[0][1]
    assert "(no feasible fluid)" in format_table(cold)


def test_table_and_csv_roundtrip(default_screening, tmp_path):
    text = format_table(default_screening)
    lines = text.splitlines()
    assert "W_net" in text and "eta_II" in text and "p_cond<1atm" in text
    for name in DEFAULT_CANDIDATES:
        assert any(name in line for line in lines)

    path = write_csv(default_screening, tmp_path / "sub" / "screen.csv")
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 10
    assert list(rows[0].keys()) == [*CSV_COLUMNS, "skip_reason"]
    for row, rec in zip(rows, default_screening.records()):
        assert row["fluid"] == rec["fluid"]
        assert float(row["W_net_kW"]) == pytest.approx(rec["W_net_kW"], rel=1e-12)
        assert float(row["p_evap_bar"]) == pytest.approx(rec["p_evap_bar"], rel=1e-12)


def test_screening_respects_cycle_parameters():
    better = screen_fluids(HOT_WATER, 303.15, fluids=["R245fa"],
                           params=CycleParameters(eta_turbine=0.9, eta_pump=0.8))
    base = screen_fluids(HOT_WATER, 303.15, fluids=["R245fa"])
    assert better.rows[0].W_net > base.rows[0].W_net


def test_cli_prints_table_and_writes_csv(tmp_path, capsys):
    out_csv = tmp_path / "cli.csv"
    code = main(["--source-temp", "150", "--source-flow", "10", "--source-cp", "4.18",
                 "--cond-temp", "30", "--fluids", "R245fa", "Isobutane", "Bogus",
                 "--csv", str(out_csv)])
    assert code == 0
    out = capsys.readouterr().out
    assert "R245fa" in out and "Isobutane" in out and "Bogus" in out and "Skipped:" in out
    with out_csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["fluid"] for r in rows] == ["Isobutane", "R245fa", "Bogus"]
    assert rows[2]["skip_reason"] != "" and rows[2]["rank"] == ""

    # API and CLI agree (CLI converts deg C and kJ/kg-K to SI)
    api = screen_fluids(HOT_WATER, 303.15, fluids=["R245fa"]).rows[0].W_net / 1e3
    cli_r245fa = next(r for r in rows if r["fluid"] == "R245fa")
    assert float(cli_r245fa["W_net_kW"]) == pytest.approx(api, rel=1e-9)


def test_cli_exit_codes(capsys):
    assert main(["--source-temp", "40", "--source-flow", "10", "--cond-temp", "30",
                 "--fluids", "R245fa"]) == 1                      # nothing feasible
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["--source-temp", "150", "--source-flow", "-1", "--cond-temp", "30"])
    with pytest.raises(SystemExit):
        main(["--source-flow", "10", "--cond-temp", "30"])        # missing required option
