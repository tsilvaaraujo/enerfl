import pytest

from enerfl.analysis import (
    EnergyTimeSeries,
    check_closure,
    parse_sacct_energy,
    read_sacct_energy,
)
from enerfl.analysis import job as job_mod
from enerfl.energy import Domain, Method
from enerfl.energy.accumulator import SourceEnergy
from enerfl.energy.writer import TimeSeriesWriter

SECOND = 1_000_000_000


def test_parses_steps_and_sums_the_actual_steps():
    output = "1234|\n1234.batch|1500\n1234.extern|0\n1234.0|500000\n"
    result = parse_sacct_energy(output)
    assert result.by_step == {"1234.batch": 1500.0, "1234.extern": 0.0, "1234.0": 500000.0}
    assert result.total_joules == 501500.0


def test_bare_job_line_is_used_when_there_are_no_steps():
    result = parse_sacct_energy("1234|750000\n")
    assert result.total_joules == 750000.0


def test_empty_and_non_numeric_energy_fields_are_skipped():
    output = "1234|\n1234.batch|garbage\n1234.0|900\n"
    result = parse_sacct_energy(output)
    assert result.by_step == {"1234.0": 900.0}
    assert result.total_joules == 900.0


def test_step_lookup_returns_a_single_step_energy():
    result = parse_sacct_energy("1234.0|500000\n1234.1|250000\n")
    assert result.step("1234.0") == 500000.0
    assert result.step("missing") is None


def test_read_builds_the_sacct_command_and_parses_output():
    captured = {}

    def fake_run(args):
        captured["args"] = args
        return "77.0|1200\n"

    result = read_sacct_energy("77", run=fake_run)
    assert captured["args"] == [
        "sacct",
        "-j",
        "77",
        "-n",
        "-P",
        "--format=JobID,ConsumedEnergyRaw",
    ]
    assert result.total_joules == 1200.0


def test_job_id_falls_back_to_the_environment(monkeypatch):
    monkeypatch.setattr(job_mod, "scheduler_info", lambda: {"job_id": "4242"})
    captured = {}

    def fake_run(args):
        captured["args"] = args
        return "4242.0|300\n"

    read_sacct_energy(run=fake_run)
    assert "4242" in captured["args"]


def test_missing_job_id_raises(monkeypatch):
    monkeypatch.setattr(job_mod, "scheduler_info", lambda: None)
    with pytest.raises(ValueError):
        read_sacct_energy(run=lambda args: "")


def test_feeds_the_closure_reference(tmp_path):
    path = tmp_path / "node.csv"
    writer = TimeSeriesWriter(str(path), flush_interval_s=3600.0)
    writer.add(0, [SourceEnergy(Domain.NODE, "node", Method.COUNTER, 0.0)])
    writer.add(SECOND, [SourceEnergy(Domain.NODE, "node", Method.COUNTER, 1000.0)])
    writer.flush()
    ts = EnergyTimeSeries.from_csv(str(path))

    job = parse_sacct_energy("1234.0|1020\n")
    result = check_closure(ts, reference_joules=job.total_joules, tolerance=0.10)

    labels = {term.label: term.joules for term in result.terms}
    assert labels == {"node": 1000.0, "reference": 1020.0}
    assert result.closed
