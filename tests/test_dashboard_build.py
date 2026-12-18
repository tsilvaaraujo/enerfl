import csv
import json

import pytest

from enerfl.analysis import (
    ClientRun,
    EnergyAnalysis,
    EnergyTimeSeries,
    PhaseLog,
    ServerMetrics,
    build_dashboard,
)
from enerfl.analysis import dashboard as dash
from enerfl.energy import Domain, Method
from enerfl.energy.accumulator import SourceEnergy
from enerfl.energy.writer import TimeSeriesWriter
from enerfl.server import Profiler

SECOND = 1_000_000_000
_ROWS = [(0, 0.0, 0.0, 0.0), (2 * SECOND, 120.0, 300.0, 440.0), (3 * SECOND, 140.0, 330.0, 500.0)]


def write_series(path):
    writer = TimeSeriesWriter(str(path), flush_interval_s=3600.0)
    for timestamp_ns, cpu, gpu, node in _ROWS:
        writer.add(
            timestamp_ns,
            [
                SourceEnergy(Domain.CPU, "cpu0", Method.COUNTER, cpu),
                SourceEnergy(Domain.GPU, "gpu0", Method.POWER, gpu),
                SourceEnergy(Domain.NODE, "node", Method.COUNTER, node),
            ],
        )
    writer.flush()


def analysis(tmp_path, *, carbon_intensity=None):
    write_series(tmp_path / "nid0.csv")
    energy = EnergyTimeSeries.from_csv(str(tmp_path / "nid0.csv"))
    phases = PhaseLog.from_pairs([(0, "fit"), (2 * SECOND, "wait")])
    client = ClientRun("nid0", energy, phases=phases, reference_joules=500.0)
    return EnergyAnalysis.from_clients(
        [client], job_id="6987", carbon_intensity_gco2_per_kwh=carbon_intensity
    )


def test_builds_a_page_with_the_three_summary_panels(tmp_path):
    out = tmp_path / "dashboard.html"
    build_dashboard(analysis(tmp_path), str(out), plotlyjs=False)
    text = out.read_text(encoding="utf-8")
    assert text.count('class="panel"') == 3
    assert "plotly-graph-div" in text


def test_titles_the_page(tmp_path):
    out = tmp_path / "dashboard.html"
    build_dashboard(analysis(tmp_path), str(out), title="Run 6987", plotlyjs=False)
    assert "<title>Run 6987</title>" in out.read_text(encoding="utf-8")


def test_builds_from_a_loaded_run_directory(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    write_series(run / "nid0.csv")
    (run / "nid0.meta.json").write_text(json.dumps({"host": "nid0"}))
    with open(run / "nid0.events.csv", "w", newline="") as handle:
        events = csv.writer(handle)
        events.writerow(["timestamp_ns", "phase"])
        events.writerow([0, "fit"])
        events.writerow([2 * SECOND, "wait"])

    out = tmp_path / "dashboard.html"
    build_dashboard(EnergyAnalysis.load(str(run)), str(out), plotlyjs=False)
    assert out.read_text(encoding="utf-8").count('class="panel"') == 3


def server_metrics(tmp_path, *, communication=True):
    profiler = Profiler(enabled=True)
    profiler.set_round(1)
    profiler.record(
        "communication_train",
        {"configure_train_time": 2.0, "send_receive_train_time": 5.0},
    )
    if communication:
        profiler.record_global("total_bytes_sent", 3000)
        profiler.record_global("total_bytes_received", 1500)
        profiler.record_global("total_bytes", 4500)
    profiler.to_csv(str(tmp_path / "m.csv"))
    return ServerMetrics.from_csv(str(tmp_path / "m.csv"))


def test_server_panels_are_added_when_a_server_is_given(tmp_path):
    out = tmp_path / "dashboard.html"
    build_dashboard(
        analysis(tmp_path),
        str(out),
        server=server_metrics(tmp_path),
        plotlyjs=False,
    )
    assert out.read_text(encoding="utf-8").count('class="panel"') == 5


def test_server_without_communication_adds_only_the_stage_panel(tmp_path):
    out = tmp_path / "dashboard.html"
    build_dashboard(
        analysis(tmp_path),
        str(out),
        server=server_metrics(tmp_path, communication=False),
        plotlyjs=False,
    )
    assert out.read_text(encoding="utf-8").count('class="panel"') == 4


def test_the_carbon_panel_comes_from_analysis_emissions(tmp_path):
    out = tmp_path / "dashboard.html"
    build_dashboard(
        analysis(tmp_path, carbon_intensity=400.0),
        str(out),
        server=server_metrics(tmp_path),
        plotlyjs=False,
    )
    assert out.read_text(encoding="utf-8").count('class="panel"') == 6


def test_the_carbon_panel_needs_no_server(tmp_path):
    out = tmp_path / "dashboard.html"
    build_dashboard(
        analysis(tmp_path, carbon_intensity=400.0), str(out), plotlyjs=False
    )
    assert out.read_text(encoding="utf-8").count('class="panel"') == 4


def test_missing_plotly_raises(tmp_path, monkeypatch):
    built = analysis(tmp_path)
    monkeypatch.setattr(dash, "go", None)
    with pytest.raises(ImportError, match="enerfl\\[viz\\]"):
        build_dashboard(built, str(tmp_path / "x.html"))
