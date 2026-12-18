import csv
import json

import pytest

from enerfl.analysis import dashboard as dash
from enerfl.analysis.cli import main
from enerfl.energy import Domain, Method
from enerfl.energy.accumulator import SourceEnergy
from enerfl.energy.writer import TimeSeriesWriter
from enerfl.server import Profiler

SECOND = 1_000_000_000
_ROWS = [(0, 0.0, 0.0, 0.0), (2 * SECOND, 120.0, 300.0, 440.0), (3 * SECOND, 140.0, 330.0, 500.0)]


def make_run(tmp_path, *, metrics=True):
    run = tmp_path / "run"
    run.mkdir()
    writer = TimeSeriesWriter(str(run / "nid0.csv"), flush_interval_s=3600.0)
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
    (run / "nid0.meta.json").write_text(json.dumps({"host": "nid0"}))
    with open(run / "nid0.events.csv", "w", newline="") as handle:
        events = csv.writer(handle)
        events.writerow(["timestamp_ns", "phase"])
        events.writerow([0, "fit"])
        events.writerow([2 * SECOND, "wait"])
    if metrics:
        profiler = Profiler(enabled=True)
        profiler.set_round(1)
        profiler.record(
            "communication_train",
            {"configure_train_time": 2.0, "send_receive_train_time": 5.0},
        )
        profiler.record_global("total_bytes_sent", 3000)
        profiler.record_global("total_bytes_received", 1500)
        profiler.record_global("total_bytes", 4500)
        profiler.to_csv(str(run / "metrics_FedAvg_6987.csv"))
    return run


def make_nested_run(tmp_path):
    run = tmp_path / "run_6987"
    energy = run / "energy"
    energy.mkdir(parents=True)
    writer = TimeSeriesWriter(str(energy / "nid0.csv"), flush_interval_s=3600.0)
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
    (energy / "nid0.meta.json").write_text(json.dumps({"host": "nid0"}))
    with open(energy / "nid0.events.csv", "w", newline="") as handle:
        events = csv.writer(handle)
        events.writerow(["timestamp_ns", "phase"])
        events.writerow([0, "fit"])
        events.writerow([2 * SECOND, "wait"])
    profiler = Profiler(enabled=True)
    profiler.set_round(1)
    profiler.record(
        "communication_train",
        {"configure_train_time": 2.0, "send_receive_train_time": 5.0},
    )
    profiler.record_global("total_bytes_sent", 3000)
    profiler.record_global("total_bytes_received", 1500)
    profiler.record_global("total_bytes", 4500)
    profiler.to_csv(str(run / "metrics_FedAvg_6987.csv"))
    (run / "metrics_FedAvg_6987.meta.json").write_text(json.dumps({"run_id": "6987"}))
    return run


def test_builds_from_the_run_root_with_nested_energy_and_metrics(tmp_path):
    run = make_nested_run(tmp_path)
    out = tmp_path / "dashboard.html"
    code = main([str(run), "-o", str(out), "--region", "USA-TVA"])
    assert code == 0
    assert out.read_text(encoding="utf-8").count('class="panel"') == 6


def test_builds_a_dashboard_from_a_run_directory(tmp_path):
    run = make_run(tmp_path)
    out = tmp_path / "dashboard.html"
    code = main([str(run), "-o", str(out)])
    assert code == 0
    assert out.read_text(encoding="utf-8").count('class="panel"') == 5


def test_run_dir_defaults_to_the_current_directory(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    monkeypatch.chdir(run)
    code = main([])
    assert code == 0
    assert (run / "dashboard.html").exists()


def test_output_defaults_into_the_run_directory(tmp_path):
    run = make_run(tmp_path)
    code = main([str(run)])
    assert code == 0
    assert (run / "dashboard.html").exists()


def test_env_region_adds_the_carbon_panel(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    out = tmp_path / "dashboard.html"
    monkeypatch.setenv("ENERFL_CARBON_REGION", "USA-TVA")
    code = main([str(run), "-o", str(out)])
    assert code == 0
    assert out.read_text(encoding="utf-8").count('class="panel"') == 6


def test_env_carbon_intensity_adds_the_carbon_panel(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    out = tmp_path / "dashboard.html"
    monkeypatch.setenv("ENERFL_CARBON_INTENSITY", "350")
    code = main([str(run), "-o", str(out)])
    assert code == 0
    assert out.read_text(encoding="utf-8").count('class="panel"') == 6


def test_a_region_adds_the_carbon_panel(tmp_path):
    run = make_run(tmp_path)
    out = tmp_path / "dashboard.html"
    code = main([str(run), "-o", str(out), "--region", "USA-TVA"])
    assert code == 0
    assert out.read_text(encoding="utf-8").count('class="panel"') == 6


def test_an_explicit_carbon_intensity_adds_the_carbon_panel(tmp_path):
    run = make_run(tmp_path)
    out = tmp_path / "dashboard.html"
    code = main([str(run), "-o", str(out), "--carbon-intensity", "350"])
    assert code == 0
    assert out.read_text(encoding="utf-8").count('class="panel"') == 6


def test_without_a_metrics_csv_builds_only_the_energy_panels(tmp_path):
    run = make_run(tmp_path, metrics=False)
    out = tmp_path / "dashboard.html"
    code = main([str(run), "-o", str(out)])
    assert code == 0
    assert out.read_text(encoding="utf-8").count('class="panel"') == 3


def test_an_explicit_metrics_path_is_honoured(tmp_path):
    run = make_run(tmp_path, metrics=False)
    profiler = Profiler(enabled=True)
    profiler.set_round(1)
    profiler.record("communication_train", {"configure_train_time": 2.0})
    elsewhere = tmp_path / "server.csv"
    profiler.to_csv(str(elsewhere))

    out = tmp_path / "dashboard.html"
    code = main([str(run), "-o", str(out), "--metrics", str(elsewhere)])
    assert code == 0
    assert out.read_text(encoding="utf-8").count('class="panel"') == 4


def test_the_title_defaults_to_the_run_directory_name(tmp_path):
    run = make_run(tmp_path, metrics=False)
    out = tmp_path / "dashboard.html"
    main([str(run), "-o", str(out)])
    assert "<title>run</title>" in out.read_text(encoding="utf-8")


def test_a_missing_directory_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit):
        main([str(tmp_path / "nope"), "-o", str(tmp_path / "out.html")])


def test_missing_plotly_returns_one(tmp_path, monkeypatch):
    run = make_run(tmp_path, metrics=False)
    monkeypatch.setattr(dash, "go", None)
    code = main([str(run), "-o", str(tmp_path / "out.html")])
    assert code == 1
