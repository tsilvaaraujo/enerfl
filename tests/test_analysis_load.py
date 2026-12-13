import csv
import json

from enerfl.analysis import EnergyAnalysis, load_clients
from enerfl.energy import Domain, Method
from enerfl.energy.accumulator import SourceEnergy
from enerfl.energy.writer import TimeSeriesWriter

SECOND = 1_000_000_000


def write_host(directory, host, points, *, phases=None, meta=True):
    directory.mkdir(parents=True, exist_ok=True)
    writer = TimeSeriesWriter(str(directory / f"{host}.csv"), flush_interval_s=3600.0)
    for timestamp_ns, joules in points:
        writer.add(
            timestamp_ns, [SourceEnergy(Domain.NODE, "node", Method.COUNTER, joules)]
        )
    writer.flush()
    if meta:
        (directory / f"{host}.meta.json").write_text(json.dumps({"host": host}))
    if phases is not None:
        with open(directory / f"{host}.events.csv", "w", newline="") as handle:
            events = csv.writer(handle)
            events.writerow(["timestamp_ns", "phase"])
            for timestamp_ns, phase in phases:
                events.writerow([timestamp_ns, phase])


def test_loads_each_host_in_a_flat_directory(tmp_path):
    write_host(tmp_path, "nid0", [(0, 0.0), (SECOND, 100.0)])
    write_host(tmp_path, "nid1", [(0, 0.0), (SECOND, 150.0)])

    clients = load_clients(str(tmp_path))
    assert [client.host for client in clients] == ["nid0", "nid1"]
    assert Domain.NODE in clients[0].energy.domains()


def test_discovers_hosts_in_per_host_subdirectories(tmp_path):
    write_host(tmp_path / "nid0", "nid0", [(0, 0.0), (SECOND, 100.0)])
    write_host(tmp_path / "nid1", "nid1", [(0, 0.0), (SECOND, 150.0)])

    clients = load_clients(str(tmp_path))
    assert [client.host for client in clients] == ["nid0", "nid1"]


def test_host_without_an_events_file_has_no_phases(tmp_path):
    write_host(tmp_path, "nid0", [(0, 0.0), (SECOND, 100.0)])
    [client] = load_clients(str(tmp_path))
    assert client.phases is None


def test_events_file_is_read_as_the_phase_log(tmp_path):
    write_host(
        tmp_path,
        "nid0",
        [(0, 0.0), (SECOND, 100.0)],
        phases=[(0, "fit"), (SECOND, "wait")],
    )
    [client] = load_clients(str(tmp_path))
    assert client.phases is not None


def test_the_server_metrics_csv_is_not_taken_for_a_host(tmp_path):
    write_host(tmp_path, "nid0", [(0, 0.0), (SECOND, 100.0)])
    (tmp_path / "metrics_FedAvg_c64_6987.csv").write_text("round,total_energy_joules\n1,5\n")

    clients = load_clients(str(tmp_path))
    assert [client.host for client in clients] == ["nid0"]


def test_a_meta_without_its_series_is_skipped(tmp_path):
    write_host(tmp_path, "nid0", [(0, 0.0), (SECOND, 100.0)])
    (tmp_path / "nid9.meta.json").write_text(json.dumps({"host": "nid9"}))

    clients = load_clients(str(tmp_path))
    assert [client.host for client in clients] == ["nid0"]


def test_load_builds_the_energy_analysis_from_a_directory(tmp_path):
    write_host(
        tmp_path,
        "nid0",
        [(0, 0.0), (SECOND, 100.0)],
        phases=[(0, "fit")],
    )
    analysis = EnergyAnalysis.load(str(tmp_path), job_id="6987")
    assert analysis.domain_energy()["nid0"]["node"] == 100.0
    assert all(fact.run_id == "6987" for fact in analysis.facts())
