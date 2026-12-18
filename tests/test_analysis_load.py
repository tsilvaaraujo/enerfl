import csv
import json

from enerfl.analysis import EnergyAnalysis, load_clients
from enerfl.energy import Domain, Method
from enerfl.energy.accumulator import SourceEnergy
from enerfl.energy.writer import TimeSeriesWriter

SECOND = 1_000_000_000


def write_host(
    directory, host, points, *, phases=None, meta=True, reference=None, self_cost=None
):
    directory.mkdir(parents=True, exist_ok=True)
    writer = TimeSeriesWriter(str(directory / f"{host}.csv"), flush_interval_s=3600.0)
    for timestamp_ns, joules in points:
        writer.add(
            timestamp_ns, [SourceEnergy(Domain.NODE, "node", Method.COUNTER, joules)]
        )
    writer.flush()
    if meta:
        payload = {"host": host}
        if reference is not None:
            payload["reference_joules"] = reference
        if self_cost is not None:
            payload["self_cost"] = self_cost
        (directory / f"{host}.meta.json").write_text(json.dumps(payload))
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
    (tmp_path / "metrics_FedAvg_c64_6987.meta.json").write_text(
        json.dumps({"run_id": "6987"})
    )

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


def test_a_reference_in_the_meta_is_read_into_the_client(tmp_path):
    write_host(tmp_path, "nid0", [(0, 0.0), (SECOND, 100.0)], reference=250.0)
    [client] = load_clients(str(tmp_path))
    assert client.reference_joules == 250.0


def test_a_reference_becomes_the_closure_reference_term(tmp_path):
    write_host(tmp_path, "nid0", [(0, 0.0), (SECOND, 100.0)], reference=100.0)
    terms, closed = EnergyAnalysis.load(str(tmp_path)).closures()["nid0"]
    assert terms["reference"] == 100.0
    assert terms["node"] == 100.0
    assert closed is True


def test_without_a_reference_the_closure_has_no_reference_term(tmp_path):
    write_host(tmp_path, "nid0", [(0, 0.0), (SECOND, 100.0)])
    terms, _closed = EnergyAnalysis.load(str(tmp_path)).closures()["nid0"]
    assert "reference" not in terms


def test_a_non_numeric_reference_is_ignored(tmp_path):
    write_host(tmp_path, "nid0", [(0, 0.0), (SECOND, 100.0)], reference="oops")
    [client] = load_clients(str(tmp_path))
    assert client.reference_joules is None


def test_self_cost_is_read_from_the_meta(tmp_path):
    self_cost = {
        "cpu_seconds": 1.2,
        "guarded_seconds": 0.5,
        "intrusion_fraction": 0.05,
        "setup_seconds": 0.1,
        "guarded_sites": {"energy.setup": 0.1, "energy.sample.node": 0.4},
    }
    write_host(
        tmp_path, "nid0", [(0, 0.0), (SECOND, 100.0)], self_cost=self_cost
    )
    analysis = EnergyAnalysis.load(str(tmp_path))
    assert analysis.self_cost()["nid0"] == {
        "cpu_seconds": 1.2,
        "guarded_seconds": 0.5,
        "intrusion_fraction": 0.05,
        "setup_seconds": 0.1,
    }
    assert analysis.self_cost_sites()["nid0"] == {
        "energy.setup": 0.1,
        "energy.sample.node": 0.4,
    }


def test_a_meta_without_self_cost_yields_no_self_cost_facts(tmp_path):
    write_host(tmp_path, "nid0", [(0, 0.0), (SECOND, 100.0)])
    analysis = EnergyAnalysis.load(str(tmp_path))
    assert analysis.self_cost() == {}
    assert analysis.self_cost_sites() == {}
