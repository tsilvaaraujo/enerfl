from enerfl.analysis import (
    ClientRun,
    EnergyAnalysis,
    EnergyTimeSeries,
    PhaseLog,
    emissions_kg,
)
from enerfl.energy import Domain, Method
from enerfl.energy.accumulator import SourceEnergy
from enerfl.energy.writer import TimeSeriesWriter

SECOND = 1_000_000_000


def node_series(tmp_path, name, points, domain=Domain.NODE, device="node"):
    path = tmp_path / f"{name}.csv"
    writer = TimeSeriesWriter(str(path), flush_interval_s=3600.0)
    for timestamp_ns, joules in points:
        writer.add(timestamp_ns, [SourceEnergy(domain, device, Method.COUNTER, joules)])
    writer.flush()
    return EnergyTimeSeries.from_csv(str(path))


def sample_clients(tmp_path):
    energy = node_series(
        tmp_path, "nid0", [(0, 0.0), (2 * SECOND, 200.0), (3 * SECOND, 230.0)]
    )
    phases = PhaseLog.from_pairs([(0, "fit"), (2 * SECOND, "wait")])
    return [ClientRun("nid0", energy, phases=phases, reference_joules=235.0)]


def test_from_clients_emits_phase_facts(tmp_path):
    summary = EnergyAnalysis.from_clients(sample_clients(tmp_path), job_id="6987")
    phases = summary.phase_energy()["nid0"]
    assert phases["fit"] == (200.0, 2.0)
    assert phases["wait"] == (30.0, 1.0)


def test_from_clients_emits_domain_facts(tmp_path):
    summary = EnergyAnalysis.from_clients(sample_clients(tmp_path), job_id="6987")
    assert summary.domain_energy()["nid0"]["node"] == 230.0


def test_from_clients_emits_closure_facts(tmp_path):
    summary = EnergyAnalysis.from_clients(sample_clients(tmp_path), job_id="6987")
    terms, closed = summary.closures()["nid0"]
    assert terms == {"node": 230.0, "reference": 235.0}
    assert closed is True


def test_from_clients_emits_emissions_when_intensity_given(tmp_path):
    summary = EnergyAnalysis.from_clients(
        sample_clients(tmp_path),
        job_id="6987",
        carbon_intensity_gco2_per_kwh=400.0,
    )
    assert summary.emissions()["nid0"] == emissions_kg(230.0, 400.0)


def test_from_clients_omits_emissions_without_intensity(tmp_path):
    summary = EnergyAnalysis.from_clients(sample_clients(tmp_path), job_id="6987")
    assert summary.emissions() == {}


def test_run_id_falls_back_from_job_id_to_algorithm(tmp_path):
    clients = sample_clients(tmp_path)
    by_job = EnergyAnalysis.from_clients(clients, job_id="6987")
    by_algorithm = EnergyAnalysis.from_clients(clients, algorithm="fedavg")
    default = EnergyAnalysis.from_clients(clients)
    assert all(fact.run_id == "6987" for fact in by_job.facts())
    assert all(fact.run_id == "fedavg" for fact in by_algorithm.facts())
    assert all(fact.run_id == "run" for fact in default.facts())


def test_csv_round_trip_preserves_the_queries(tmp_path):
    summary = EnergyAnalysis.from_clients(sample_clients(tmp_path), job_id="6987")
    path = tmp_path / "consolidated.csv"
    summary.write_csv(str(path))

    reloaded = EnergyAnalysis.read_csv(str(path))
    assert reloaded.phase_energy() == summary.phase_energy()
    assert reloaded.domain_energy() == summary.domain_energy()
    assert reloaded.closures() == summary.closures()


def test_csv_has_the_long_fact_schema(tmp_path):
    summary = EnergyAnalysis.from_clients(sample_clients(tmp_path), job_id="6987")
    path = tmp_path / "consolidated.csv"
    summary.write_csv(str(path))
    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert header == "run_id,host,kind,name,value"


def test_multiple_clients_are_kept_separate(tmp_path):
    a = ClientRun(
        "nid0",
        node_series(tmp_path, "nid0", [(0, 0.0), (SECOND, 100.0)]),
        phases=PhaseLog.from_pairs([(0, "fit")]),
    )
    b = ClientRun(
        "nid1",
        node_series(tmp_path, "nid1", [(0, 0.0), (SECOND, 150.0)]),
        phases=PhaseLog.from_pairs([(0, "fit")]),
    )
    summary = EnergyAnalysis.from_clients([a, b])
    phases = summary.phase_energy()
    assert phases["nid0"]["fit"][0] == 100.0
    assert phases["nid1"]["fit"][0] == 150.0
