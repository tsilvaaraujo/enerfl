from enerfl.analysis import (
    ClientRun,
    EnergyAnalysis,
    EnergyTimeSeries,
    PhaseLog,
    closure_figure,
    domain_energy_figure,
    phase_energy_figure,
    self_cost_figure,
)
from enerfl.energy import Domain, Method
from enerfl.energy.accumulator import SourceEnergy
from enerfl.energy.writer import TimeSeriesWriter

SECOND = 1_000_000_000


def node_series(tmp_path, name, points):
    path = tmp_path / f"{name}.csv"
    writer = TimeSeriesWriter(str(path), flush_interval_s=3600.0)
    for timestamp_ns, joules in points:
        writer.add(timestamp_ns, [SourceEnergy(Domain.NODE, "node", Method.COUNTER, joules)])
    writer.flush()
    return EnergyTimeSeries.from_csv(str(path))


def analysis(tmp_path):
    energy = node_series(
        tmp_path, "nid0", [(0, 0.0), (2 * SECOND, 200.0), (3 * SECOND, 230.0)]
    )
    phases = PhaseLog.from_pairs([(0, "fit"), (2 * SECOND, "wait")])
    client = ClientRun("nid0", energy, phases=phases, reference_joules=235.0)
    return EnergyAnalysis.from_clients([client], job_id="6987")


def test_phase_panel_reads_the_analysis(tmp_path):
    fig = phase_energy_figure(analysis(tmp_path).phase_energy())
    fit = next(t for t in fig.data if t.name == "fit")
    assert list(fit.y) == [200.0]


def test_domain_panel_reads_the_analysis(tmp_path):
    fig = domain_energy_figure(analysis(tmp_path).domain_energy(), domains=("node",))
    assert [t.name for t in fig.data] == ["node"]
    assert list(fig.data[0].y) == [230.0]


def test_closure_panel_reads_the_analysis(tmp_path):
    fig = closure_figure(analysis(tmp_path).closures())
    assert [t.name for t in fig.data] == ["node", "reference"]
    assert fig.layout.annotations[0].text == "✓"


def test_self_cost_panel_reads_the_analysis(tmp_path):
    energy = node_series(tmp_path, "nid0", [(0, 0.0), (2 * SECOND, 200.0)])
    self_cost = {
        "guarded_seconds": 0.5,
        "intrusion_fraction": 0.05,
        "guarded_sites": {"energy.setup": 0.1, "energy.sample.node": 0.4},
    }
    client = ClientRun("nid0", energy, self_cost=self_cost)
    built = EnergyAnalysis.from_clients([client], job_id="6987")
    fig = self_cost_figure(built.self_cost_sites())
    setup = next(t for t in fig.data if t.name == "energy.setup")
    assert list(setup.y) == [0.1]
