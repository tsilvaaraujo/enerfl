import pytest

from enerfl.analysis import EnergyTimeSeries, domain_energy_figure, write_dashboard
from enerfl.analysis import dashboard as dash
from enerfl.energy import Domain, Method
from enerfl.energy.accumulator import SourceEnergy
from enerfl.energy.writer import TimeSeriesWriter

SECOND = 1_000_000_000


def series(tmp_path, name, totals):
    path = tmp_path / f"{name}.csv"
    writer = TimeSeriesWriter(str(path), flush_interval_s=3600.0)
    writer.add(0, [SourceEnergy(d, dev, m, 0.0) for d, dev, m, _ in totals])
    writer.add(SECOND, [SourceEnergy(d, dev, m, v) for d, dev, m, v in totals])
    writer.flush()
    return EnergyTimeSeries.from_csv(str(path))


def _idx(domain):
    return dash._DOMAIN_ORDER.index(domain)


def test_stacks_component_domains_per_client(tmp_path):
    clients = {
        "client0": series(
            tmp_path,
            "client0",
            [
                (Domain.CPU, "cpu0", Method.COUNTER, 600.0),
                (Domain.DRAM, "dram0", Method.COUNTER, 100.0),
                (Domain.GPU, "gpu0", Method.POWER, 300.0),
            ],
        ),
        "client1": series(
            tmp_path,
            "client1",
            [
                (Domain.CPU, "cpu0", Method.COUNTER, 500.0),
                (Domain.DRAM, "dram0", Method.COUNTER, 90.0),
                (Domain.GPU, "gpu0", Method.POWER, 400.0),
            ],
        ),
    }
    fig = domain_energy_figure(clients)
    assert [t.name for t in fig.data] == ["cpu", "dram", "gpu"]
    cpu = next(t for t in fig.data if t.name == "cpu")
    assert list(cpu.x) == ["client0", "client1"]
    assert list(cpu.y) == [600.0, 500.0]
    assert fig.layout.barmode == "stack"


def test_node_is_excluded_to_avoid_double_counting(tmp_path):
    clients = {
        "client0": series(
            tmp_path,
            "client0",
            [
                (Domain.CPU, "cpu0", Method.COUNTER, 600.0),
                (Domain.NODE, "node", Method.COUNTER, 1000.0),
            ],
        )
    }
    fig = domain_energy_figure(clients)
    assert [t.name for t in fig.data] == ["cpu"]


def test_node_only_cluster_can_opt_into_the_node_domain(tmp_path):
    clients = {
        "client0": series(
            tmp_path,
            "client0",
            [(Domain.NODE, "node", Method.COUNTER, 1000.0)],
        )
    }
    fig = domain_energy_figure(clients, domains=(Domain.NODE,))
    assert [t.name for t in fig.data] == ["node"]
    assert list(fig.data[0].y) == [1000.0]


def test_domain_colour_matches_the_fixed_order(tmp_path):
    clients = {
        "client0": series(
            tmp_path,
            "client0",
            [
                (Domain.CPU, "cpu0", Method.COUNTER, 1.0),
                (Domain.GPU, "gpu0", Method.POWER, 1.0),
            ],
        )
    }
    fig = domain_energy_figure(clients)
    colours = {t.name: t.marker.color for t in fig.data}
    assert colours["cpu"] == dash._LIGHT[_idx(Domain.CPU)]
    assert colours["gpu"] == dash._LIGHT[_idx(Domain.GPU)]


def test_absent_domain_for_a_client_is_zero(tmp_path):
    clients = {
        "client0": series(
            tmp_path,
            "client0",
            [
                (Domain.CPU, "cpu0", Method.COUNTER, 100.0),
                (Domain.GPU, "gpu0", Method.POWER, 300.0),
            ],
        ),
        "client1": series(
            tmp_path,
            "client1",
            [(Domain.CPU, "cpu0", Method.COUNTER, 120.0)],
        ),
    }
    fig = domain_energy_figure(clients)
    gpu = next(t for t in fig.data if t.name == "gpu")
    assert list(gpu.y) == [300.0, 0.0]


def test_dark_mode_uses_the_dark_palette(tmp_path):
    clients = {
        "client0": series(
            tmp_path, "client0", [(Domain.CPU, "cpu0", Method.COUNTER, 1.0)]
        )
    }
    fig = domain_energy_figure(clients, dark=True)
    assert fig.data[0].marker.color == dash._DARK[_idx(Domain.CPU)]
    assert fig.layout.plot_bgcolor == dash._SURFACE["dark"]


def test_combines_with_other_panels(tmp_path):
    clients = {
        "client0": series(
            tmp_path, "client0", [(Domain.CPU, "cpu0", Method.COUNTER, 1.0)]
        )
    }
    fig = domain_energy_figure(clients)
    out = tmp_path / "dashboard.html"
    write_dashboard([fig], str(out), plotlyjs=False)
    assert "plotly-graph-div" in out.read_text(encoding="utf-8")


def test_missing_plotly_raises(monkeypatch, tmp_path):
    clients = {
        "client0": series(
            tmp_path, "client0", [(Domain.CPU, "cpu0", Method.COUNTER, 1.0)]
        )
    }
    monkeypatch.setattr(dash, "go", None)
    with pytest.raises(ImportError, match="enerfl\\[viz\\]"):
        domain_energy_figure(clients)
