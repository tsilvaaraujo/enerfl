import pytest

from enerfl.analysis import dashboard as dash
from enerfl.analysis import domain_energy_figure, write_dashboard


def _idx(name):
    return dash._DOMAIN_VALUES.index(name)


def test_stacks_component_domains_per_client():
    totals = {
        "client0": {"cpu": 600.0, "dram": 100.0, "gpu": 300.0},
        "client1": {"cpu": 500.0, "dram": 90.0, "gpu": 400.0},
    }
    fig = domain_energy_figure(totals)
    assert [t.name for t in fig.data] == ["cpu", "dram", "gpu"]
    cpu = next(t for t in fig.data if t.name == "cpu")
    assert list(cpu.x) == ["client0", "client1"]
    assert list(cpu.y) == [600.0, 500.0]
    assert fig.layout.barmode == "stack"


def test_node_is_excluded_to_avoid_double_counting():
    totals = {"client0": {"cpu": 600.0, "node": 1000.0}}
    fig = domain_energy_figure(totals)
    assert [t.name for t in fig.data] == ["cpu"]


def test_node_only_cluster_can_opt_into_the_node_domain():
    totals = {"client0": {"node": 1000.0}}
    fig = domain_energy_figure(totals, domains=("node",))
    assert [t.name for t in fig.data] == ["node"]
    assert list(fig.data[0].y) == [1000.0]


def test_domain_colour_matches_the_fixed_order():
    totals = {"client0": {"cpu": 1.0, "gpu": 1.0}}
    fig = domain_energy_figure(totals)
    colours = {t.name: t.marker.color for t in fig.data}
    assert colours["cpu"] == dash._LIGHT[_idx("cpu")]
    assert colours["gpu"] == dash._LIGHT[_idx("gpu")]


def test_absent_domain_for_a_client_is_zero():
    totals = {
        "client0": {"cpu": 100.0, "gpu": 300.0},
        "client1": {"cpu": 120.0},
    }
    fig = domain_energy_figure(totals)
    gpu = next(t for t in fig.data if t.name == "gpu")
    assert list(gpu.y) == [300.0, 0.0]


def test_dark_mode_uses_the_dark_palette():
    totals = {"client0": {"cpu": 1.0}}
    fig = domain_energy_figure(totals, dark=True)
    assert fig.data[0].marker.color == dash._DARK[_idx("cpu")]
    assert fig.layout.plot_bgcolor == dash._SURFACE["dark"]


def test_combines_with_other_panels(tmp_path):
    totals = {"client0": {"cpu": 1.0}}
    fig = domain_energy_figure(totals)
    out = tmp_path / "dashboard.html"
    write_dashboard([fig], str(out), plotlyjs=False)
    assert "plotly-graph-div" in out.read_text(encoding="utf-8")


def test_missing_plotly_raises(monkeypatch):
    monkeypatch.setattr(dash, "go", None)
    with pytest.raises(ImportError, match="enerfl\\[viz\\]"):
        domain_energy_figure({"client0": {"cpu": 1.0}})
