import pytest

from enerfl.analysis import (
    EnergyTimeSeries,
    power_over_time_figure,
    write_dashboard,
)
from enerfl.analysis import dashboard as dash
from enerfl.energy import Domain, Method
from enerfl.energy.accumulator import SourceEnergy
from enerfl.energy.writer import TimeSeriesWriter

SECOND = 1_000_000_000


def build(tmp_path, rows):
    path = tmp_path / "node.csv"
    writer = TimeSeriesWriter(str(path), flush_interval_s=3600.0)
    for wall_ns, energies in rows:
        writer.add(wall_ns, energies)
    writer.flush()
    return EnergyTimeSeries.from_csv(str(path))


def node(joules):
    return SourceEnergy(Domain.NODE, "node", Method.COUNTER, joules)


def gpu(joules):
    return SourceEnergy(Domain.GPU, "gpu0", Method.POWER, joules)


def test_one_line_per_domain_named_by_domain(tmp_path):
    ts = build(
        tmp_path,
        [
            (0, [node(0.0), gpu(0.0)]),
            (SECOND, [node(100.0), gpu(300.0)]),
            (2 * SECOND, [node(200.0), gpu(600.0)]),
        ],
    )
    fig = power_over_time_figure(ts)
    names = [trace.name for trace in fig.data]
    assert names == ["gpu", "node"]


def test_power_is_energy_over_interval_time(tmp_path):
    ts = build(
        tmp_path,
        [
            (0, [node(0.0)]),
            (SECOND, [node(100.0)]),
            (2 * SECOND, [node(400.0)]),
        ],
    )
    fig = power_over_time_figure(ts)
    (line,) = fig.data
    assert list(line.y) == [100.0, 300.0]


def test_x_axis_is_seconds_from_the_run_start(tmp_path):
    ts = build(
        tmp_path,
        [
            (3 * SECOND, [node(0.0)]),
            (4 * SECOND, [node(50.0)]),
            (5 * SECOND, [node(100.0)]),
        ],
    )
    fig = power_over_time_figure(ts)
    (line,) = fig.data
    assert list(line.x) == [0.5, 1.5]


def test_domain_colour_is_stable_regardless_of_which_domains_are_present(tmp_path):
    ts = build(
        tmp_path,
        [
            (0, [gpu(0.0), node(0.0)]),
            (SECOND, [gpu(300.0), node(600.0)]),
        ],
    )
    fig = power_over_time_figure(ts)
    colours = {trace.name: trace.line.color for trace in fig.data}
    assert colours["gpu"] == dash._LIGHT[_domain_index(Domain.GPU)]
    assert colours["node"] == dash._LIGHT[_domain_index(Domain.NODE)]


def _domain_index(domain):
    return dash._DOMAIN_ORDER.index(domain)


def test_a_single_sample_yields_an_empty_line(tmp_path):
    ts = build(tmp_path, [(SECOND, [node(10.0)])])
    fig = power_over_time_figure(ts)
    (line,) = fig.data
    assert list(line.x) == []
    assert list(line.y) == []


def test_dark_mode_uses_the_dark_palette(tmp_path):
    ts = build(tmp_path, [(0, [node(0.0)]), (SECOND, [node(100.0)])])
    fig = power_over_time_figure(ts, dark=True)
    assert fig.data[0].line.color == dash._DARK[_domain_index(Domain.NODE)]
    assert fig.layout.plot_bgcolor == dash._SURFACE["dark"]


def test_combines_with_other_panels_in_one_dashboard(tmp_path):
    ts = build(tmp_path, [(0, [node(0.0)]), (SECOND, [node(100.0)])])
    fig = power_over_time_figure(ts)
    out = tmp_path / "dashboard.html"
    write_dashboard([fig, fig], str(out), plotlyjs=False)
    assert out.read_text(encoding="utf-8").count("plotly-graph-div") == 2


def test_missing_plotly_raises(monkeypatch, tmp_path):
    ts = build(tmp_path, [(0, [node(0.0)]), (SECOND, [node(100.0)])])
    monkeypatch.setattr(dash, "go", None)
    with pytest.raises(ImportError, match="enerfl\\[viz\\]"):
        power_over_time_figure(ts)
