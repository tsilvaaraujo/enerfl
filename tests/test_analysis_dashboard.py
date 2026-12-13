import pytest

from enerfl.analysis import dashboard as dash
from enerfl.analysis import phase_energy_figure, write_dashboard


def by_phase(phase_joules):
    return {name: (joules, 1.0) for name, joules in phase_joules}


def test_one_trace_per_phase_with_values_per_client():
    phase_energy = {
        "client0": by_phase([("fit", 200.0), ("wait", 30.0)]),
        "client1": by_phase([("fit", 180.0), ("wait", 50.0)]),
    }
    fig = phase_energy_figure(phase_energy)
    names = [trace.name for trace in fig.data]
    assert names == ["fit", "wait"]
    fit = next(t for t in fig.data if t.name == "fit")
    assert list(fit.x) == ["client0", "client1"]
    assert list(fit.y) == [200.0, 180.0]
    assert fig.layout.barmode == "stack"


def test_a_phase_absent_for_a_client_is_zero():
    phase_energy = {
        "client0": by_phase([("fit", 100.0), ("idle", 10.0)]),
        "client1": by_phase([("fit", 100.0)]),
    }
    fig = phase_energy_figure(phase_energy)
    idle = next(t for t in fig.data if t.name == "idle")
    assert list(idle.y) == [10.0, 0.0]


def test_phase_order_follows_first_appearance():
    phase_energy = {
        "client0": by_phase([("fit", 1.0), ("wait", 1.0)]),
        "client1": by_phase([("evaluate", 1.0), ("fit", 1.0)]),
    }
    fig = phase_energy_figure(phase_energy)
    assert [t.name for t in fig.data] == ["fit", "wait", "evaluate"]


def test_colors_are_assigned_in_fixed_palette_order():
    phase_energy = {"client0": by_phase([("fit", 1.0), ("wait", 1.0)])}
    fig = phase_energy_figure(phase_energy)
    assert fig.data[0].marker.color == dash._LIGHT[0]
    assert fig.data[1].marker.color == dash._LIGHT[1]


def test_dark_mode_uses_the_dark_palette_and_surface():
    phase_energy = {"client0": by_phase([("fit", 1.0)])}
    fig = phase_energy_figure(phase_energy, dark=True)
    assert fig.data[0].marker.color == dash._DARK[0]
    assert fig.layout.plot_bgcolor == dash._SURFACE["dark"]


def test_more_than_eight_phases_fold_into_other():
    pairs = [(f"p{i}", float(i + 1)) for i in range(10)]
    phase_energy = {"client0": by_phase(pairs)}
    fig = phase_energy_figure(phase_energy)
    names = [t.name for t in fig.data]
    assert len(names) == 8
    assert names[-1] == "other"
    other = fig.data[-1]
    assert other.y[0] == sum(value for _, value in pairs[7:])


def test_duration_rides_along_as_hover_customdata():
    phase_energy = {"client0": by_phase([("fit", 200.0)])}
    fig = phase_energy_figure(phase_energy)
    assert list(fig.data[0].customdata) == [1.0]


def test_write_dashboard_emits_an_html_file(tmp_path):
    phase_energy = {"client0": by_phase([("fit", 200.0), ("wait", 30.0)])}
    fig = phase_energy_figure(phase_energy)
    path = tmp_path / "dashboard.html"
    write_dashboard([fig], str(path), title="Run 7", plotlyjs=False)
    text = path.read_text(encoding="utf-8")
    assert "<title>Run 7</title>" in text
    assert "plotly-graph-div" in text


def test_missing_plotly_raises_a_helpful_error(monkeypatch):
    monkeypatch.setattr(dash, "go", None)
    with pytest.raises(ImportError, match="enerfl\\[viz\\]"):
        phase_energy_figure({"client0": by_phase([("fit", 1.0)])})
