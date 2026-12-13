import pytest

from enerfl.analysis import ServerMetrics, carbon_figure, write_dashboard
from enerfl.analysis import dashboard as dash
from enerfl.server import Profiler


def test_a_tile_per_present_metric():
    fig = carbon_figure({"energy_joules": 1_200_000.0, "emissions_kg": 0.0123})
    assert [tile.type for tile in fig.data] == ["indicator", "indicator"]
    assert [tile.value for tile in fig.data] == [1_200_000.0, 0.0123]
    assert [tile.title.text for tile in fig.data] == ["Energy", "Emissions"]
    assert [tile.number.suffix for tile in fig.data] == [" J", " kg CO2e"]


def test_a_missing_metric_is_skipped():
    fig = carbon_figure({"energy_joules": 1_200_000.0, "emissions_kg": None})
    assert len(fig.data) == 1
    assert fig.data[0].title.text == "Energy"


def test_both_missing_gives_no_tiles():
    fig = carbon_figure({"energy_joules": None, "emissions_kg": None})
    assert len(fig.data) == 0


def test_the_number_wears_the_text_ink_not_a_series_colour():
    light = carbon_figure({"energy_joules": 1.0})
    dark = carbon_figure({"energy_joules": 1.0}, dark=True)
    assert light.data[0].number.font.color == dash._INK["light"]
    assert dark.data[0].number.font.color == dash._INK["dark"]
    assert dark.layout.paper_bgcolor == dash._PLANE["dark"]


def test_reads_from_server_metrics(tmp_path):
    profiler = Profiler(enabled=True)
    profiler.set_round(1)
    profiler.record("communication_train", {"configure_train_time": 1.0})
    profiler.record_global("total_energy_joules", 1_200_000.0)
    profiler.record_global("total_emissions_kg", 0.0123)
    profiler.to_csv(str(tmp_path / "m.csv"))

    metrics = ServerMetrics.from_csv(str(tmp_path / "m.csv"))
    fig = carbon_figure(metrics.carbon())
    assert {tile.title.text: tile.value for tile in fig.data} == {
        "Energy": 1_200_000.0,
        "Emissions": 0.0123,
    }


def test_combines_in_a_dashboard(tmp_path):
    fig = carbon_figure({"energy_joules": 1.0, "emissions_kg": 2.0})
    out = tmp_path / "dashboard.html"
    write_dashboard([fig], str(out), plotlyjs=False)
    assert "plotly-graph-div" in out.read_text(encoding="utf-8")


def test_missing_plotly_raises(monkeypatch):
    monkeypatch.setattr(dash, "go", None)
    with pytest.raises(ImportError, match="enerfl\\[viz\\]"):
        carbon_figure({"energy_joules": 1.0})
