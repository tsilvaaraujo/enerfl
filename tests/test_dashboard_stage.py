import pytest

from enerfl.analysis import ServerMetrics, stage_time_figure, write_dashboard
from enerfl.analysis import dashboard as dash
from enerfl.server import Profiler


def test_one_bar_per_stage_with_seconds():
    fig = stage_time_figure(
        {"configure_train_time": 4.0, "send_receive_train_time": 9.0}
    )
    bar = fig.data[0]
    assert list(bar.x) == [4.0, 9.0]
    assert list(bar.y) == ["configure train", "send receive train"]
    assert bar.orientation == "h"


def test_labels_drop_the_time_suffix():
    fig = stage_time_figure({"server_evaluation_time": 1.0})
    assert list(fig.data[0].y) == ["server evaluation"]


def test_a_single_series_uses_one_colour():
    fig = stage_time_figure(
        {"configure_train_time": 1.0, "server_evaluation_time": 2.0}
    )
    assert len(fig.data) == 1
    assert fig.data[0].marker.color == dash._LIGHT[0]


def test_dark_mode_uses_the_dark_surface():
    fig = stage_time_figure({"configure_train_time": 1.0}, dark=True)
    assert fig.data[0].marker.color == dash._DARK[0]
    assert fig.layout.plot_bgcolor == dash._SURFACE["dark"]


def test_reads_from_server_metrics(tmp_path):
    profiler = Profiler(enabled=True)
    profiler.set_round(1)
    profiler.record(
        "communication_train",
        {"configure_train_time": 2.0, "send_receive_train_time": 5.0},
    )
    profiler.set_round(2)
    profiler.record(
        "communication_train",
        {"configure_train_time": 2.0, "send_receive_train_time": 4.0},
    )
    profiler.to_csv(str(tmp_path / "m.csv"))

    metrics = ServerMetrics.from_csv(str(tmp_path / "m.csv"))
    fig = stage_time_figure(metrics.stage_seconds())
    seconds = dict(zip(fig.data[0].y, fig.data[0].x))
    assert seconds["send receive train"] == 9.0


def test_combines_in_a_dashboard(tmp_path):
    fig = stage_time_figure({"configure_train_time": 1.0})
    out = tmp_path / "dashboard.html"
    write_dashboard([fig], str(out), plotlyjs=False)
    assert "plotly-graph-div" in out.read_text(encoding="utf-8")


def test_missing_plotly_raises(monkeypatch):
    monkeypatch.setattr(dash, "go", None)
    with pytest.raises(ImportError, match="enerfl\\[viz\\]"):
        stage_time_figure({"configure_train_time": 1.0})
