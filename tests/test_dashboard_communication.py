import pytest

from enerfl.analysis import ServerMetrics, communication_figure, write_dashboard
from enerfl.analysis import dashboard as dash
from enerfl.server import Profiler


def test_one_bar_per_direction_with_bytes():
    fig = communication_figure({"sent": 3000.0, "received": 1500.0, "total": 4500.0})
    bar = fig.data[0]
    assert list(bar.y) == ["sent", "received"]
    assert list(bar.x) == [3000.0, 1500.0]
    assert bar.orientation == "h"


def test_a_missing_direction_is_skipped():
    fig = communication_figure({"sent": 3000.0, "received": None, "total": None})
    assert list(fig.data[0].y) == ["sent"]


def test_a_single_series_uses_one_colour():
    fig = communication_figure({"sent": 1.0, "received": 2.0})
    assert len(fig.data) == 1
    assert fig.data[0].marker.color == dash._LIGHT[0]


def test_dark_mode_uses_the_dark_surface():
    fig = communication_figure({"sent": 1.0}, dark=True)
    assert fig.data[0].marker.color == dash._DARK[0]
    assert fig.layout.plot_bgcolor == dash._SURFACE["dark"]


def test_reads_from_server_metrics(tmp_path):
    profiler = Profiler(enabled=True)
    profiler.set_round(1)
    profiler.record("communication_train", {"configure_train_time": 1.0})
    profiler.record_global("total_bytes_sent", 3000)
    profiler.record_global("total_bytes_received", 1500)
    profiler.record_global("total_bytes", 4500)
    profiler.to_csv(str(tmp_path / "m.csv"))

    metrics = ServerMetrics.from_csv(str(tmp_path / "m.csv"))
    fig = communication_figure(metrics.communication())
    sizes = dict(zip(fig.data[0].y, fig.data[0].x))
    assert sizes == {"sent": 3000.0, "received": 1500.0}


def test_combines_in_a_dashboard(tmp_path):
    fig = communication_figure({"sent": 1.0, "received": 2.0})
    out = tmp_path / "dashboard.html"
    write_dashboard([fig], str(out), plotlyjs=False)
    assert "plotly-graph-div" in out.read_text(encoding="utf-8")


def test_missing_plotly_raises(monkeypatch):
    monkeypatch.setattr(dash, "go", None)
    with pytest.raises(ImportError, match="enerfl\\[viz\\]"):
        communication_figure({"sent": 1.0})
