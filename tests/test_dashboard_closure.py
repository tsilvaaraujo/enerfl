import pytest

from enerfl.analysis import closure_figure, write_dashboard
from enerfl.analysis import dashboard as dash
from enerfl.analysis.closure import ClosureResult, ClosureTerm


def result(terms, closed):
    return ClosureResult(
        tuple(ClosureTerm(label, joules) for label, joules in terms),
        (),
        0.10,
        closed,
    )


def test_one_bar_per_estimate_grouped_by_client():
    results = {
        "client0": result(
            [("components", 980.0), ("node", 1000.0), ("reference", 1020.0)], True
        ),
        "client1": result(
            [("components", 500.0), ("node", 1000.0), ("reference", 1010.0)], False
        ),
    }
    fig = closure_figure(results)
    names = [trace.name for trace in fig.data]
    assert names == ["components", "node", "reference"]
    components = next(t for t in fig.data if t.name == "components")
    assert list(components.x) == ["client0", "client1"]
    assert list(components.y) == [980.0, 500.0]
    assert fig.layout.barmode == "group"


def test_estimate_colour_follows_the_fixed_term_order():
    results = {"client0": result([("components", 1.0), ("node", 1.0)], True)}
    fig = closure_figure(results)
    colours = {t.name: t.marker.color for t in fig.data}
    assert colours["components"] == dash._LIGHT[0]
    assert colours["node"] == dash._LIGHT[1]


def test_a_missing_estimate_leaves_a_gap():
    results = {
        "client0": result([("node", 1000.0)], False),
        "client1": result([("components", 900.0), ("node", 1000.0)], True),
    }
    fig = closure_figure(results)
    components = next(t for t in fig.data if t.name == "components")
    assert list(components.y) == [None, 900.0]


def test_status_mark_shows_closed_and_open_with_status_colours():
    results = {
        "ok": result([("node", 1000.0), ("reference", 1010.0)], True),
        "bad": result([("node", 1000.0), ("reference", 1500.0)], False),
    }
    fig = closure_figure(results)
    marks = {a.x: (a.text, a.font.color) for a in fig.layout.annotations}
    assert marks["ok"] == ("✓", dash._STATUS["good"])
    assert marks["bad"] == ("✗", dash._STATUS["critical"])


def test_dark_mode_uses_the_dark_palette_and_surface():
    results = {"client0": result([("components", 1.0), ("node", 1.0)], True)}
    fig = closure_figure(results, dark=True)
    assert fig.data[0].marker.color == dash._DARK[0]
    assert fig.layout.plot_bgcolor == dash._SURFACE["dark"]


def test_combines_with_other_panels_in_one_dashboard(tmp_path):
    results = {"client0": result([("node", 1000.0), ("reference", 1010.0)], True)}
    fig = closure_figure(results)
    out = tmp_path / "dashboard.html"
    write_dashboard([fig], str(out), plotlyjs=False)
    assert "plotly-graph-div" in out.read_text(encoding="utf-8")


def test_missing_plotly_raises(monkeypatch):
    monkeypatch.setattr(dash, "go", None)
    with pytest.raises(ImportError, match="enerfl\\[viz\\]"):
        closure_figure({"client0": result([("node", 1.0)], False)})
