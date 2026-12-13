import html
from collections.abc import Iterable, Mapping
from pathlib import Path

from ..energy.types import Domain
from .closure import ClosureResult
from .phases import AttributionResult
from .timeseries import EnergyTimeSeries

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

_NO_PLOTLY = "the dashboard needs plotly; install enerfl[viz]"

_LIGHT = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
_DARK = (
    "#338ced",
    "#e76624",
    "#00a888",
    "#d28e05",
    "#e24d8b",
    "#0aac23",
    "#9887ef",
    "#eb6263",
)
_DOMAIN_ORDER = (Domain.CPU, Domain.DRAM, Domain.GPU, Domain.NODE)
_COMPONENT_DOMAINS = (Domain.CPU, Domain.DRAM, Domain.GPU)
_TERM_ORDER = ("components", "node", "reference")
_STATUS = {"good": "#0aac23", "critical": "#dc3c3d"}

_SURFACE = {"light": "#ffffff", "dark": "#191919"}
_PLANE = {"light": "#f9f9f9", "dark": "#0b0b0b"}
_INK = {"light": "#191919", "dark": "#efefef"}
_INK2 = {"light": "#666666", "dark": "#9c9c9c"}
_GRID = {"light": "#e7e7e7", "dark": "#303030"}

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ margin: 0; padding: 24px; background: {plane}; color: {ink};
       font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }}
h1 {{ font-size: 20px; font-weight: 600; margin: 0 0 16px; }}
.panel {{ background: {surface}; border-radius: 8px; padding: 8px;
         margin-bottom: 24px; }}
</style>
</head>
<body>
<h1>{title}</h1>
{body}
</body>
</html>
"""


def _ordered_phases(attributions: Mapping[str, AttributionResult]) -> list[str]:
    phases: list[str] = []
    for result in attributions.values():
        for entry in result.phases:
            if entry.phase not in phases:
                phases.append(entry.phase)
    return phases


def _series(
    attributions: Mapping[str, AttributionResult], clients: list[str], phase: str
) -> tuple[list[float], list[float]]:
    joules: list[float] = []
    seconds: list[float] = []
    for client in clients:
        entry = attributions[client].phase(phase)
        joules.append(entry.joules if entry else 0.0)
        seconds.append(entry.duration_ns / 1e9 if entry else 0.0)
    return joules, seconds


def _bars(
    attributions: Mapping[str, AttributionResult],
) -> tuple[list[str], list[tuple[str, list[float], list[float]]]]:
    clients = list(attributions)
    bars = [
        (phase, *_series(attributions, clients, phase))
        for phase in _ordered_phases(attributions)
    ]
    if len(bars) > len(_LIGHT):
        head = bars[: len(_LIGHT) - 1]
        tail = bars[len(_LIGHT) - 1 :]
        other_j = [sum(values) for values in zip(*(bar[1] for bar in tail))]
        other_s = [sum(values) for values in zip(*(bar[2] for bar in tail))]
        bars = [*head, ("other", other_j, other_s)]
    return clients, bars


def phase_energy_figure(
    attributions: Mapping[str, AttributionResult],
    *,
    dark: bool = False,
    title: str = "Energy by phase",
):
    if go is None:
        raise ImportError(_NO_PLOTLY)
    mode = "dark" if dark else "light"
    palette = _DARK if dark else _LIGHT
    clients, bars = _bars(attributions)
    figure = go.Figure()
    for index, (label, joules, seconds) in enumerate(bars):
        figure.add_bar(
            name=label,
            x=clients,
            y=joules,
            customdata=seconds,
            marker_color=palette[index],
            marker_line_color=_SURFACE[mode],
            marker_line_width=1,
            hovertemplate=(
                "%{x}<br>"
                + html.escape(label)
                + "<br>%{y:.0f} J<br>%{customdata:.1f} s<extra></extra>"
            ),
        )
    figure.update_layout(
        barmode="stack",
        title=title,
        legend_title_text="Phase",
        paper_bgcolor=_PLANE[mode],
        plot_bgcolor=_SURFACE[mode],
        font_color=_INK[mode],
    )
    figure.update_xaxes(title_text="Client", gridcolor=_GRID[mode], color=_INK2[mode])
    figure.update_yaxes(
        title_text="Energy (J)", gridcolor=_GRID[mode], color=_INK2[mode]
    )
    return figure


def _power_series(
    ts: EnergyTimeSeries, domain: Domain, grid: list[int], zero_ns: int
) -> tuple[list[float], list[float]]:
    seconds: list[float] = []
    watts: list[float] = []
    for start, end in zip(grid, grid[1:]):
        span_s = (end - start) / 1e9
        if span_s <= 0:
            continue
        seconds.append((start + end) / 2e9 - zero_ns / 1e9)
        watts.append(ts.domain_energy_in_window(domain, start, end) / span_s)
    return seconds, watts


def power_over_time_figure(
    ts: EnergyTimeSeries,
    *,
    dark: bool = False,
    title: str = "Power over time",
):
    if go is None:
        raise ImportError(_NO_PLOTLY)
    mode = "dark" if dark else "light"
    palette = _DARK if dark else _LIGHT
    grid = ts.timestamps()
    zero = grid[0] if grid else 0
    domains = ts.domains()
    figure = go.Figure()
    for domain in _DOMAIN_ORDER:
        if domain not in domains:
            continue
        seconds, watts = _power_series(ts, domain, grid, zero)
        figure.add_scatter(
            name=domain.value,
            x=seconds,
            y=watts,
            mode="lines",
            line_color=palette[_DOMAIN_ORDER.index(domain)],
            line_width=2,
            hovertemplate=(
                "%{x:.1f} s<br>"
                + domain.value
                + "<br>%{y:.0f} W<extra></extra>"
            ),
        )
    figure.update_layout(
        title=title,
        legend_title_text="Domain",
        paper_bgcolor=_PLANE[mode],
        plot_bgcolor=_SURFACE[mode],
        font_color=_INK[mode],
    )
    figure.update_xaxes(title_text="Time (s)", gridcolor=_GRID[mode], color=_INK2[mode])
    figure.update_yaxes(title_text="Power (W)", gridcolor=_GRID[mode], color=_INK2[mode])
    return figure


def _domain_total(ts: EnergyTimeSeries, domain: Domain) -> float:
    span = ts.span()
    if span is None or domain not in ts.domains():
        return 0.0
    return ts.domain_energy_in_window(domain, span[0], span[1])


def domain_energy_figure(
    series: Mapping[str, EnergyTimeSeries],
    *,
    domains: Iterable[Domain] = _COMPONENT_DOMAINS,
    dark: bool = False,
    title: str = "Energy by domain",
):
    if go is None:
        raise ImportError(_NO_PLOTLY)
    mode = "dark" if dark else "light"
    palette = _DARK if dark else _LIGHT
    clients = list(series)
    wanted = list(domains)
    present = [
        domain
        for domain in wanted
        if any(domain in ts.domains() for ts in series.values())
    ]
    figure = go.Figure()
    for domain in present:
        figure.add_bar(
            name=domain.value,
            x=clients,
            y=[_domain_total(series[client], domain) for client in clients],
            marker_color=palette[_DOMAIN_ORDER.index(domain)],
            marker_line_color=_SURFACE[mode],
            marker_line_width=1,
            hovertemplate="%{x}<br>" + domain.value + "<br>%{y:.0f} J<extra></extra>",
        )
    figure.update_layout(
        barmode="stack",
        title=title,
        legend_title_text="Domain",
        paper_bgcolor=_PLANE[mode],
        plot_bgcolor=_SURFACE[mode],
        font_color=_INK[mode],
    )
    figure.update_xaxes(title_text="Client", gridcolor=_GRID[mode], color=_INK2[mode])
    figure.update_yaxes(
        title_text="Energy (J)", gridcolor=_GRID[mode], color=_INK2[mode]
    )
    return figure


def _term_joules(result: ClosureResult, label: str) -> float | None:
    for term in result.terms:
        if term.label == label:
            return term.joules
    return None


def _term_labels(results: Mapping[str, ClosureResult]) -> list[str]:
    present: set[str] = set()
    for result in results.values():
        present.update(term.label for term in result.terms)
    known = [label for label in _TERM_ORDER if label in present]
    extra = sorted(label for label in present if label not in _TERM_ORDER)
    return known + extra


def closure_figure(
    results: Mapping[str, ClosureResult],
    *,
    dark: bool = False,
    title: str = "Closure check",
):
    if go is None:
        raise ImportError(_NO_PLOTLY)
    mode = "dark" if dark else "light"
    palette = _DARK if dark else _LIGHT
    clients = list(results)
    labels = _term_labels(results)
    figure = go.Figure()
    for index, label in enumerate(labels):
        figure.add_bar(
            name=label,
            x=clients,
            y=[_term_joules(results[client], label) for client in clients],
            marker_color=palette[index],
            hovertemplate="%{x}<br>" + label + "<br>%{y:.0f} J<extra></extra>",
        )
    for client in clients:
        result = results[client]
        top = max((term.joules for term in result.terms), default=0.0)
        figure.add_annotation(
            x=client,
            y=top,
            yshift=12,
            text="✓" if result.closed else "✗",
            showarrow=False,
            font={"color": _STATUS["good" if result.closed else "critical"]},
        )
    figure.update_layout(
        barmode="group",
        title=title,
        legend_title_text="Estimate",
        paper_bgcolor=_PLANE[mode],
        plot_bgcolor=_SURFACE[mode],
        font_color=_INK[mode],
    )
    figure.update_xaxes(title_text="Client", gridcolor=_GRID[mode], color=_INK2[mode])
    figure.update_yaxes(
        title_text="Energy (J)", gridcolor=_GRID[mode], color=_INK2[mode]
    )
    return figure


def write_dashboard(
    figures: Iterable,
    path: str,
    *,
    title: str = "EnerFL energy dashboard",
    dark: bool = False,
    plotlyjs: bool | str = True,
) -> str:
    if go is None:
        raise ImportError(_NO_PLOTLY)
    mode = "dark" if dark else "light"
    blocks: list[str] = []
    for index, figure in enumerate(figures):
        include = plotlyjs if index == 0 else False
        block = figure.to_html(full_html=False, include_plotlyjs=include)
        blocks.append(f'<div class="panel">{block}</div>')
    page = _PAGE.format(
        title=html.escape(title),
        body="\n".join(blocks),
        plane=_PLANE[mode],
        surface=_SURFACE[mode],
        ink=_INK[mode],
    )
    Path(path).write_text(page, encoding="utf-8")
    return path
