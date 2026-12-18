import html
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ..energy.types import Domain
from .timeseries import EnergyTimeSeries

if TYPE_CHECKING:
    from .energy_analysis import EnergyAnalysis
    from .server_metrics import ServerMetrics

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

_NO_PLOTLY = "the dashboard needs plotly; install enerfl[viz]"

PhaseEnergy = Mapping[str, Mapping[str, tuple[float, float]]]
DomainEnergy = Mapping[str, Mapping[str, float]]
Closures = Mapping[str, tuple[Mapping[str, float], bool]]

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
_DOMAIN_VALUES = tuple(domain.value for domain in _DOMAIN_ORDER)
_COMPONENT_VALUES = (Domain.CPU.value, Domain.DRAM.value, Domain.GPU.value)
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


def _ordered_phases(phase_energy: PhaseEnergy) -> list[str]:
    phases: list[str] = []
    for by_phase in phase_energy.values():
        for phase in by_phase:
            if phase not in phases:
                phases.append(phase)
    return phases


def _series(
    phase_energy: PhaseEnergy, clients: list[str], phase: str
) -> tuple[list[float], list[float]]:
    joules: list[float] = []
    seconds: list[float] = []
    for client in clients:
        entry_j, entry_s = phase_energy[client].get(phase, (0.0, 0.0))
        joules.append(entry_j)
        seconds.append(entry_s)
    return joules, seconds


def _bars(
    phase_energy: PhaseEnergy,
) -> tuple[list[str], list[tuple[str, list[float], list[float]]]]:
    clients = list(phase_energy)
    bars = [
        (phase, *_series(phase_energy, clients, phase))
        for phase in _ordered_phases(phase_energy)
    ]
    if len(bars) > len(_LIGHT):
        head = bars[: len(_LIGHT) - 1]
        tail = bars[len(_LIGHT) - 1 :]
        other_j = [sum(values) for values in zip(*(bar[1] for bar in tail))]
        other_s = [sum(values) for values in zip(*(bar[2] for bar in tail))]
        bars = [*head, ("other", other_j, other_s)]
    return clients, bars


def phase_energy_figure(
    phase_energy: PhaseEnergy,
    *,
    dark: bool = False,
    title: str = "Energy by phase",
):
    if go is None:
        raise ImportError(_NO_PLOTLY)
    mode = "dark" if dark else "light"
    palette = _DARK if dark else _LIGHT
    clients, bars = _bars(phase_energy)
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


def _domain_color_index(domain: str, present: list[str]) -> int:
    if domain in _DOMAIN_VALUES:
        return _DOMAIN_VALUES.index(domain)
    return len(_DOMAIN_VALUES) + present.index(domain)


def domain_energy_figure(
    totals: DomainEnergy,
    *,
    domains: Iterable[str] = _COMPONENT_VALUES,
    dark: bool = False,
    title: str = "Energy by domain",
):
    if go is None:
        raise ImportError(_NO_PLOTLY)
    mode = "dark" if dark else "light"
    palette = _DARK if dark else _LIGHT
    clients = list(totals)
    wanted = list(domains)
    present = [
        domain
        for domain in wanted
        if any(domain in totals[client] for client in clients)
    ]
    figure = go.Figure()
    for domain in present:
        figure.add_bar(
            name=domain,
            x=clients,
            y=[totals[client].get(domain, 0.0) for client in clients],
            marker_color=palette[_domain_color_index(domain, present) % len(palette)],
            marker_line_color=_SURFACE[mode],
            marker_line_width=1,
            hovertemplate="%{x}<br>" + domain + "<br>%{y:.0f} J<extra></extra>",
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


def _term_labels(closures: Closures) -> list[str]:
    present: set[str] = set()
    for terms, _closed in closures.values():
        present.update(terms)
    known = [label for label in _TERM_ORDER if label in present]
    extra = sorted(label for label in present if label not in _TERM_ORDER)
    return known + extra


def closure_figure(
    closures: Closures,
    *,
    dark: bool = False,
    title: str = "Closure check",
):
    if go is None:
        raise ImportError(_NO_PLOTLY)
    mode = "dark" if dark else "light"
    palette = _DARK if dark else _LIGHT
    clients = list(closures)
    labels = _term_labels(closures)
    figure = go.Figure()
    for index, label in enumerate(labels):
        figure.add_bar(
            name=label,
            x=clients,
            y=[closures[client][0].get(label) for client in clients],
            marker_color=palette[index],
            hovertemplate="%{x}<br>" + label + "<br>%{y:.0f} J<extra></extra>",
        )
    for client in clients:
        terms, closed = closures[client]
        top = max(terms.values(), default=0.0)
        figure.add_annotation(
            x=client,
            y=top,
            yshift=12,
            text="✓" if closed else "✗",
            showarrow=False,
            font={"color": _STATUS["good" if closed else "critical"]},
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


def _stage_label(name: str) -> str:
    return name.removesuffix("_time").replace("_", " ")


def stage_time_figure(
    stage_seconds: Mapping[str, float],
    *,
    dark: bool = False,
    title: str = "Server time by stage",
):
    if go is None:
        raise ImportError(_NO_PLOTLY)
    mode = "dark" if dark else "light"
    palette = _DARK if dark else _LIGHT
    stages = list(stage_seconds)
    figure = go.Figure()
    figure.add_bar(
        x=[stage_seconds[stage] for stage in stages],
        y=[_stage_label(stage) for stage in stages],
        orientation="h",
        marker_color=palette[0],
        marker_line_color=_SURFACE[mode],
        marker_line_width=1,
        hovertemplate="%{y}<br>%{x:.2f} s<extra></extra>",
    )
    figure.update_layout(
        title=title,
        paper_bgcolor=_PLANE[mode],
        plot_bgcolor=_SURFACE[mode],
        font_color=_INK[mode],
        yaxis={"autorange": "reversed"},
    )
    figure.update_xaxes(title_text="Time (s)", gridcolor=_GRID[mode], color=_INK2[mode])
    figure.update_yaxes(gridcolor=_GRID[mode], color=_INK2[mode])
    return figure


_DIRECTIONS = ("sent", "received")


def communication_figure(
    communication: Mapping[str, float | None],
    *,
    dark: bool = False,
    title: str = "Communication",
):
    if go is None:
        raise ImportError(_NO_PLOTLY)
    mode = "dark" if dark else "light"
    palette = _DARK if dark else _LIGHT
    labels: list[str] = []
    values: list[float] = []
    for direction in _DIRECTIONS:
        value = communication.get(direction)
        if value is not None:
            labels.append(direction)
            values.append(value)
    figure = go.Figure()
    figure.add_bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=palette[0],
        marker_line_color=_SURFACE[mode],
        marker_line_width=1,
        hovertemplate="%{y}<br>%{x:,.0f} bytes<extra></extra>",
    )
    figure.update_layout(
        title=title,
        paper_bgcolor=_PLANE[mode],
        plot_bgcolor=_SURFACE[mode],
        font_color=_INK[mode],
        yaxis={"autorange": "reversed"},
    )
    figure.update_xaxes(
        title_text="Bytes", gridcolor=_GRID[mode], color=_INK2[mode], tickformat="~s"
    )
    figure.update_yaxes(gridcolor=_GRID[mode], color=_INK2[mode])
    return figure


def _self_cost_sites(by_host: Mapping[str, Mapping[str, float]]) -> list[str]:
    sites: list[str] = []
    for host_sites in by_host.values():
        for site in host_sites:
            if site not in sites:
                sites.append(site)
    return sites


def self_cost_figure(
    self_cost_sites: Mapping[str, Mapping[str, float]],
    *,
    dark: bool = False,
    title: str = "Profiler self-cost by site",
):
    if go is None:
        raise ImportError(_NO_PLOTLY)
    mode = "dark" if dark else "light"
    palette = _DARK if dark else _LIGHT
    hosts = list(self_cost_sites)
    sites = _self_cost_sites(self_cost_sites)
    figure = go.Figure()
    for index, site in enumerate(sites):
        figure.add_bar(
            name=site,
            x=hosts,
            y=[self_cost_sites[host].get(site, 0.0) for host in hosts],
            marker_color=palette[index % len(palette)],
            marker_line_color=_SURFACE[mode],
            marker_line_width=1,
            hovertemplate=(
                "%{x}<br>"
                + html.escape(site)
                + "<br>%{y:.4f} s<extra></extra>"
            ),
        )
    figure.update_layout(
        barmode="stack",
        title=title,
        legend_title_text="Site",
        paper_bgcolor=_PLANE[mode],
        plot_bgcolor=_SURFACE[mode],
        font_color=_INK[mode],
    )
    figure.update_xaxes(title_text="Host", gridcolor=_GRID[mode], color=_INK2[mode])
    figure.update_yaxes(
        title_text="Self-cost (s)", gridcolor=_GRID[mode], color=_INK2[mode]
    )
    return figure


_CARBON_TILES = (
    ("energy_joules", "Energy", " J", ".3s"),
    ("emissions_kg", "Emissions", " kg CO2e", ".4g"),
)


def carbon_figure(
    carbon: Mapping[str, float | None],
    *,
    dark: bool = False,
    title: str = "Carbon",
):
    if go is None:
        raise ImportError(_NO_PLOTLY)
    mode = "dark" if dark else "light"
    tiles = [
        (label, carbon[key], suffix, valueformat)
        for key, label, suffix, valueformat in _CARBON_TILES
        if carbon.get(key) is not None
    ]
    figure = go.Figure()
    for column, (label, value, suffix, valueformat) in enumerate(tiles):
        figure.add_trace(
            go.Indicator(
                mode="number",
                value=value,
                number={
                    "suffix": suffix,
                    "valueformat": valueformat,
                    "font": {"color": _INK[mode]},
                },
                title={"text": label, "font": {"color": _INK2[mode]}},
                domain={"row": 0, "column": column},
            )
        )
    figure.update_layout(
        title=title,
        grid={"rows": 1, "columns": max(len(tiles), 1), "pattern": "independent"},
        paper_bgcolor=_PLANE[mode],
        plot_bgcolor=_SURFACE[mode],
        font_color=_INK[mode],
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


def build_dashboard(
    analysis: "EnergyAnalysis",
    path: str,
    *,
    server: "ServerMetrics | None" = None,
    dark: bool = False,
    title: str = "EnerFL energy dashboard",
    plotlyjs: bool | str = True,
) -> str:
    figures = [
        phase_energy_figure(analysis.phase_energy(), dark=dark),
        domain_energy_figure(analysis.domain_energy(), dark=dark),
        closure_figure(analysis.closures(), dark=dark),
    ]
    if server is not None:
        stages = server.stage_seconds()
        if stages:
            figures.append(stage_time_figure(stages, dark=dark))
        communication = server.communication()
        if any(value is not None for value in communication.values()):
            figures.append(communication_figure(communication, dark=dark))
    self_cost_sites = analysis.self_cost_sites()
    if self_cost_sites:
        figures.append(self_cost_figure(self_cost_sites, dark=dark))
    emissions = analysis.emissions()
    if emissions:
        node_energy = sum(
            domains.get(Domain.NODE.value, 0.0)
            for domains in analysis.domain_energy().values()
        )
        carbon = {
            "energy_joules": node_energy,
            "emissions_kg": sum(emissions.values()),
        }
        figures.append(carbon_figure(carbon, dark=dark))
    return write_dashboard(
        figures, path, title=title, dark=dark, plotlyjs=plotlyjs
    )
