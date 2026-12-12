from dataclasses import dataclass

from ..energy.types import Domain
from .timeseries import EnergyTimeSeries

_COMPONENT_DOMAINS = (Domain.CPU, Domain.DRAM, Domain.GPU)


@dataclass(frozen=True)
class ClosureTerm:
    label: str
    joules: float


@dataclass(frozen=True)
class ClosureComparison:
    left: str
    right: str
    left_joules: float
    right_joules: float
    relative_difference: float
    within_tolerance: bool


@dataclass(frozen=True)
class ClosureResult:
    terms: tuple[ClosureTerm, ...]
    comparisons: tuple[ClosureComparison, ...]
    tolerance: float
    closed: bool


def _relative_difference(left: float, right: float) -> float:
    scale = max(abs(left), abs(right))
    if scale == 0.0:
        return 0.0
    return abs(left - right) / scale


def _component_joules(
    ts: EnergyTimeSeries, start_ns: int, end_ns: int
) -> float | None:
    present = [domain for domain in _COMPONENT_DOMAINS if domain in ts.domains()]
    if not present:
        return None
    return sum(
        ts.domain_energy_in_window(domain, start_ns, end_ns) for domain in present
    )


def _node_joules(ts: EnergyTimeSeries, start_ns: int, end_ns: int) -> float | None:
    if Domain.NODE not in ts.domains():
        return None
    return ts.domain_energy_in_window(Domain.NODE, start_ns, end_ns)


def check_closure(
    ts: EnergyTimeSeries,
    *,
    start_ns: int | None = None,
    end_ns: int | None = None,
    reference_joules: float | None = None,
    tolerance: float = 0.10,
) -> ClosureResult:
    span = ts.span() or (0, 0)
    start = span[0] if start_ns is None else start_ns
    end = span[1] if end_ns is None else end_ns

    terms: list[ClosureTerm] = []
    components = _component_joules(ts, start, end)
    if components is not None:
        terms.append(ClosureTerm("components", components))
    node = _node_joules(ts, start, end)
    if node is not None:
        terms.append(ClosureTerm("node", node))
    if reference_joules is not None:
        terms.append(ClosureTerm("reference", reference_joules))

    comparisons: list[ClosureComparison] = []
    for index, left in enumerate(terms):
        for right in terms[index + 1 :]:
            difference = _relative_difference(left.joules, right.joules)
            comparisons.append(
                ClosureComparison(
                    left.label,
                    right.label,
                    left.joules,
                    right.joules,
                    difference,
                    difference <= tolerance,
                )
            )

    closed = bool(comparisons) and all(c.within_tolerance for c in comparisons)
    return ClosureResult(tuple(terms), tuple(comparisons), tolerance, closed)
