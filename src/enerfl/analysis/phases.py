import csv
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ..energy.types import Domain
from .timeseries import EnergyTimeSeries


@dataclass(frozen=True)
class PhaseMarker:
    timestamp_ns: int
    phase: str


@dataclass(frozen=True)
class PhaseInterval:
    start_ns: int
    end_ns: int
    phase: str


@dataclass(frozen=True)
class PhaseEnergy:
    phase: str
    joules: float
    duration_ns: int


@dataclass(frozen=True)
class AttributionResult:
    phases: tuple[PhaseEnergy, ...]
    total_joules: float
    attributed_joules: float
    unattributed_joules: float
    start_ns: int
    end_ns: int

    def phase(self, label: str) -> PhaseEnergy | None:
        for entry in self.phases:
            if entry.phase == label:
                return entry
        return None


class PhaseLog:
    def __init__(self, markers: Iterable[PhaseMarker]) -> None:
        self._markers = sorted(markers, key=lambda marker: marker.timestamp_ns)

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[int, str]]) -> "PhaseLog":
        return cls(PhaseMarker(int(t), str(phase)) for t, phase in pairs)

    @classmethod
    def from_csv(cls, path: str) -> "PhaseLog":
        with open(path, newline="") as handle:
            markers = [
                PhaseMarker(int(row["timestamp_ns"]), row["phase"])
                for row in csv.DictReader(handle)
            ]
        return cls(markers)

    def span(self) -> tuple[int, int] | None:
        if not self._markers:
            return None
        return (self._markers[0].timestamp_ns, self._markers[-1].timestamp_ns)

    def intervals(self, end_ns: int) -> list[PhaseInterval]:
        result: list[PhaseInterval] = []
        for index, marker in enumerate(self._markers):
            following = self._markers[index + 1 :]
            stop = following[0].timestamp_ns if following else end_ns
            if marker.timestamp_ns < stop:
                result.append(PhaseInterval(marker.timestamp_ns, stop, marker.phase))
        return result


def _window(
    ts: EnergyTimeSeries, start_ns: int | None, end_ns: int | None
) -> tuple[int, int]:
    span = ts.span() or (0, 0)
    start = span[0] if start_ns is None else start_ns
    end = span[1] if end_ns is None else end_ns
    return (start, end)


def _attribute(
    phase_log: PhaseLog,
    energy_between: Callable[[int, int], float],
    start_ns: int,
    end_ns: int,
) -> AttributionResult:
    total = energy_between(start_ns, end_ns)
    joules: dict[str, float] = {}
    duration: dict[str, int] = {}
    order: list[str] = []
    for interval in phase_log.intervals(end_ns):
        low = max(interval.start_ns, start_ns)
        high = min(interval.end_ns, end_ns)
        if low >= high:
            continue
        if interval.phase not in joules:
            joules[interval.phase] = 0.0
            duration[interval.phase] = 0
            order.append(interval.phase)
        joules[interval.phase] += energy_between(low, high)
        duration[interval.phase] += high - low
    phases = tuple(
        PhaseEnergy(label, joules[label], duration[label]) for label in order
    )
    attributed = sum(entry.joules for entry in phases)
    return AttributionResult(
        phases, total, attributed, total - attributed, start_ns, end_ns
    )


def attribute_by_device(
    ts: EnergyTimeSeries,
    phase_log: PhaseLog,
    device: str,
    *,
    start_ns: int | None = None,
    end_ns: int | None = None,
) -> AttributionResult:
    start, end = _window(ts, start_ns, end_ns)
    return _attribute(
        phase_log,
        lambda low, high: ts.energy_in_window(device, low, high),
        start,
        end,
    )


def attribute_by_domain(
    ts: EnergyTimeSeries,
    phase_log: PhaseLog,
    domain: Domain,
    *,
    start_ns: int | None = None,
    end_ns: int | None = None,
) -> AttributionResult:
    start, end = _window(ts, start_ns, end_ns)
    return _attribute(
        phase_log,
        lambda low, high: ts.domain_energy_in_window(domain, low, high),
        start,
        end,
    )
