import bisect
import csv
from dataclasses import dataclass

from ..energy.types import Domain, Method


@dataclass(frozen=True)
class SourceKey:
    domain: Domain
    device: str
    method: Method


class SourceSeries:
    def __init__(self, key: SourceKey) -> None:
        self.key = key
        self._samples: list[tuple[int, float]] = []
        self._t: list[int] = []
        self._j: list[float] = []

    def add(self, timestamp_ns: int, joules: float) -> None:
        self._samples.append((timestamp_ns, joules))

    def finalize(self) -> None:
        self._samples.sort(key=lambda sample: sample[0])
        self._t = [sample[0] for sample in self._samples]
        self._j = [sample[1] for sample in self._samples]

    def cumulative_at(self, timestamp_ns: int) -> float:
        if not self._t:
            return 0.0
        if timestamp_ns <= self._t[0]:
            return self._j[0]
        if timestamp_ns >= self._t[-1]:
            return self._j[-1]
        index = bisect.bisect_right(self._t, timestamp_ns)
        t0, t1 = self._t[index - 1], self._t[index]
        j0, j1 = self._j[index - 1], self._j[index]
        if t1 == t0:
            return j1
        return j0 + (j1 - j0) * (timestamp_ns - t0) / (t1 - t0)

    def energy_between(self, start_ns: int, end_ns: int) -> float:
        return self.cumulative_at(end_ns) - self.cumulative_at(start_ns)

    def span(self) -> tuple[int, int] | None:
        if not self._t:
            return None
        return (self._t[0], self._t[-1])

    def timestamps(self) -> list[int]:
        return list(self._t)


class EnergyTimeSeries:
    def __init__(self, series: dict[str, SourceSeries]) -> None:
        self._series = series

    @classmethod
    def from_csv(cls, path: str) -> "EnergyTimeSeries":
        series: dict[str, SourceSeries] = {}
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                device = row["device"]
                source = series.get(device)
                if source is None:
                    key = SourceKey(
                        Domain(row["domain"]), device, Method(row["method"])
                    )
                    source = SourceSeries(key)
                    series[device] = source
                source.add(int(row["timestamp_ns"]), float(row["joules"]))
        for source in series.values():
            source.finalize()
        return cls(series)

    def devices(self) -> list[str]:
        return list(self._series)

    def domains(self) -> set[Domain]:
        return {source.key.domain for source in self._series.values()}

    def series(self, device: str) -> SourceSeries:
        return self._series[device]

    def span(self) -> tuple[int, int] | None:
        spans = [
            source.span() for source in self._series.values() if source.span()
        ]
        if not spans:
            return None
        return (min(start for start, _ in spans), max(end for _, end in spans))

    def timestamps(self) -> list[int]:
        merged: set[int] = set()
        for source in self._series.values():
            merged.update(source.timestamps())
        return sorted(merged)

    def energy_in_window(self, device: str, start_ns: int, end_ns: int) -> float:
        return self._series[device].energy_between(start_ns, end_ns)

    def domain_energy_in_window(
        self, domain: Domain, start_ns: int, end_ns: int
    ) -> float:
        return sum(
            source.energy_between(start_ns, end_ns)
            for source in self._series.values()
            if source.key.domain is domain
        )
