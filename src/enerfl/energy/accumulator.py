from collections.abc import Iterable
from dataclasses import dataclass

from .types import Domain, EnergyCounter, EnergySource, Method


@dataclass(frozen=True)
class SourceEnergy:
    domain: Domain
    device: str
    method: Method
    joules: float


def _counter_delta(prev: float, cur: float, max_joules: float | None) -> float:
    delta = cur - prev
    if delta >= 0.0:
        return delta
    if max_joules is not None and max_joules > 0.0:
        return cur + (max_joules - prev)
    return 0.0


class _SourceState:
    def __init__(self, source: EnergySource) -> None:
        self.source = source
        self.joules = 0.0
        self._last_t: float | None = None
        self._last_value: float | None = None

    def observe(self, now: float, value: float) -> None:
        if self._last_t is None:
            self._last_t = now
            self._last_value = value
            return
        if isinstance(self.source, EnergyCounter):
            self.joules += _counter_delta(
                self._last_value, value, self.source.max_joules
            )
        else:
            dt = now - self._last_t
            if dt > 0.0:
                self.joules += 0.5 * (self._last_value + value) * dt
        self._last_t = now
        self._last_value = value


class EnergyAccumulator:
    def __init__(self, sources: Iterable[EnergySource]) -> None:
        self._states = [_SourceState(source) for source in sources]
        self._by_source = {state.source: state for state in self._states}

    def observe(self, now: float, values: list[float]) -> None:
        if len(values) != len(self._states):
            raise ValueError(
                f"expected {len(self._states)} values, got {len(values)}"
            )
        for state, value in zip(self._states, values):
            state.observe(now, value)

    def observe_one(self, source: EnergySource, now: float, value: float) -> None:
        self._by_source[source].observe(now, value)

    def snapshot(self) -> list[SourceEnergy]:
        return [
            SourceEnergy(
                domain=state.source.domain,
                device=state.source.device,
                method=state.source.method,
                joules=state.joules,
            )
            for state in self._states
        ]

    def total_joules(self) -> float:
        return sum(state.joules for state in self._states)
