from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..backend import Backend
from ..types import Domain, EnergySource, Method, PowerMeter


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class ModelPowerMeter(PowerMeter):
    method = Method.MODEL

    def __init__(
        self,
        domain: Domain,
        device: str,
        tdp_watts: float,
        *,
        utilization: Callable[[], float] | None = None,
        idle_fraction: float = 0.0,
        min_interval_s: float = 1.0,
    ) -> None:
        super().__init__(domain, device, min_interval_s=min_interval_s)
        self._tdp = tdp_watts
        self._utilization = utilization
        self._idle = idle_fraction

    def read(self) -> float:
        if self._utilization is None:
            util = 1.0
        else:
            util = _clamp(self._utilization(), 0.0, 1.0)
        return self._tdp * (self._idle + (1.0 - self._idle) * util)


@dataclass(frozen=True)
class ModelSpec:
    domain: Domain
    device: str
    tdp_watts: float
    min_interval_s: float = 1.0


class ModelBackend(Backend):
    name = "model"

    @classmethod
    def discover(cls, specs: Sequence[ModelSpec] | None = None) -> list[EnergySource]:
        if not specs:
            return []
        return [
            ModelPowerMeter(
                spec.domain,
                spec.device,
                spec.tdp_watts,
                min_interval_s=spec.min_interval_s,
            )
            for spec in specs
        ]
