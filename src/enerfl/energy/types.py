from abc import ABC, abstractmethod
from enum import Enum


class Domain(Enum):
    CPU = "cpu"
    DRAM = "dram"
    GPU = "gpu"
    NODE = "node"


class Method(Enum):
    COUNTER = "counter"
    POWER = "power"
    MODEL = "model"


class EnergySource(ABC):
    domain: Domain
    device: str
    method: Method
    min_interval_s: float
    max_joules: float | None

    @abstractmethod
    def read(self) -> float: ...

    def close(self) -> None:
        pass


class EnergyCounter(EnergySource):
    method = Method.COUNTER

    def __init__(
        self,
        domain: Domain,
        device: str,
        *,
        min_interval_s: float,
        max_joules: float | None = None,
    ) -> None:
        self.domain = domain
        self.device = device
        self.min_interval_s = min_interval_s
        self.max_joules = max_joules

    @abstractmethod
    def read(self) -> float:
        """Cumulative energy in joules. Monotonic; wraps at ``max_joules``."""


class PowerMeter(EnergySource):
    method = Method.POWER
    max_joules = None

    def __init__(
        self,
        domain: Domain,
        device: str,
        *,
        min_interval_s: float,
    ) -> None:
        self.domain = domain
        self.device = device
        self.min_interval_s = min_interval_s

    @abstractmethod
    def read(self) -> float:
        """Instantaneous power in watts."""
