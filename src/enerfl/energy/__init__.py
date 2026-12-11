from .accumulator import EnergyAccumulator, SourceEnergy
from .backend import Backend, discover_all
from .sampler import Sampler
from .backends.null import NullBackend
from .types import Domain, EnergyCounter, EnergySource, Method, PowerMeter

DEFAULT_BACKENDS: tuple[type[Backend], ...] = (NullBackend,)


def discover_default() -> list[EnergySource]:
    return discover_all(DEFAULT_BACKENDS)


__all__ = [
    "Domain",
    "Method",
    "EnergySource",
    "EnergyCounter",
    "PowerMeter",
    "EnergyAccumulator",
    "SourceEnergy",
    "Sampler",
    "Backend",
    "NullBackend",
    "discover_all",
    "discover_default",
    "DEFAULT_BACKENDS",
]
