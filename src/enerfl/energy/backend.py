from abc import ABC, abstractmethod
from collections.abc import Sequence

from .._safe import report_failure
from .types import EnergySource


class Backend(ABC):
    name: str

    @classmethod
    @abstractmethod
    def discover(cls) -> list[EnergySource]:
        """Return the readable sources on this machine, or ``[]`` if none."""


def discover_all(backends: Sequence[type[Backend]]) -> list[EnergySource]:
    sources: list[EnergySource] = []
    for backend in backends:
        try:
            sources.extend(backend.discover())
        except Exception as exc:  # noqa: BLE001
            report_failure(f"energy.discover.{backend.name}", exc)
    return sources
