from collections.abc import Sequence

from .._safe import report_failure
from .backend import Backend
from .backends.amdsmi import AmdsmiBackend
from .backends.hwmon import HwmonBackend
from .backends.nvml import NvmlBackend
from .backends.pm_counters import PmCountersBackend
from .backends.rapl import RaplBackend
from .types import Domain, EnergySource

AUTOMATIC_BACKENDS: tuple[type[Backend], ...] = (
    AmdsmiBackend,
    NvmlBackend,
    PmCountersBackend,
    RaplBackend,
    HwmonBackend,
)


def select_sources(
    backends: Sequence[type[Backend]] = AUTOMATIC_BACKENDS,
) -> list[EnergySource]:
    owner: dict[Domain, str] = {}
    selected: list[EnergySource] = []
    for backend in backends:
        try:
            sources = backend.discover()
        except Exception as exc:  # noqa: BLE001
            report_failure(f"energy.discover.{backend.name}", exc)
            continue
        for source in sources:
            if owner.setdefault(source.domain, backend.name) == backend.name:
                selected.append(source)
    return selected
