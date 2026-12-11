from pathlib import Path

from ..backend import Backend
from ..types import Domain, EnergyCounter, EnergySource

POWERCAP_ROOT = "/sys/class/powercap"
_UJ_PER_J = 1_000_000.0


def _domain_for(name: str) -> Domain:
    lowered = name.lower()
    if lowered.startswith("package"):
        return Domain.CPU
    if lowered == "dram":
        return Domain.DRAM
    if lowered == "psys":
        return Domain.NODE
    return Domain.CPU


class RaplCounter(EnergyCounter):
    def __init__(
        self,
        domain: Domain,
        device: str,
        energy_path: str,
        max_joules: float | None,
    ) -> None:
        super().__init__(domain, device, min_interval_s=0.001, max_joules=max_joules)
        self._energy_path = energy_path

    def read(self) -> float:
        return int(Path(self._energy_path).read_text().strip()) / _UJ_PER_J


def _read_max_joules(zone: Path) -> float | None:
    try:
        return int((zone / "max_energy_range_uj").read_text().strip()) / _UJ_PER_J
    except (OSError, ValueError):
        return None


class RaplBackend(Backend):
    name = "rapl"

    @classmethod
    def discover(cls, root: str = POWERCAP_ROOT) -> list[EnergySource]:
        root_path = Path(root)
        if not root_path.is_dir():
            return []
        sources: list[EnergySource] = []
        seen: set[str] = set()
        zones = sorted(
            entry
            for entry in root_path.iterdir()
            if entry.is_dir() and "rapl" in entry.name.lower()
        )
        for zone in zones:
            energy = zone / "energy_uj"
            name_file = zone / "name"
            if not energy.exists() or not name_file.exists():
                continue
            try:
                int(energy.read_text().strip())
            except (OSError, ValueError):
                continue
            name = name_file.read_text().strip()
            device = name if name not in seen else f"{name}:{zone.name}"
            seen.add(device)
            sources.append(
                RaplCounter(
                    _domain_for(name), device, str(energy), _read_max_joules(zone)
                )
            )
        return sources
