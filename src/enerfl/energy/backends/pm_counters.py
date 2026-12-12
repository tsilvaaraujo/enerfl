from pathlib import Path

from ..backend import Backend
from ..types import Domain, EnergyCounter, EnergySource, PowerMeter

PM_COUNTERS_ROOT = "/sys/cray/pm_counters"
_DEFAULT_INTERVAL_S = 0.1


def _first_number(text: str) -> float:
    return float(text.split()[0])


def _read_value(path: str) -> float:
    return _first_number(Path(path).read_text())


def _readable_value(path: Path) -> bool:
    try:
        _first_number(path.read_text())
    except (OSError, ValueError, IndexError):
        return False
    return True


def _domain_for(stem: str) -> Domain:
    lowered = stem.lower()
    if lowered.startswith("cpu"):
        return Domain.CPU
    if lowered.startswith("mem"):
        return Domain.DRAM
    if lowered.startswith("accel") or lowered.startswith("gpu"):
        return Domain.GPU
    return Domain.NODE


def _stem(name: str, suffix: str) -> str | None:
    if name == suffix:
        return ""
    if name.endswith(f"_{suffix}"):
        return name[: -len(suffix) - 1]
    return None


def _scan_interval(root: Path) -> float:
    try:
        hz = _first_number((root / "raw_scan_hz").read_text())
    except (OSError, ValueError, IndexError):
        return _DEFAULT_INTERVAL_S
    if hz > 0:
        return 1.0 / hz
    return _DEFAULT_INTERVAL_S


class PmCountersEnergyCounter(EnergyCounter):
    def __init__(
        self, domain: Domain, device: str, path: str, min_interval_s: float
    ) -> None:
        super().__init__(domain, device, min_interval_s=min_interval_s, max_joules=None)
        self._path = path

    def read(self) -> float:
        return _read_value(self._path)


class PmCountersPowerMeter(PowerMeter):
    def __init__(
        self, domain: Domain, device: str, path: str, min_interval_s: float
    ) -> None:
        super().__init__(domain, device, min_interval_s=min_interval_s)
        self._path = path

    def read(self) -> float:
        return _read_value(self._path)


class PmCountersBackend(Backend):
    name = "pm_counters"

    @classmethod
    def discover(cls, root: str = PM_COUNTERS_ROOT) -> list[EnergySource]:
        root_path = Path(root)
        if not root_path.is_dir():
            return []
        interval = _scan_interval(root_path)
        sources: list[EnergySource] = []
        covered: set[str] = set()
        for path in sorted(root_path.glob("*energy")):
            stem = _stem(path.name, "energy")
            if stem is None or not _readable_value(path):
                continue
            covered.add(stem)
            sources.append(
                PmCountersEnergyCounter(
                    _domain_for(stem), stem or "node", str(path), interval
                )
            )
        for path in sorted(root_path.glob("*power")):
            stem = _stem(path.name, "power")
            if stem is None or stem in covered or not _readable_value(path):
                continue
            sources.append(
                PmCountersPowerMeter(
                    _domain_for(stem), stem or "node", str(path), interval
                )
            )
        return sources
