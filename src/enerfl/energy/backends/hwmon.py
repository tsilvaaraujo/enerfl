from pathlib import Path

from ..backend import Backend
from ..types import Domain, EnergyCounter, EnergySource, PowerMeter

HWMON_ROOT = "/sys/class/hwmon"
_MICRO = 1_000_000.0


def _read_text(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _readable_int(path: Path) -> bool:
    try:
        int(path.read_text().strip())
    except (OSError, ValueError):
        return False
    return True


def _domain_for(text: str) -> Domain:
    lowered = text.lower()
    if "dram" in lowered or "mem" in lowered:
        return Domain.DRAM
    if "gpu" in lowered or "accel" in lowered:
        return Domain.GPU
    if any(key in lowered for key in ("core", "socket", "package", "cpu", "soc")):
        return Domain.CPU
    return Domain.NODE


def _unique(label: str, seen: set[str]) -> str:
    device = label
    suffix = 2
    while device in seen:
        device = f"{label}#{suffix}"
        suffix += 1
    seen.add(device)
    return device


class HwmonEnergyCounter(EnergyCounter):
    def __init__(self, domain: Domain, device: str, path: str) -> None:
        super().__init__(domain, device, min_interval_s=0.001, max_joules=None)
        self._path = path

    def read(self) -> float:
        return int(Path(self._path).read_text().strip()) / _MICRO


class HwmonPowerMeter(PowerMeter):
    def __init__(self, domain: Domain, device: str, path: str) -> None:
        super().__init__(domain, device, min_interval_s=1.0)
        self._path = path

    def read(self) -> float:
        return int(Path(self._path).read_text().strip()) / _MICRO


def _channel_label(chip: Path, base: str, chip_name: str) -> str:
    label = _read_text(chip / f"{base}_label")
    if label:
        return label
    return f"{chip_name or chip.name}:{base}"


def _power_files(chip: Path) -> dict[str, Path]:
    chosen: dict[str, Path] = {}
    for path in sorted(chip.glob("power*_input")) + sorted(chip.glob("power*_average")):
        base = path.name.rsplit("_", 1)[0]
        chosen.setdefault(base, path)
    return chosen


class HwmonBackend(Backend):
    name = "hwmon"

    @classmethod
    def discover(cls, root: str = HWMON_ROOT) -> list[EnergySource]:
        root_path = Path(root)
        if not root_path.is_dir():
            return []
        sources: list[EnergySource] = []
        seen: set[str] = set()
        for chip in sorted(p for p in root_path.iterdir() if p.is_dir()):
            chip_name = _read_text(chip / "name")
            for energy in sorted(chip.glob("energy*_input")):
                if not _readable_int(energy):
                    continue
                base = energy.name.rsplit("_", 1)[0]
                label = _channel_label(chip, base, chip_name)
                device = _unique(label, seen)
                sources.append(
                    HwmonEnergyCounter(
                        _domain_for(f"{label} {chip_name}"), device, str(energy)
                    )
                )
            for base, power in sorted(_power_files(chip).items()):
                if not _readable_int(power):
                    continue
                label = _channel_label(chip, base, chip_name)
                device = _unique(label, seen)
                sources.append(
                    HwmonPowerMeter(
                        _domain_for(f"{label} {chip_name}"), device, str(power)
                    )
                )
        return sources
