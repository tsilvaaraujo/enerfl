from ..backend import Backend
from ..types import Domain, EnergyCounter, EnergySource, PowerMeter

_MILLI = 1000.0


def _import_nvml():
    try:
        import pynvml
    except ImportError:
        return None
    return pynvml


def _supports(nvml, handle, call) -> bool:
    try:
        call(nvml, handle)
    except Exception:
        return False
    return True


def _read_energy(nvml, handle) -> float:
    return nvml.nvmlDeviceGetTotalEnergyConsumption(handle)


def _read_power(nvml, handle) -> float:
    return nvml.nvmlDeviceGetPowerUsage(handle)


class NvmlEnergyCounter(EnergyCounter):
    def __init__(self, device: str, nvml, handle) -> None:
        super().__init__(Domain.GPU, device, min_interval_s=0.01, max_joules=None)
        self._nvml = nvml
        self._handle = handle
        self._nvml.nvmlInit()

    def read(self) -> float:
        return _read_energy(self._nvml, self._handle) / _MILLI

    def close(self) -> None:
        self._nvml.nvmlShutdown()


class NvmlPowerMeter(PowerMeter):
    def __init__(self, device: str, nvml, handle) -> None:
        super().__init__(Domain.GPU, device, min_interval_s=0.1)
        self._nvml = nvml
        self._handle = handle
        self._nvml.nvmlInit()

    def read(self) -> float:
        return _read_power(self._nvml, self._handle) / _MILLI

    def close(self) -> None:
        self._nvml.nvmlShutdown()


def _make_source(nvml, index: int) -> EnergySource | None:
    try:
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
    except Exception:
        return None
    device = f"gpu{index}"
    if _supports(nvml, handle, _read_energy):
        return NvmlEnergyCounter(device, nvml, handle)
    if _supports(nvml, handle, _read_power):
        return NvmlPowerMeter(device, nvml, handle)
    return None


class NvmlBackend(Backend):
    name = "nvml"

    @classmethod
    def discover(cls, nvml=None) -> list[EnergySource]:
        nvml = nvml if nvml is not None else _import_nvml()
        if nvml is None:
            return []
        try:
            nvml.nvmlInit()
        except Exception:
            return []
        try:
            count = nvml.nvmlDeviceGetCount()
        except Exception:
            nvml.nvmlShutdown()
            return []
        sources: list[EnergySource] = []
        for index in range(count):
            source = _make_source(nvml, index)
            if source is not None:
                sources.append(source)
        nvml.nvmlShutdown()
        return sources
