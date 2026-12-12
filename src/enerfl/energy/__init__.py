from .accumulator import EnergyAccumulator, SourceEnergy
from .backend import Backend, discover_all
from .backends.amdsmi import AmdsmiBackend
from .backends.hwmon import HwmonBackend
from .backends.model import ModelBackend, ModelPowerMeter, ModelSpec
from .backends.null import NullBackend
from .backends.nvml import NvmlBackend
from .backends.pm_counters import PmCountersBackend
from .backends.rapl import RaplBackend
from .lock import AlreadyRecording, MachineLock, default_lock_path
from .recorder import EnergyRecorder
from .sampler import Sampler
from .types import Domain, EnergyCounter, EnergySource, Method, PowerMeter
from .writer import TimeSeriesWriter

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
    "TimeSeriesWriter",
    "EnergyRecorder",
    "MachineLock",
    "AlreadyRecording",
    "default_lock_path",
    "Backend",
    "NullBackend",
    "RaplBackend",
    "HwmonBackend",
    "PmCountersBackend",
    "NvmlBackend",
    "AmdsmiBackend",
    "ModelBackend",
    "ModelPowerMeter",
    "ModelSpec",
    "discover_all",
    "discover_default",
    "DEFAULT_BACKENDS",
]
