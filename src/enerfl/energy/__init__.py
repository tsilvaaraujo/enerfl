from .accumulator import EnergyAccumulator, SourceEnergy
from .backend import Backend, discover_all
from .backends.amdsmi import AmdsmiBackend
from .backends.hwmon import HwmonBackend
from .backends.model import ModelBackend, ModelPowerMeter, ModelSpec
from .backends.null import NullBackend
from .backends.nvml import NvmlBackend
from .backends.pm_counters import PmCountersBackend
from .backends.rapl import RaplBackend
from .events import PhaseLogWriter
from .lock import AlreadyRecording, MachineLock, default_lock_path
from .recorder import EnergyRecorder
from .sampler import Sampler
from .selection import AUTOMATIC_BACKENDS, select_sources
from .types import Domain, EnergyCounter, EnergySource, Method, PowerMeter
from .writer import TimeSeriesWriter


def discover_default() -> list[EnergySource]:
    return select_sources(AUTOMATIC_BACKENDS)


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
    "PhaseLogWriter",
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
    "select_sources",
    "AUTOMATIC_BACKENDS",
]
