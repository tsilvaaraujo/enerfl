from ..backend import Backend
from ..types import Domain, EnergyCounter, EnergySource, PowerMeter

_MICRO = 1_000_000.0
_MISSING = ("N/A", None)


def _import_amdsmi():
    try:
        import amdsmi
    except ImportError:
        return None
    return amdsmi


class _Session:
    def __init__(self, amdsmi) -> None:
        self._amdsmi = amdsmi
        self._refs = 0

    def acquire(self) -> None:
        if self._refs == 0:
            self._amdsmi.amdsmi_init()
        self._refs += 1

    def release(self) -> None:
        if self._refs == 0:
            return
        self._refs -= 1
        if self._refs == 0:
            self._amdsmi.amdsmi_shut_down()


def _energy_joules(amdsmi, handle) -> float:
    info = amdsmi.amdsmi_get_energy_count(handle)
    count = info.get("energy_accumulator")
    if count is None:
        count = info["power"]
    resolution = info.get("counter_resolution", 1.0)
    return count * resolution / _MICRO


def _power_watts(amdsmi, handle) -> float:
    info = amdsmi.amdsmi_get_power_info(handle)
    for key in ("current_socket_power", "average_socket_power", "socket_power"):
        value = info.get(key)
        if value not in _MISSING:
            return float(value)
    raise ValueError("no usable socket power")


def _supports(amdsmi, handle, read) -> bool:
    try:
        read(amdsmi, handle)
    except Exception:
        return False
    return True


class AmdsmiEnergyCounter(EnergyCounter):
    def __init__(self, device: str, session: _Session, amdsmi, handle) -> None:
        super().__init__(Domain.GPU, device, min_interval_s=0.001, max_joules=None)
        self._session = session
        self._amdsmi = amdsmi
        self._handle = handle
        self._session.acquire()

    def read(self) -> float:
        return _energy_joules(self._amdsmi, self._handle)

    def close(self) -> None:
        self._session.release()


class AmdsmiPowerMeter(PowerMeter):
    def __init__(self, device: str, session: _Session, amdsmi, handle) -> None:
        super().__init__(Domain.GPU, device, min_interval_s=0.01)
        self._session = session
        self._amdsmi = amdsmi
        self._handle = handle
        self._session.acquire()

    def read(self) -> float:
        return _power_watts(self._amdsmi, self._handle)

    def close(self) -> None:
        self._session.release()


def _make_source(amdsmi, session: _Session, handle, index: int) -> EnergySource | None:
    device = f"gpu{index}"
    if _supports(amdsmi, handle, _energy_joules):
        return AmdsmiEnergyCounter(device, session, amdsmi, handle)
    if _supports(amdsmi, handle, _power_watts):
        return AmdsmiPowerMeter(device, session, amdsmi, handle)
    return None


class AmdsmiBackend(Backend):
    name = "amdsmi"

    @classmethod
    def discover(cls, amdsmi=None) -> list[EnergySource]:
        amdsmi = amdsmi if amdsmi is not None else _import_amdsmi()
        if amdsmi is None:
            return []
        session = _Session(amdsmi)
        try:
            session.acquire()
        except Exception:
            return []
        try:
            handles = amdsmi.amdsmi_get_processor_handles()
        except Exception:
            session.release()
            return []
        sources: list[EnergySource] = []
        for index, handle in enumerate(handles):
            source = _make_source(amdsmi, session, handle, index)
            if source is not None:
                sources.append(source)
        session.release()
        return sources
