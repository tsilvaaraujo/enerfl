from enerfl.energy import Domain, Method, NvmlBackend
from enerfl.energy.backends import nvml as nvml_backend


class FakeNvmlError(Exception):
    pass


class FakeDevice:
    def __init__(self, energy_mj=None, power_mw=None):
        self.energy_mj = energy_mj
        self.power_mw = power_mw


class FakeNvml:
    def __init__(self, devices, init_raises=False, count_raises=False):
        self._devices = devices
        self._init_raises = init_raises
        self._count_raises = count_raises
        self.live = 0

    def nvmlInit(self):
        if self._init_raises:
            raise FakeNvmlError("init failed")
        self.live += 1

    def nvmlShutdown(self):
        self.live -= 1

    def nvmlDeviceGetCount(self):
        if self._count_raises:
            raise FakeNvmlError("count failed")
        return len(self._devices)

    def nvmlDeviceGetHandleByIndex(self, index):
        return self._devices[index]

    def nvmlDeviceGetTotalEnergyConsumption(self, handle):
        if handle.energy_mj is None:
            raise FakeNvmlError("energy not supported")
        return handle.energy_mj

    def nvmlDeviceGetPowerUsage(self, handle):
        if handle.power_mw is None:
            raise FakeNvmlError("power not supported")
        return handle.power_mw


def test_prefers_energy_counter_when_supported():
    nvml = FakeNvml([FakeDevice(energy_mj=5_000_000, power_mw=250_000)])
    (source,) = NvmlBackend.discover(nvml=nvml)
    assert source.method is Method.COUNTER
    assert source.domain is Domain.GPU
    assert source.device == "gpu0"
    assert source.read() == 5000.0
    assert source.max_joules is None


def test_falls_back_to_power_without_energy_counter():
    nvml = FakeNvml([FakeDevice(energy_mj=None, power_mw=90_000)])
    (source,) = NvmlBackend.discover(nvml=nvml)
    assert source.method is Method.POWER
    assert source.read() == 90.0


def test_device_without_energy_or_power_is_skipped():
    nvml = FakeNvml([FakeDevice(energy_mj=None, power_mw=None)])
    assert NvmlBackend.discover(nvml=nvml) == []


def test_multiple_gpus_get_distinct_devices():
    nvml = FakeNvml(
        [FakeDevice(energy_mj=1_000), FakeDevice(energy_mj=2_000)]
    )
    devices = [s.device for s in NvmlBackend.discover(nvml=nvml)]
    assert devices == ["gpu0", "gpu1"]


def test_discovery_keeps_nvml_initialized_until_sources_close():
    nvml = FakeNvml(
        [FakeDevice(energy_mj=1_000), FakeDevice(power_mw=2_000)]
    )
    sources = NvmlBackend.discover(nvml=nvml)
    assert nvml.live == len(sources)
    for source in sources:
        source.close()
    assert nvml.live == 0


def test_no_devices_releases_initialization():
    nvml = FakeNvml([])
    assert NvmlBackend.discover(nvml=nvml) == []
    assert nvml.live == 0


def test_failed_init_returns_no_sources():
    nvml = FakeNvml([FakeDevice(energy_mj=1_000)], init_raises=True)
    assert NvmlBackend.discover(nvml=nvml) == []
    assert nvml.live == 0


def test_failed_count_releases_initialization():
    nvml = FakeNvml([FakeDevice(energy_mj=1_000)], count_raises=True)
    assert NvmlBackend.discover(nvml=nvml) == []
    assert nvml.live == 0


def test_returns_empty_without_pynvml(monkeypatch):
    monkeypatch.setattr(nvml_backend, "_import_nvml", lambda: None)
    assert NvmlBackend.discover() == []


def test_counter_read_tracks_the_current_value():
    device = FakeDevice(energy_mj=1_000)
    nvml = FakeNvml([device])
    (source,) = NvmlBackend.discover(nvml=nvml)
    assert source.read() == 1.0
    device.energy_mj = 7_500
    assert source.read() == 7.5
