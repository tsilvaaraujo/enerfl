from enerfl.energy import AmdsmiBackend, Domain, Method
from enerfl.energy.backends import amdsmi as amdsmi_backend


class FakeAmdsmiError(Exception):
    pass


class FakeDevice:
    def __init__(self, energy=None, power=None):
        self.energy = energy
        self.power = power


class FakeAmdsmi:
    def __init__(self, devices, init_raises=False, handles_raises=False):
        self._devices = devices
        self._init_raises = init_raises
        self._handles_raises = handles_raises
        self.live = 0
        self.inits = 0
        self.shutdowns = 0

    def amdsmi_init(self):
        if self._init_raises:
            raise FakeAmdsmiError("init failed")
        self.inits += 1
        self.live += 1

    def amdsmi_shut_down(self):
        self.shutdowns += 1
        self.live -= 1

    def amdsmi_get_processor_handles(self):
        if self._handles_raises:
            raise FakeAmdsmiError("handles failed")
        return list(self._devices)

    def amdsmi_get_energy_count(self, handle):
        if handle.energy is None:
            raise FakeAmdsmiError("no energy driver")
        return handle.energy

    def amdsmi_get_power_info(self, handle):
        if handle.power is None:
            raise FakeAmdsmiError("no power")
        return handle.power


def test_prefers_energy_counter_with_accumulator_and_resolution():
    device = FakeDevice(
        energy={"energy_accumulator": 2_000_000, "counter_resolution": 15.3}
    )
    nvml = FakeAmdsmi([device])
    (source,) = AmdsmiBackend.discover(amdsmi=nvml)
    assert source.method is Method.COUNTER
    assert source.domain is Domain.GPU
    assert source.device == "gpu0"
    assert source.read() == 2_000_000 * 15.3 / 1_000_000
    assert source.max_joules is None


def test_legacy_power_key_is_accepted_for_the_accumulator():
    device = FakeDevice(energy={"power": 1_000_000, "counter_resolution": 1.0})
    (source,) = AmdsmiBackend.discover(amdsmi=FakeAmdsmi([device]))
    assert source.read() == 1.0


def test_falls_back_to_average_socket_power():
    device = FakeDevice(
        power={"current_socket_power": "N/A", "average_socket_power": 300}
    )
    (source,) = AmdsmiBackend.discover(amdsmi=FakeAmdsmi([device]))
    assert source.method is Method.POWER
    assert source.read() == 300.0


def test_current_socket_power_is_used_when_present():
    device = FakeDevice(
        power={"current_socket_power": 420, "average_socket_power": 300}
    )
    (source,) = AmdsmiBackend.discover(amdsmi=FakeAmdsmi([device]))
    assert source.read() == 420.0


def test_device_without_energy_or_power_is_skipped():
    device = FakeDevice(power={"current_socket_power": "N/A", "average_socket_power": "N/A"})
    assert AmdsmiBackend.discover(amdsmi=FakeAmdsmi([device])) == []


def test_multiple_gcds_get_distinct_devices():
    devices = [
        FakeDevice(energy={"energy_accumulator": 1, "counter_resolution": 1.0}),
        FakeDevice(energy={"energy_accumulator": 2, "counter_resolution": 1.0}),
    ]
    names = [s.device for s in AmdsmiBackend.discover(amdsmi=FakeAmdsmi(devices))]
    assert names == ["gpu0", "gpu1"]


def test_init_once_and_shutdown_after_all_sources_close():
    devices = [
        FakeDevice(energy={"energy_accumulator": 1, "counter_resolution": 1.0}),
        FakeDevice(power={"average_socket_power": 90}),
    ]
    amdsmi = FakeAmdsmi(devices)
    sources = AmdsmiBackend.discover(amdsmi=amdsmi)
    assert amdsmi.inits == 1
    assert amdsmi.live == 1
    assert amdsmi.shutdowns == 0
    for source in sources:
        source.close()
    assert amdsmi.inits == 1
    assert amdsmi.shutdowns == 1
    assert amdsmi.live == 0


def test_no_devices_releases_initialization():
    amdsmi = FakeAmdsmi([])
    assert AmdsmiBackend.discover(amdsmi=amdsmi) == []
    assert amdsmi.live == 0
    assert amdsmi.shutdowns == 1


def test_failed_init_returns_no_sources():
    amdsmi = FakeAmdsmi(
        [FakeDevice(energy={"energy_accumulator": 1, "counter_resolution": 1.0})],
        init_raises=True,
    )
    assert AmdsmiBackend.discover(amdsmi=amdsmi) == []
    assert amdsmi.live == 0


def test_failed_handle_enumeration_releases_initialization():
    amdsmi = FakeAmdsmi(
        [FakeDevice(energy={"energy_accumulator": 1, "counter_resolution": 1.0})],
        handles_raises=True,
    )
    assert AmdsmiBackend.discover(amdsmi=amdsmi) == []
    assert amdsmi.live == 0
    assert amdsmi.shutdowns == 1


def test_returns_empty_without_amdsmi(monkeypatch):
    monkeypatch.setattr(amdsmi_backend, "_import_amdsmi", lambda: None)
    assert AmdsmiBackend.discover() == []


def test_counter_read_tracks_the_current_value():
    device = FakeDevice(energy={"energy_accumulator": 1_000_000, "counter_resolution": 1.0})
    (source,) = AmdsmiBackend.discover(amdsmi=FakeAmdsmi([device]))
    assert source.read() == 1.0
    device.energy = {"energy_accumulator": 5_000_000, "counter_resolution": 1.0}
    assert source.read() == 5.0
