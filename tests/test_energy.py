import pytest

from enerfl._safe import failure_sites, reset_failures
from enerfl.energy import (
    Backend,
    Domain,
    EnergyCounter,
    EnergySource,
    Method,
    NullBackend,
    PowerMeter,
    discover_all,
    discover_default,
)


class FakeCounter(EnergyCounter):
    def __init__(self, value: float = 0.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.value = value

    def read(self) -> float:
        return self.value


class FakePower(PowerMeter):
    def __init__(self, value: float = 0.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.value = value

    def read(self) -> float:
        return self.value


def test_counter_carries_metadata_and_reads_joules():
    c = FakeCounter(
        value=1234.5,
        domain=Domain.CPU,
        device="package-0",
        min_interval_s=0.001,
        max_joules=2.0**32,
    )
    assert c.method is Method.COUNTER
    assert c.domain is Domain.CPU
    assert c.device == "package-0"
    assert c.min_interval_s == 0.001
    assert c.max_joules == 2.0**32
    assert c.read() == 1234.5


def test_power_meter_has_no_wraparound_and_reads_watts():
    p = FakePower(
        value=90.0,
        domain=Domain.GPU,
        device="accel2",
        min_interval_s=0.006,
    )
    assert p.method is Method.POWER
    assert p.max_joules is None
    assert p.read() == 90.0


def test_source_base_classes_cannot_be_instantiated():
    for cls in (EnergySource, EnergyCounter, PowerMeter):
        with pytest.raises(TypeError):
            cls(domain=Domain.NODE, device="node", min_interval_s=1.0)


def test_null_backend_and_default_discovery_are_empty():
    assert NullBackend.name == "null"
    assert NullBackend.discover() == []
    assert discover_default() == []


def test_discover_all_concatenates_sources_from_backends():
    a = FakeCounter(domain=Domain.CPU, device="package-0", min_interval_s=0.001)
    b = FakePower(domain=Domain.GPU, device="accel0", min_interval_s=0.006)

    class BackendA(Backend):
        name = "a"

        @classmethod
        def discover(cls):
            return [a]

    class BackendB(Backend):
        name = "b"

        @classmethod
        def discover(cls):
            return [b]

    assert discover_all([BackendA, BackendB]) == [a, b]


def test_discover_all_isolates_a_failing_backend():
    reset_failures()
    good = FakeCounter(domain=Domain.CPU, device="package-0", min_interval_s=0.001)

    class Exploding(Backend):
        name = "boom"

        @classmethod
        def discover(cls):
            raise RuntimeError("probe failed")

    class Working(Backend):
        name = "ok"

        @classmethod
        def discover(cls):
            return [good]

    sources = discover_all([Exploding, Working])

    assert sources == [good]
    assert failure_sites().get("energy.discover.boom") == 1
