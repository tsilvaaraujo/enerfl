from enerfl._safe import failure_sites, reset_failures
from enerfl.energy import (
    AmdsmiBackend,
    Backend,
    Domain,
    HwmonBackend,
    ModelBackend,
    NullBackend,
    NvmlBackend,
    PmCountersBackend,
    PowerMeter,
    RaplBackend,
    select_sources,
)
from enerfl.energy.selection import AUTOMATIC_BACKENDS


class FakePower(PowerMeter):
    def __init__(self, domain, device):
        super().__init__(domain, device, min_interval_s=1.0)

    def read(self):
        return 0.0


def backend_with(name, sources):
    class _Backend(Backend):
        pass

    _Backend.name = name
    _Backend.discover = classmethod(lambda cls: list(sources))
    return _Backend


def test_non_overlapping_domains_are_all_kept_in_backend_order():
    gpu = FakePower(Domain.GPU, "gpu0")
    cpu = FakePower(Domain.CPU, "cpu0")
    a = backend_with("gpu_backend", [gpu])
    b = backend_with("cpu_backend", [cpu])
    assert select_sources([a, b]) == [gpu, cpu]


def test_higher_priority_backend_wins_a_shared_domain():
    winner = FakePower(Domain.GPU, "gpu0")
    loser = FakePower(Domain.GPU, "card0")
    high = backend_with("vendor", [winner])
    low = backend_with("generic", [loser])
    assert select_sources([high, low]) == [winner]


def test_winner_keeps_all_its_sources_in_the_shared_domain():
    gpus = [FakePower(Domain.GPU, f"gpu{i}") for i in range(8)]
    hwmon_gpu = FakePower(Domain.GPU, "card0")
    vendor = backend_with("vendor", gpus)
    generic = backend_with("generic", [hwmon_gpu])
    assert select_sources([vendor, generic]) == gpus


def test_losing_backend_still_contributes_its_other_domains():
    vendor_gpu = FakePower(Domain.GPU, "gpu0")
    generic_gpu = FakePower(Domain.GPU, "card0")
    generic_cpu = FakePower(Domain.CPU, "cpu0")
    vendor = backend_with("vendor", [vendor_gpu])
    generic = backend_with("generic", [generic_gpu, generic_cpu])
    assert select_sources([vendor, generic]) == [vendor_gpu, generic_cpu]


def test_a_failing_backend_is_isolated():
    reset_failures()
    good = FakePower(Domain.CPU, "cpu0")

    class Exploding(Backend):
        name = "boom"

        @classmethod
        def discover(cls):
            raise RuntimeError("probe failed")

    working = backend_with("ok", [good])
    assert select_sources([Exploding, working]) == [good]
    assert failure_sites().get("energy.discover.boom") == 1


def test_automatic_backends_order_puts_gpu_libraries_first():
    assert AUTOMATIC_BACKENDS == (
        AmdsmiBackend,
        NvmlBackend,
        PmCountersBackend,
        RaplBackend,
        HwmonBackend,
    )


def test_automatic_selection_excludes_configured_only_backends():
    assert NullBackend not in AUTOMATIC_BACKENDS
    assert ModelBackend not in AUTOMATIC_BACKENDS
