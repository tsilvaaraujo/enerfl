from enerfl.energy import (
    Domain,
    EnergyAccumulator,
    Method,
    ModelBackend,
    ModelPowerMeter,
    ModelSpec,
)


def test_constant_full_tdp_without_a_utilization_provider():
    meter = ModelPowerMeter(Domain.CPU, "cpu0", 280.0)
    assert meter.method is Method.MODEL
    assert meter.read() == 280.0


def test_power_scales_linearly_with_utilization():
    util = 0.25
    meter = ModelPowerMeter(Domain.GPU, "gpu0", 400.0, utilization=lambda: util)
    assert meter.read() == 100.0
    util = 0.5
    assert meter.read() == 200.0


def test_idle_fraction_sets_a_floor_at_zero_utilization():
    meter = ModelPowerMeter(
        Domain.CPU, "cpu0", 200.0, utilization=lambda: 0.0, idle_fraction=0.3
    )
    assert meter.read() == 60.0


def test_idle_fraction_reaches_full_tdp_at_full_utilization():
    meter = ModelPowerMeter(
        Domain.CPU, "cpu0", 200.0, utilization=lambda: 1.0, idle_fraction=0.3
    )
    assert meter.read() == 200.0


def test_utilization_is_clamped_to_the_unit_interval():
    over = ModelPowerMeter(Domain.CPU, "cpu0", 100.0, utilization=lambda: 1.5)
    under = ModelPowerMeter(Domain.CPU, "cpu0", 100.0, utilization=lambda: -0.4)
    assert over.read() == 100.0
    assert under.read() == 0.0


def test_energy_is_power_times_time_through_the_accumulator():
    meter = ModelPowerMeter(Domain.CPU, "cpu0", 150.0)
    acc = EnergyAccumulator([meter])
    acc.observe(0.0, [meter.read()])
    acc.observe(10.0, [meter.read()])
    assert acc.total_joules() == 1500.0
    (energy,) = acc.snapshot()
    assert energy.method is Method.MODEL


def test_backend_builds_one_meter_per_spec():
    specs = [
        ModelSpec(Domain.CPU, "cpu0", 280.0),
        ModelSpec(Domain.DRAM, "dram0", 40.0, min_interval_s=2.0),
    ]
    sources = ModelBackend.discover(specs=specs)
    assert [s.device for s in sources] == ["cpu0", "dram0"]
    assert sources[0].read() == 280.0
    assert sources[1].read() == 40.0
    assert sources[1].min_interval_s == 2.0
    assert all(s.method is Method.MODEL for s in sources)


def test_backend_without_specs_discovers_nothing():
    assert ModelBackend.discover() == []
    assert ModelBackend.discover(specs=[]) == []
