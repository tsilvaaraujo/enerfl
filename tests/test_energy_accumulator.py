import pytest

from enerfl.energy import Domain, EnergyCounter, Method, PowerMeter
from enerfl.energy.accumulator import EnergyAccumulator, _counter_delta


class Counter(EnergyCounter):
    def read(self) -> float:
        return 0.0


class Power(PowerMeter):
    def read(self) -> float:
        return 0.0


def counter(max_joules=None):
    return Counter(Domain.CPU, "package-0", min_interval_s=0.001, max_joules=max_joules)


def power():
    return Power(Domain.GPU, "accel0", min_interval_s=0.006)


def test_counter_delta_is_plain_difference_when_increasing():
    assert _counter_delta(100.0, 250.0, None) == 150.0


def test_counter_delta_corrects_a_single_wraparound():
    assert _counter_delta(900.0, 100.0, 1000.0) == 200.0


def test_counter_delta_without_range_treats_decrease_as_reset():
    assert _counter_delta(500.0, 10.0, None) == 0.0


def test_first_reading_only_sets_the_baseline():
    acc = EnergyAccumulator([counter()])
    acc.observe(0.0, [100.0])
    assert acc.total_joules() == 0.0


def test_counter_accumulates_differences():
    acc = EnergyAccumulator([counter()])
    for t, v in [(0.0, 100.0), (1.0, 150.0), (2.0, 230.0)]:
        acc.observe(t, [v])
    assert acc.total_joules() == 130.0


def test_counter_wraparound_is_handled():
    acc = EnergyAccumulator([counter(max_joules=1000.0)])
    acc.observe(0.0, [900.0])
    acc.observe(1.0, [100.0])
    assert acc.total_joules() == 200.0


def test_counter_reset_without_range_does_not_go_negative():
    acc = EnergyAccumulator([counter()])
    acc.observe(0.0, [500.0])
    acc.observe(1.0, [10.0])
    acc.observe(2.0, [40.0])
    assert acc.total_joules() == 30.0


def test_constant_power_integrates_to_power_times_time():
    acc = EnergyAccumulator([power()])
    for t in (0.0, 1.0, 2.0):
        acc.observe(t, [100.0])
    assert acc.total_joules() == pytest.approx(200.0)


def test_varying_power_uses_the_trapezoidal_mean():
    acc = EnergyAccumulator([power()])
    acc.observe(0.0, [0.0])
    acc.observe(1.0, [100.0])
    acc.observe(2.0, [100.0])
    assert acc.total_joules() == pytest.approx(150.0)


def test_power_ignores_non_positive_time_steps():
    acc = EnergyAccumulator([power()])
    acc.observe(1.0, [100.0])
    acc.observe(1.0, [100.0])
    acc.observe(0.5, [100.0])
    assert acc.total_joules() == 0.0


def test_sources_are_accumulated_independently():
    c, p = counter(), power()
    acc = EnergyAccumulator([c, p])
    acc.observe(0.0, [1000.0, 50.0])
    acc.observe(2.0, [1500.0, 50.0])
    snap = {(s.domain, s.device): s.joules for s in acc.snapshot()}
    assert snap[(Domain.CPU, "package-0")] == 500.0
    assert snap[(Domain.GPU, "accel0")] == pytest.approx(100.0)


def test_observe_rejects_wrong_number_of_values():
    acc = EnergyAccumulator([counter(), power()])
    with pytest.raises(ValueError):
        acc.observe(0.0, [1.0])


def test_snapshot_reports_source_identity_and_method():
    acc = EnergyAccumulator([counter(), power()])
    acc.observe(0.0, [0.0, 10.0])
    acc.observe(1.0, [0.0, 10.0])
    methods = {(s.domain, s.device): s.method for s in acc.snapshot()}
    assert methods[(Domain.CPU, "package-0")] is Method.COUNTER
    assert methods[(Domain.GPU, "accel0")] is Method.POWER
