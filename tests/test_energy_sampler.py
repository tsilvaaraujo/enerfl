import threading

from enerfl._safe import failure_sites, reset_failures
from enerfl.energy import Domain, EnergyCounter, PowerMeter, Sampler


def clock_from(times):
    it = iter(times)
    return lambda: next(it)


class ScriptedCounter(EnergyCounter):
    def __init__(self, values, device="package-0", **kwargs):
        super().__init__(Domain.CPU, device, min_interval_s=0.001, **kwargs)
        self._values = iter(values)

    def read(self):
        return next(self._values)


class ConstantPower(PowerMeter):
    def __init__(self, watts, device="accel0"):
        super().__init__(Domain.GPU, device, min_interval_s=0.0)
        self._watts = watts
        self.reads = 0

    def read(self):
        self.reads += 1
        return self._watts


def test_sample_once_accumulates_counter_differences():
    counter = ScriptedCounter([100.0, 150.0, 230.0])
    s = Sampler([counter], clock=clock_from([0.0, 1.0, 2.0]))
    s.sample_once()
    s.sample_once()
    s.sample_once()
    assert s.total_joules() == 130.0
    assert s.ticks == 3


def test_snapshot_reports_per_source_energy():
    counter = ScriptedCounter([1000.0, 1500.0])
    power = ConstantPower(50.0)
    s = Sampler([counter, power], clock=clock_from([0.0, 2.0]))
    s.sample_once()
    s.sample_once()
    snap = {(e.domain, e.device): e.joules for e in s.snapshot()}
    assert snap[(Domain.CPU, "package-0")] == 500.0
    assert snap[(Domain.GPU, "accel0")] == 100.0


def test_a_failing_source_does_not_stop_the_others():
    reset_failures()
    good = ScriptedCounter([100.0, 140.0])

    class Bad(EnergyCounter):
        def read(self):
            raise RuntimeError("boom")

    bad = Bad(Domain.GPU, "accel0", min_interval_s=0.001)
    s = Sampler([good, bad], clock=clock_from([0.0, 1.0]))
    s.sample_once()
    s.sample_once()
    assert s.total_joules() == 40.0
    assert failure_sites().get("energy.sample.accel0") == 2


def test_stop_takes_a_final_tail_sample():
    counter = ScriptedCounter([100.0, 150.0])
    s = Sampler([counter], clock=clock_from([0.0, 1.0]))
    s.sample_once()
    s.stop()
    assert s.total_joules() == 50.0
    assert s.ticks == 2


def test_background_thread_samples_until_stopped():
    reached = threading.Event()

    class Pinger(PowerMeter):
        def __init__(self):
            super().__init__(Domain.GPU, "accel0", min_interval_s=0.0)
            self.n = 0

        def read(self):
            self.n += 1
            if self.n >= 3:
                reached.set()
            return 100.0

    s = Sampler([Pinger()], interval_s=0.0)
    s.start()
    assert reached.wait(2.0)
    s.stop()
    assert s.ticks >= 3
    assert s.total_joules() >= 0.0


def test_context_manager_starts_and_stops():
    power = ConstantPower(100.0)
    with Sampler([power], interval_s=0.0) as s:
        assert s._thread is not None
    assert s._thread is None
    assert power.reads >= 1
