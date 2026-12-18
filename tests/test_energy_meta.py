import json

from enerfl import _safe
from enerfl.energy import Domain, EnergyCounter, EnergyRecorder, PowerMeter
from enerfl.energy.meta import build_meta, peak_rss_bytes, source_meta

ONE_S_NS = 1_000_000_000


def clock_from(values):
    it = iter(values)
    return lambda: next(it)


class ScriptedCounter(EnergyCounter):
    def __init__(self, values):
        super().__init__(Domain.CPU, "package-0", min_interval_s=0.001, max_joules=256.0)
        self._values = iter(values)

    def read(self):
        return next(self._values)


class FakePower(PowerMeter):
    def read(self):
        return 0.0


def test_source_meta_for_a_counter():
    counter = ScriptedCounter([0.0])
    assert source_meta(counter) == {
        "domain": "cpu",
        "device": "package-0",
        "method": "counter",
        "min_interval_s": 0.001,
        "max_joules": 256.0,
    }


def test_source_meta_for_a_power_meter_has_no_range():
    power = FakePower(Domain.GPU, "accel0", min_interval_s=0.006)
    meta = source_meta(power)
    assert meta["method"] == "power"
    assert meta["max_joules"] is None


def test_build_meta_structure_and_duration():
    counter = ScriptedCounter([0.0])
    meta = build_meta(
        host="node1",
        interval_s=1.0,
        first_wall_ns=10,
        last_wall_ns=10 + 2 * ONE_S_NS,
        ticks=3,
        writes=1,
        cpu_seconds=0.5,
        peak_rss=2048,
        sources=[counter],
    )
    assert meta["host"] == "node1"
    assert meta["interval_s"] == 1.0
    assert meta["started_ns"] == 10
    assert meta["duration_s"] == 2.0
    assert meta["self_cost"] == {
        "cpu_seconds": 0.5,
        "peak_rss_bytes": 2048,
        "ticks": 3,
        "writes": 1,
        "guarded_seconds": 0.0,
        "intrusion_fraction": 0.0,
        "setup_seconds": 0.0,
        "guarded_sites": {},
    }
    assert meta["sources"][0]["device"] == "package-0"


def test_build_meta_reports_setup_seconds_from_the_setup_site():
    meta = build_meta(
        host="node1",
        interval_s=1.0,
        first_wall_ns=0,
        last_wall_ns=2 * ONE_S_NS,
        ticks=2,
        writes=1,
        cpu_seconds=0.0,
        peak_rss=None,
        sources=[],
        guarded_sites={"energy.setup": 0.3, "energy.on_tick": 0.1},
    )
    assert meta["self_cost"]["setup_seconds"] == 0.3


def test_build_meta_reports_self_intrusion_from_guarded_sites():
    counter = ScriptedCounter([0.0])
    meta = build_meta(
        host="node1",
        interval_s=1.0,
        first_wall_ns=0,
        last_wall_ns=4 * ONE_S_NS,
        ticks=4,
        writes=1,
        cpu_seconds=0.0,
        peak_rss=None,
        sources=[counter],
        guarded_sites={"energy.sample.package-0": 0.5, "energy.on_tick": 0.5},
    )
    self_cost = meta["self_cost"]
    assert self_cost["guarded_seconds"] == 1.0
    assert self_cost["intrusion_fraction"] == 0.25
    assert self_cost["guarded_sites"] == {
        "energy.on_tick": 0.5,
        "energy.sample.package-0": 0.5,
    }


def test_build_meta_intrusion_fraction_is_zero_without_duration():
    meta = build_meta(
        host="node1",
        interval_s=1.0,
        first_wall_ns=None,
        last_wall_ns=None,
        ticks=0,
        writes=0,
        cpu_seconds=0.0,
        peak_rss=None,
        sources=[],
        guarded_sites={"energy.on_tick": 0.5},
    )
    assert meta["self_cost"]["guarded_seconds"] == 0.5
    assert meta["self_cost"]["intrusion_fraction"] == 0.0


def test_build_meta_duration_is_zero_without_samples():
    meta = build_meta(
        host="node1",
        interval_s=1.0,
        first_wall_ns=None,
        last_wall_ns=None,
        ticks=0,
        writes=0,
        cpu_seconds=0.0,
        peak_rss=None,
        sources=[],
    )
    assert meta["duration_s"] == 0.0
    assert meta["started_ns"] is None


def test_peak_rss_is_none_or_positive():
    rss = peak_rss_bytes()
    assert rss is None or (isinstance(rss, int) and rss > 0)


def test_recorder_writes_a_meta_sidecar(tmp_path):
    counter = ScriptedCounter([100.0, 150.0, 230.0])
    rec = EnergyRecorder(
        [counter],
        str(tmp_path),
        host="node1",
        flush_interval_s=1e9,
        clock=clock_from([0.0, 1.0, 2.0]),
        wall_clock=clock_from([10, 20, 30]),
    )
    rec.sample_once()
    rec.sample_once()
    rec.stop()

    assert rec.meta_path == str(tmp_path / "node1.meta.json")
    meta = json.loads((tmp_path / "node1.meta.json").read_text())
    assert meta["host"] == "node1"
    assert meta["interval_s"] == 1.0
    assert meta["started_ns"] == 10
    assert meta["stopped_ns"] == 30
    assert meta["self_cost"]["ticks"] == 3
    assert meta["self_cost"]["writes"] >= 1
    assert isinstance(meta["self_cost"]["cpu_seconds"], (int, float))
    assert meta["sources"] == [
        {
            "domain": "cpu",
            "device": "package-0",
            "method": "counter",
            "min_interval_s": 0.001,
            "max_joules": 256.0,
        }
    ]


def test_recorder_meta_times_the_final_flush(tmp_path):
    counter = ScriptedCounter([100.0, 150.0])
    _safe.reset_timings()
    rec = EnergyRecorder(
        [counter],
        str(tmp_path),
        host="node1",
        flush_interval_s=1e9,
        clock=clock_from([0.0, 1.0]),
        wall_clock=clock_from([10, 20]),
    )
    rec.sample_once()
    rec.stop()

    meta = json.loads((tmp_path / "node1.meta.json").read_text())
    assert "energy.flush" in meta["self_cost"]["guarded_sites"]
    _safe.reset_timings()


def test_recorder_meta_reports_setup_cost(tmp_path):
    counter = ScriptedCounter([100.0, 150.0])
    _safe.reset_timings()
    rec = EnergyRecorder(
        [counter],
        str(tmp_path),
        host="node1",
        flush_interval_s=1e9,
        clock=clock_from([0.0, 1.0]),
        wall_clock=clock_from([10, 20]),
    )
    rec.sample_once()
    rec.stop()

    meta = json.loads((tmp_path / "node1.meta.json").read_text())
    assert "energy.setup" in meta["self_cost"]["guarded_sites"]
    assert meta["self_cost"]["setup_seconds"] >= 0.0
    assert meta["self_cost"]["setup_seconds"] == (
        meta["self_cost"]["guarded_sites"]["energy.setup"]
    )
    _safe.reset_timings()
