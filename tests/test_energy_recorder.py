import csv
import threading

from enerfl.energy import (
    Domain,
    EnergyCounter,
    EnergyRecorder,
    Method,
    PowerMeter,
    SourceEnergy,
    TimeSeriesWriter,
)

ONE_S_NS = 1_000_000_000


def clock_from(values):
    it = iter(values)
    return lambda: next(it)


class ScriptedCounter(EnergyCounter):
    def __init__(self, values, device="package-0"):
        super().__init__(Domain.CPU, device, min_interval_s=0.001)
        self._values = iter(values)

    def read(self):
        return next(self._values)


class ConstantPower(PowerMeter):
    def __init__(self, watts):
        super().__init__(Domain.GPU, "accel0", min_interval_s=0.0)
        self._watts = watts

    def read(self):
        return self._watts


def read_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def snap(joules):
    return [SourceEnergy(Domain.CPU, "p0", Method.COUNTER, joules)]


def test_writer_buffers_until_flush(tmp_path):
    w = TimeSeriesWriter(str(tmp_path / "h.csv"))
    w.add(0, snap(1.0))
    assert w.writes == 0
    assert not (tmp_path / "h.csv").exists()
    w.flush()
    assert w.writes == 1
    rows = read_rows(tmp_path / "h.csv")
    assert len(rows) == 1
    assert rows[0]["joules"] == "1.0"


def test_writer_writes_header_once(tmp_path):
    path = str(tmp_path / "h.csv")
    w = TimeSeriesWriter(path)
    w.add(0, snap(1.0))
    w.flush()
    w.add(1, snap(2.0))
    w.flush()
    with open(path) as handle:
        header_lines = [ln for ln in handle if ln.startswith("timestamp_ns")]
    assert len(header_lines) == 1
    assert len(read_rows(path)) == 2


def test_writer_flushes_once_the_interval_elapses(tmp_path):
    w = TimeSeriesWriter(str(tmp_path / "h.csv"), flush_interval_s=5.0)
    w.add(0, snap(1.0))
    w.add(2 * ONE_S_NS, snap(2.0))
    assert w.writes == 0
    w.add(6 * ONE_S_NS, snap(3.0))
    assert w.writes == 1
    assert len(read_rows(tmp_path / "h.csv")) == 3


def test_empty_flush_is_a_noop(tmp_path):
    w = TimeSeriesWriter(str(tmp_path / "h.csv"))
    w.flush()
    assert w.writes == 0
    assert not (tmp_path / "h.csv").exists()


def test_recorder_writes_cumulative_time_series(tmp_path):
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

    assert rec.path == str(tmp_path / "node1.csv")
    rows = read_rows(rec.path)
    assert [r["device"] for r in rows] == ["package-0", "package-0", "package-0"]
    assert [float(r["joules"]) for r in rows] == [0.0, 50.0, 130.0]
    assert [int(r["timestamp_ns"]) for r in rows] == [10, 20, 30]
    assert [r["method"] for r in rows] == ["counter", "counter", "counter"]


def test_recorder_background_run_produces_a_file(tmp_path):
    seen = threading.Event()

    class Pinger(PowerMeter):
        def __init__(self):
            super().__init__(Domain.GPU, "accel0", min_interval_s=0.0)
            self.n = 0

        def read(self):
            self.n += 1
            if self.n >= 3:
                seen.set()
            return 100.0

    rec = EnergyRecorder([Pinger()], str(tmp_path), host="node2", interval_s=0.0)
    with rec:
        assert seen.wait(2.0)
    rows = read_rows(tmp_path / "node2.csv")
    assert len(rows) >= 3
    assert all(r["domain"] == "gpu" for r in rows)
