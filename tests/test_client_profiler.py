import time

import pytest

from enerfl._safe import failure_sites, reset_failures
from enerfl.analysis import PhaseLog
from enerfl.client import ClientProfiler, profiled_client
from enerfl.energy import PhaseLogWriter


class FakeClock:
    def __init__(self, values):
        self._values = list(values)

    def __call__(self):
        return self._values.pop(0)


class BoomWriter:
    def mark(self, phase, **_kwargs):
        raise RuntimeError("disk full")


def test_stage_timing_and_total():
    cp = ClientProfiler()
    with cp.stage("data_loading"):
        time.sleep(0.01)
    with cp.stage("local_training"):
        time.sleep(0.01)

    assert cp.get_timing("data_loading") >= 0.01
    assert cp.get_total_time() >= 0.02

    record = cp.to_metric_record()
    assert "data_loading_time" in record
    assert "local_training_time" in record
    assert record["client_total_time"] >= 0.02


def test_disabled_profiler_is_noop():
    cp = ClientProfiler(enabled=False)
    with cp.stage("data_loading"):
        pass
    assert cp.to_metric_record() == {}


def test_payload_and_extra_metrics():
    cp = ClientProfiler()
    with cp.stage("model_serialization", payload_bytes=2048):
        pass
    cp.record("local_training", epochs=3)
    metrics = cp.get_metrics()
    assert metrics["model_serialization_payload_bytes"] == 2048
    assert metrics["local_training_epochs"] == 3


def test_stages_mark_phases_and_wait_closes_the_active_work(tmp_path):
    path = tmp_path / "node.events.csv"
    writer = PhaseLogWriter(str(path), wall_clock=FakeClock([10, 20, 30]))
    cp = ClientProfiler(phase_log=writer)
    with cp.stage("local_training"):
        pass
    with cp.stage("local_evaluation"):
        pass
    cp.mark("wait")

    log = PhaseLog.from_csv(str(path))
    intervals = [
        (i.start_ns, i.end_ns, i.phase) for i in log.intervals(end_ns=40)
    ]
    assert intervals == [
        (10, 20, "local_training"),
        (20, 30, "local_evaluation"),
        (30, 40, "wait"),
    ]


def test_mark_idle_closes_the_active_work_with_a_wait_phase(tmp_path):
    path = tmp_path / "node.events.csv"
    writer = PhaseLogWriter(str(path), wall_clock=FakeClock([10, 20]))
    cp = ClientProfiler(phase_log=writer)
    with cp.stage("local_training"):
        pass
    cp.mark_idle()

    log = PhaseLog.from_csv(str(path))
    intervals = [
        (i.start_ns, i.end_ns, i.phase) for i in log.intervals(end_ns=30)
    ]
    assert intervals == [
        (10, 20, "local_training"),
        (20, 30, "wait"),
    ]


def test_profiled_client_injects_the_profiler_and_marks_idle(tmp_path):
    path = tmp_path / "node.events.csv"
    writer = PhaseLogWriter(str(path), wall_clock=FakeClock([10, 20]))
    seen = {}

    def factory(context):
        seen["context"] = context
        return ClientProfiler(phase_log=writer)

    @profiled_client(factory)
    def handler(message, context, cp):
        seen["message"] = message
        seen["cp"] = cp
        with cp.stage("local_training"):
            pass
        return "reply"

    result = handler("MSG", "CTX")

    assert result == "reply"
    assert seen["message"] == "MSG"
    assert seen["context"] == "CTX"
    assert isinstance(seen["cp"], ClientProfiler)
    log = PhaseLog.from_csv(str(path))
    phases = [i.phase for i in log.intervals(end_ns=30)]
    assert phases == ["local_training", "wait"]


def test_profiled_client_does_not_mark_idle_when_the_handler_raises(tmp_path):
    path = tmp_path / "node.events.csv"
    writer = PhaseLogWriter(str(path), wall_clock=FakeClock([10, 20]))

    @profiled_client(lambda context: ClientProfiler(phase_log=writer))
    def handler(message, context, cp):
        with cp.stage("local_training"):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        handler("MSG", "CTX")

    log = PhaseLog.from_csv(str(path))
    phases = [i.phase for i in log.intervals(end_ns=30)]
    assert phases == ["local_training"]


def test_no_phase_log_times_without_writing(tmp_path):
    cp = ClientProfiler()
    with cp.stage("local_training"):
        time.sleep(0.01)
    cp.mark("wait")
    assert cp.get_timing("local_training") >= 0.01
    assert list(tmp_path.iterdir()) == []


def test_disabled_profiler_does_not_mark(tmp_path):
    path = tmp_path / "node.events.csv"
    writer = PhaseLogWriter(str(path), wall_clock=FakeClock([1, 2]))
    cp = ClientProfiler(enabled=False,phase_log=writer)
    with cp.stage("local_training"):
        pass
    cp.mark("wait")
    assert not path.exists()


def test_phase_log_failure_is_isolated_from_training():
    reset_failures()
    cp = ClientProfiler(phase_log=BoomWriter())
    with cp.stage("local_training"):
        time.sleep(0.001)
    assert cp.get_timing("local_training") is not None
    assert failure_sites().get("client.phase.mark") >= 1


def test_to_metric_record_reports_self_cost():
    cp = ClientProfiler()
    with cp.stage("local_training"):
        time.sleep(0.01)
    record = cp.to_metric_record()
    assert "profiler_self_time" in record
    assert "profiler_intrusion_fraction" in record
    assert record["profiler_self_time"] >= 0.0
    assert 0.0 <= record["profiler_intrusion_fraction"] < 1.0


def test_self_cost_counts_this_profilers_guarded_marking(tmp_path):
    path = tmp_path / "node.events.csv"
    writer = PhaseLogWriter(str(path), wall_clock=FakeClock([1, 2, 3]))
    marking = ClientProfiler(phase_log=writer)
    with marking.stage("local_training"):
        pass
    with marking.stage("local_evaluation"):
        pass
    assert marking.self_cost_seconds() > 0.0


def test_self_cost_excludes_activity_before_the_profiler_existed(tmp_path):
    path = tmp_path / "node.events.csv"
    writer = PhaseLogWriter(str(path), wall_clock=FakeClock([1, 2, 3, 4]))
    busy = ClientProfiler(phase_log=writer)
    with busy.stage("local_training"):
        pass
    with busy.stage("local_evaluation"):
        pass

    fresh = ClientProfiler()
    with fresh.stage("local_training"):
        pass
    assert fresh.self_cost_seconds() < busy.self_cost_seconds()


def test_intrusion_fraction_is_self_time_over_workload(monkeypatch):
    cp = ClientProfiler()
    cp._timings["local_training"] = 2.0
    monkeypatch.setattr(cp, "self_cost_seconds", lambda: 0.5)
    assert cp.intrusion_fraction() == 0.25


def test_intrusion_fraction_is_zero_without_workload(monkeypatch):
    cp = ClientProfiler()
    monkeypatch.setattr(cp, "self_cost_seconds", lambda: 0.5)
    assert cp.intrusion_fraction() == 0.0


def test_profiler_self_time_is_not_restored_as_a_stage():
    record = {
        "local_training_time": 2.0,
        "profiler_self_time": 0.01,
        "client_total_time": 2.0,
    }
    cp = ClientProfiler.from_metric_record(record)
    assert cp.get_timing("local_training") == 2.0
    assert cp.get_timing("profiler_self") is None


def test_from_metric_record_roundtrip():
    src = {
        "data_loading_time": 1.5,
        "local_training_time": 2.5,
        "client_total_time": 4.0,
        "num-examples": 10,
    }
    cp = ClientProfiler.from_metric_record(src)
    assert cp.get_timing("data_loading") == 1.5
    assert cp.get_timing("local_training") == 2.5
    assert cp.get_timing("client_total") is None
