from enerfl.analysis import PhaseLog
from enerfl.energy import PhaseLogWriter


class FakeClock:
    def __init__(self, values):
        self._values = list(values)

    def __call__(self):
        return self._values.pop(0)


def test_marks_round_trip_through_the_phase_log_reader(tmp_path):
    path = tmp_path / "node.events.csv"
    writer = PhaseLogWriter(str(path), wall_clock=FakeClock([10, 20, 30]))
    writer.mark("fit")
    writer.mark("wait")
    writer.mark("fit")

    log = PhaseLog.from_csv(str(path))
    intervals = log.intervals(end_ns=40)
    assert [(i.start_ns, i.end_ns, i.phase) for i in intervals] == [
        (10, 20, "fit"),
        (20, 30, "wait"),
        (30, 40, "fit"),
    ]


def test_mark_stamps_the_wall_clock_and_returns_it(tmp_path):
    path = tmp_path / "node.events.csv"
    writer = PhaseLogWriter(str(path), wall_clock=FakeClock([1234]))
    assert writer.mark("fit") == 1234


def test_explicit_timestamp_overrides_the_clock(tmp_path):
    path = tmp_path / "node.events.csv"
    writer = PhaseLogWriter(str(path), wall_clock=FakeClock([999]))
    assert writer.mark("fit", wall_ns=500) == 500
    log = PhaseLog.from_csv(str(path))
    assert log.span() == (500, 500)


def test_for_host_names_the_events_file_without_mangling_dots(tmp_path):
    writer = PhaseLogWriter.for_host(str(tmp_path), host="nid001.frontier.olcf.ornl.gov")
    assert writer.path.endswith("nid001.frontier.olcf.ornl.gov.events.csv")


def test_flush_each_writes_once_per_mark(tmp_path):
    path = tmp_path / "node.events.csv"
    writer = PhaseLogWriter(str(path), wall_clock=FakeClock([1, 2]))
    writer.mark("fit")
    writer.mark("wait")
    assert writer.writes == 2


def test_buffering_defers_writes_until_flush(tmp_path):
    path = tmp_path / "node.events.csv"
    writer = PhaseLogWriter(
        str(path), wall_clock=FakeClock([1, 2, 3]), flush_each=False
    )
    writer.mark("fit")
    writer.mark("wait")
    writer.mark("idle")
    assert writer.writes == 0
    writer.flush()
    assert writer.writes == 1
    log = PhaseLog.from_csv(str(path))
    assert log.span() == (1, 3)


def test_header_is_written_once_across_marks(tmp_path):
    path = tmp_path / "node.events.csv"
    writer = PhaseLogWriter(str(path), wall_clock=FakeClock([1, 2]))
    writer.mark("fit")
    writer.mark("wait")
    lines = path.read_text().splitlines()
    assert lines[0] == "timestamp_ns,phase"
    assert lines.count("timestamp_ns,phase") == 1


def test_context_manager_flushes_on_exit(tmp_path):
    path = tmp_path / "node.events.csv"
    with PhaseLogWriter(
        str(path), wall_clock=FakeClock([1, 2]), flush_each=False
    ) as writer:
        writer.mark("fit")
        writer.mark("wait")
    assert writer.writes == 1
    log = PhaseLog.from_csv(str(path))
    assert log.span() == (1, 2)
