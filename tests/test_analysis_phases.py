from enerfl.analysis import (
    EnergyTimeSeries,
    PhaseLog,
    attribute_by_device,
    attribute_by_domain,
)
from enerfl.energy import Domain, Method
from enerfl.energy.accumulator import SourceEnergy
from enerfl.energy.writer import TimeSeriesWriter

SECOND = 1_000_000_000


def node_series(tmp_path, points, domain=Domain.NODE, device="node"):
    path = tmp_path / "node.csv"
    writer = TimeSeriesWriter(str(path), flush_interval_s=3600.0)
    for timestamp_ns, joules in points:
        writer.add(
            timestamp_ns,
            [SourceEnergy(domain, device, Method.COUNTER, joules)],
        )
    writer.flush()
    return EnergyTimeSeries.from_csv(str(path))


def test_single_phase_takes_all_the_energy(tmp_path):
    ts = node_series(tmp_path, [(0, 0.0), (2 * SECOND, 200.0)])
    log = PhaseLog.from_pairs([(0, "fit")])
    result = attribute_by_domain(ts, log, Domain.NODE)
    fit = result.phase("fit")
    assert fit.joules == 200.0
    assert fit.duration_ns == 2 * SECOND
    assert result.unattributed_joules == 0.0


def test_active_and_wait_split_by_their_time_windows(tmp_path):
    ts = node_series(
        tmp_path, [(0, 0.0), (2 * SECOND, 200.0), (3 * SECOND, 230.0)]
    )
    log = PhaseLog.from_pairs([(0, "fit"), (2 * SECOND, "wait")])
    result = attribute_by_domain(ts, log, Domain.NODE)
    assert result.phase("fit").joules == 200.0
    assert result.phase("wait").joules == 30.0
    assert result.total_joules == 230.0
    assert result.attributed_joules == 230.0


def test_a_phase_boundary_between_samples_interpolates(tmp_path):
    ts = node_series(tmp_path, [(0, 0.0), (2 * SECOND, 200.0)])
    log = PhaseLog.from_pairs([(0, "fit"), (SECOND, "wait")])
    result = attribute_by_domain(ts, log, Domain.NODE)
    assert result.phase("fit").joules == 100.0
    assert result.phase("wait").joules == 100.0


def test_a_repeated_phase_aggregates_across_rounds(tmp_path):
    ts = node_series(
        tmp_path,
        [
            (0, 0.0),
            (SECOND, 100.0),
            (2 * SECOND, 120.0),
            (3 * SECOND, 220.0),
        ],
    )
    log = PhaseLog.from_pairs(
        [(0, "fit"), (SECOND, "wait"), (2 * SECOND, "fit")]
    )
    result = attribute_by_domain(ts, log, Domain.NODE)
    assert result.phase("fit").joules == 200.0
    assert result.phase("fit").duration_ns == 2 * SECOND
    assert result.phase("wait").joules == 20.0


def test_energy_before_the_first_marker_is_unattributed(tmp_path):
    ts = node_series(
        tmp_path, [(0, 0.0), (SECOND, 40.0), (2 * SECOND, 140.0)]
    )
    log = PhaseLog.from_pairs([(SECOND, "fit")])
    result = attribute_by_domain(ts, log, Domain.NODE)
    assert result.phase("fit").joules == 100.0
    assert result.total_joules == 140.0
    assert result.unattributed_joules == 40.0


def test_empty_phase_log_leaves_everything_unattributed(tmp_path):
    ts = node_series(tmp_path, [(0, 0.0), (SECOND, 90.0)])
    log = PhaseLog.from_pairs([])
    result = attribute_by_domain(ts, log, Domain.NODE)
    assert result.phases == ()
    assert result.unattributed_joules == 90.0


def test_markers_are_sorted_before_tiling(tmp_path):
    ts = node_series(
        tmp_path, [(0, 0.0), (SECOND, 100.0), (2 * SECOND, 120.0)]
    )
    log = PhaseLog.from_pairs([(SECOND, "wait"), (0, "fit")])
    result = attribute_by_domain(ts, log, Domain.NODE)
    assert result.phase("fit").joules == 100.0
    assert result.phase("wait").joules == 20.0


def test_attribution_by_device(tmp_path):
    ts = node_series(
        tmp_path, [(0, 0.0), (SECOND, 300.0)], domain=Domain.GPU, device="gpu0"
    )
    log = PhaseLog.from_pairs([(0, "fit")])
    result = attribute_by_device(ts, log, "gpu0")
    assert result.phase("fit").joules == 300.0


def test_from_csv_reads_the_phase_markers(tmp_path):
    ts = node_series(
        tmp_path, [(0, 0.0), (SECOND, 100.0), (2 * SECOND, 130.0)]
    )
    events = tmp_path / "node.events.csv"
    events.write_text(
        "timestamp_ns,phase\n0,fit\n1000000000,wait\n", encoding="utf-8"
    )
    log = PhaseLog.from_csv(str(events))
    assert log.span() == (0, SECOND)
    result = attribute_by_domain(ts, log, Domain.NODE)
    assert result.phase("fit").joules == 100.0
    assert result.phase("wait").joules == 30.0
