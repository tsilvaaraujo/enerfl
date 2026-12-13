import pytest

from enerfl.analysis import EnergyTimeSeries, SourceSeries
from enerfl.analysis.timeseries import SourceKey
from enerfl.energy import Domain, Method
from enerfl.energy.accumulator import SourceEnergy
from enerfl.energy.writer import TimeSeriesWriter

SECOND = 1_000_000_000


def make_series(points, domain=Domain.CPU, device="cpu0", method=Method.COUNTER):
    series = SourceSeries(SourceKey(domain, device, method))
    for timestamp_ns, joules in points:
        series.add(timestamp_ns, joules)
    series.finalize()
    return series


def test_energy_between_exact_sample_points():
    series = make_series([(0, 0.0), (SECOND, 100.0), (2 * SECOND, 300.0)])
    assert series.energy_between(0, SECOND) == 100.0
    assert series.energy_between(SECOND, 2 * SECOND) == 200.0
    assert series.energy_between(0, 2 * SECOND) == 300.0


def test_energy_between_interpolates_inside_a_segment():
    series = make_series([(0, 0.0), (SECOND, 100.0), (2 * SECOND, 300.0)])
    assert series.cumulative_at(SECOND // 2) == 50.0
    assert series.cumulative_at(3 * SECOND // 2) == 200.0
    assert series.energy_between(SECOND // 2, 3 * SECOND // 2) == 150.0


def test_cumulative_clamps_outside_the_sampled_range():
    series = make_series([(SECOND, 10.0), (2 * SECOND, 60.0)])
    assert series.cumulative_at(0) == 10.0
    assert series.cumulative_at(5 * SECOND) == 60.0
    assert series.energy_between(-SECOND, 10 * SECOND) == 50.0


def test_samples_are_sorted_on_finalize():
    series = make_series([(2 * SECOND, 300.0), (0, 0.0), (SECOND, 100.0)])
    assert series.energy_between(0, SECOND) == 100.0


def test_empty_series_reports_no_energy():
    series = make_series([])
    assert series.cumulative_at(SECOND) == 0.0
    assert series.energy_between(0, SECOND) == 0.0


def write_rows(path, rows):
    writer = TimeSeriesWriter(str(path), flush_interval_s=3600.0)
    for wall_ns, energies in rows:
        writer.add(wall_ns, energies)
    writer.flush()


def test_from_csv_round_trip_through_the_writer(tmp_path):
    path = tmp_path / "node.csv"
    rows = [
        (
            0,
            [
                SourceEnergy(Domain.CPU, "cpu0", Method.COUNTER, 0.0),
                SourceEnergy(Domain.GPU, "gpu0", Method.POWER, 0.0),
            ],
        ),
        (
            SECOND,
            [
                SourceEnergy(Domain.CPU, "cpu0", Method.COUNTER, 120.0),
                SourceEnergy(Domain.GPU, "gpu0", Method.POWER, 300.0),
            ],
        ),
    ]
    write_rows(path, rows)

    ts = EnergyTimeSeries.from_csv(str(path))

    assert set(ts.devices()) == {"cpu0", "gpu0"}
    assert ts.domains() == {Domain.CPU, Domain.GPU}
    assert ts.energy_in_window("cpu0", 0, SECOND) == 120.0
    assert ts.energy_in_window("gpu0", 0, SECOND // 2) == 150.0
    assert ts.series("gpu0").key.method is Method.POWER


def test_domain_energy_sums_sources_in_that_domain(tmp_path):
    path = tmp_path / "node.csv"
    rows = [
        (
            0,
            [
                SourceEnergy(Domain.CPU, "cpu0", Method.COUNTER, 0.0),
                SourceEnergy(Domain.CPU, "cpu1", Method.COUNTER, 0.0),
                SourceEnergy(Domain.DRAM, "dram0", Method.COUNTER, 0.0),
            ],
        ),
        (
            SECOND,
            [
                SourceEnergy(Domain.CPU, "cpu0", Method.COUNTER, 50.0),
                SourceEnergy(Domain.CPU, "cpu1", Method.COUNTER, 70.0),
                SourceEnergy(Domain.DRAM, "dram0", Method.COUNTER, 20.0),
            ],
        ),
    ]
    write_rows(path, rows)

    ts = EnergyTimeSeries.from_csv(str(path))

    assert ts.domain_energy_in_window(Domain.CPU, 0, SECOND) == 120.0
    assert ts.domain_energy_in_window(Domain.DRAM, 0, SECOND) == 20.0


def test_span_covers_the_full_sampled_range(tmp_path):
    path = tmp_path / "node.csv"
    rows = [
        (SECOND, [SourceEnergy(Domain.CPU, "cpu0", Method.COUNTER, 0.0)]),
        (
            5 * SECOND,
            [
                SourceEnergy(Domain.CPU, "cpu0", Method.COUNTER, 50.0),
                SourceEnergy(Domain.GPU, "gpu0", Method.POWER, 90.0),
            ],
        ),
    ]
    write_rows(path, rows)
    ts = EnergyTimeSeries.from_csv(str(path))
    assert ts.span() == (SECOND, 5 * SECOND)


def test_span_is_none_for_an_empty_series():
    series = make_series([])
    assert series.span() is None


def test_timestamps_merges_sources_without_duplicates(tmp_path):
    path = tmp_path / "node.csv"
    rows = [
        (
            0,
            [
                SourceEnergy(Domain.CPU, "cpu0", Method.COUNTER, 0.0),
                SourceEnergy(Domain.GPU, "gpu0", Method.POWER, 0.0),
            ],
        ),
        (SECOND, [SourceEnergy(Domain.CPU, "cpu0", Method.COUNTER, 50.0)]),
        (2 * SECOND, [SourceEnergy(Domain.GPU, "gpu0", Method.POWER, 90.0)]),
    ]
    write_rows(path, rows)
    ts = EnergyTimeSeries.from_csv(str(path))
    assert ts.timestamps() == [0, SECOND, 2 * SECOND]


def test_unknown_device_raises(tmp_path):
    path = tmp_path / "node.csv"
    write_rows(path, [(0, [SourceEnergy(Domain.CPU, "cpu0", Method.COUNTER, 0.0)])])
    ts = EnergyTimeSeries.from_csv(str(path))
    with pytest.raises(KeyError):
        ts.energy_in_window("missing", 0, SECOND)
