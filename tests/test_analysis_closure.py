from enerfl.analysis import EnergyTimeSeries, check_closure
from enerfl.energy import Domain, Method
from enerfl.energy.accumulator import SourceEnergy
from enerfl.energy.writer import TimeSeriesWriter

SECOND = 1_000_000_000


def build_series(tmp_path, totals, *, start=0.0):
    path = tmp_path / "node.csv"
    writer = TimeSeriesWriter(str(path), flush_interval_s=3600.0)
    writer.add(
        0,
        [SourceEnergy(domain, device, method, start) for domain, device, method, _ in totals],
    )
    writer.add(
        SECOND,
        [SourceEnergy(domain, device, method, value) for domain, device, method, value in totals],
    )
    writer.flush()
    return EnergyTimeSeries.from_csv(str(path))


def test_closes_when_components_node_and_reference_agree(tmp_path):
    ts = build_series(
        tmp_path,
        [
            (Domain.CPU, "cpu0", Method.COUNTER, 600.0),
            (Domain.DRAM, "dram0", Method.COUNTER, 100.0),
            (Domain.GPU, "gpu0", Method.COUNTER, 280.0),
            (Domain.NODE, "node", Method.COUNTER, 1000.0),
        ],
    )
    result = check_closure(ts, reference_joules=1020.0, tolerance=0.10)
    labels = {term.label: term.joules for term in result.terms}
    assert labels == {"components": 980.0, "node": 1000.0, "reference": 1020.0}
    assert len(result.comparisons) == 3
    assert result.closed


def test_does_not_close_when_a_domain_is_missing_from_the_sum(tmp_path):
    ts = build_series(
        tmp_path,
        [
            (Domain.CPU, "cpu0", Method.COUNTER, 500.0),
            (Domain.NODE, "node", Method.COUNTER, 1000.0),
        ],
    )
    result = check_closure(ts, tolerance=0.10)
    (comparison,) = result.comparisons
    assert comparison.left == "components"
    assert comparison.right == "node"
    assert comparison.relative_difference == 0.5
    assert not comparison.within_tolerance
    assert not result.closed


def test_a_single_term_cannot_be_corroborated(tmp_path):
    ts = build_series(
        tmp_path, [(Domain.NODE, "node", Method.COUNTER, 1000.0)]
    )
    result = check_closure(ts)
    assert [term.label for term in result.terms] == ["node"]
    assert result.comparisons == ()
    assert not result.closed


def test_tolerance_boundary_is_inclusive(tmp_path):
    ts = build_series(
        tmp_path,
        [
            (Domain.CPU, "cpu0", Method.COUNTER, 900.0),
            (Domain.NODE, "node", Method.COUNTER, 1000.0),
        ],
    )
    result = check_closure(ts, tolerance=0.10)
    (comparison,) = result.comparisons
    assert comparison.relative_difference == 0.10
    assert comparison.within_tolerance
    assert result.closed


def test_reference_alone_against_components_still_checks(tmp_path):
    ts = build_series(
        tmp_path, [(Domain.CPU, "cpu0", Method.COUNTER, 500.0)]
    )
    result = check_closure(ts, reference_joules=520.0, tolerance=0.10)
    assert [term.label for term in result.terms] == ["components", "reference"]
    (comparison,) = result.comparisons
    assert comparison.within_tolerance
    assert result.closed


def test_zero_against_zero_is_within_tolerance(tmp_path):
    ts = build_series(
        tmp_path,
        [
            (Domain.CPU, "cpu0", Method.COUNTER, 0.0),
            (Domain.NODE, "node", Method.COUNTER, 0.0),
        ],
    )
    result = check_closure(ts)
    (comparison,) = result.comparisons
    assert comparison.relative_difference == 0.0
    assert result.closed


def test_window_restricts_the_compared_energy(tmp_path):
    ts = build_series(
        tmp_path,
        [
            (Domain.CPU, "cpu0", Method.COUNTER, 1000.0),
            (Domain.NODE, "node", Method.COUNTER, 1000.0),
        ],
    )
    result = check_closure(ts, start_ns=0, end_ns=SECOND // 2)
    labels = {term.label: term.joules for term in result.terms}
    assert labels == {"components": 500.0, "node": 500.0}
    assert result.closed
