import pytest

from enerfl import _safe


@pytest.fixture(autouse=True)
def _clean_self_cost():
    _safe.reset_timings()
    _safe.reset_failures()
    yield
    _safe.reset_timings()
    _safe.reset_failures()


def test_guard_accumulates_time_per_site():
    for _ in range(3):
        with _safe.guard("site.a"):
            pass
    with _safe.guard("site.b"):
        pass

    sites = _safe.guarded_seconds()
    assert set(sites) == {"site.a", "site.b"}
    assert sites["site.a"] >= 0.0
    assert sites["site.b"] >= 0.0
    assert _safe.guarded_seconds_total() == pytest.approx(sum(sites.values()))


def test_guard_times_the_block_even_when_it_fails():
    with _safe.guard("boom"):
        raise ValueError("x")

    assert "boom" in _safe.guarded_seconds()
    assert _safe.failure_sites() == {"boom": 1}


def test_timed_accumulates_without_swallowing_or_reporting_failures():
    with pytest.raises(ValueError):
        with _safe.timed("setup"):
            raise ValueError("x")

    assert "setup" in _safe.guarded_seconds()
    assert _safe.failure_sites() == {}


def test_reset_timings_clears_the_accumulator_without_touching_failures():
    with _safe.guard("site"):
        raise ValueError("x")

    _safe.reset_timings()
    assert _safe.guarded_seconds() == {}
    assert _safe.guarded_seconds_total() == 0.0
    assert _safe.failure_sites() == {"site": 1}
