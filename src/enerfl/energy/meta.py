import sys
from collections.abc import Sequence

from .types import EnergySource


def source_meta(source: EnergySource) -> dict:
    return {
        "domain": source.domain.value,
        "device": source.device,
        "method": source.method.value,
        "min_interval_s": source.min_interval_s,
        "max_joules": source.max_joules,
    }


def peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def build_meta(
    *,
    host: str,
    interval_s: float,
    first_wall_ns: int | None,
    last_wall_ns: int | None,
    ticks: int,
    writes: int,
    cpu_seconds: float,
    peak_rss: int | None,
    sources: Sequence[EnergySource],
) -> dict:
    if first_wall_ns is not None and last_wall_ns is not None:
        duration_s = (last_wall_ns - first_wall_ns) / 1e9
    else:
        duration_s = 0.0
    return {
        "host": host,
        "interval_s": interval_s,
        "started_ns": first_wall_ns,
        "stopped_ns": last_wall_ns,
        "duration_s": duration_s,
        "sources": [source_meta(source) for source in sources],
        "self_cost": {
            "cpu_seconds": cpu_seconds,
            "peak_rss_bytes": peak_rss,
            "ticks": ticks,
            "writes": writes,
        },
    }
