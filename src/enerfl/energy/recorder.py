import json
import socket
from collections.abc import Callable, Iterable
from pathlib import Path
from time import monotonic, time_ns

from .._safe import guard, guarded_seconds, timed
from .accumulator import SourceEnergy
from .lock import MachineLock
from .meta import build_meta, peak_rss_bytes
from .sampler import DEFAULT_INTERVAL_S, Sampler
from .types import EnergySource
from .writer import TimeSeriesWriter


class EnergyRecorder:
    def __init__(
        self,
        sources: Iterable[EnergySource],
        out_dir: str,
        *,
        host: str | None = None,
        interval_s: float = DEFAULT_INTERVAL_S,
        flush_interval_s: float = 60.0,
        lock: MachineLock | None = None,
        clock: Callable[[], float] = monotonic,
        wall_clock: Callable[[], int] = time_ns,
    ) -> None:
        self._host = host or socket.gethostname()
        self._sources = list(sources)
        self._interval_s = interval_s
        out = Path(out_dir)
        self._path = str(out / f"{self._host}.csv")
        self._meta_path = str(out / f"{self._host}.meta.json")
        self._lock = lock
        with timed("energy.setup"):
            self._writer = TimeSeriesWriter(
                self._path, flush_interval_s=flush_interval_s
            )
            self._sampler = Sampler(
                self._sources,
                interval_s=interval_s,
                clock=clock,
                wall_clock=wall_clock,
                on_tick=self._on_tick,
            )
        self._first_wall_ns: int | None = None
        self._last_wall_ns: int | None = None

    @property
    def path(self) -> str:
        return self._path

    @property
    def meta_path(self) -> str:
        return self._meta_path

    @property
    def writer(self) -> TimeSeriesWriter:
        return self._writer

    def _on_tick(self, wall_ns: int, snapshot: list[SourceEnergy]) -> None:
        if self._first_wall_ns is None:
            self._first_wall_ns = wall_ns
        self._last_wall_ns = wall_ns
        self._writer.add(wall_ns, snapshot)

    def sample_once(self) -> None:
        self._sampler.sample_once()

    def snapshot(self) -> list[SourceEnergy]:
        return self._sampler.snapshot()

    def total_joules(self) -> float:
        return self._sampler.total_joules()

    def _write_meta(self) -> None:
        meta = build_meta(
            host=self._host,
            interval_s=self._interval_s,
            first_wall_ns=self._first_wall_ns,
            last_wall_ns=self._last_wall_ns,
            ticks=self._sampler.ticks,
            writes=self._writer.writes,
            cpu_seconds=self._sampler.cpu_seconds,
            peak_rss=peak_rss_bytes(),
            sources=self._sources,
            guarded_sites=guarded_seconds(),
        )
        Path(self._meta_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self._meta_path).write_text(json.dumps(meta, indent=2))

    def start(self) -> "EnergyRecorder":
        with timed("energy.setup"):
            if self._lock is not None:
                self._lock.acquire()
            self._sampler.start()
        return self

    def stop(self) -> "EnergyRecorder":
        self._sampler.stop()
        with guard("energy.flush"):
            self._writer.flush()
        self._write_meta()
        if self._lock is not None:
            self._lock.release()
        return self

    def __enter__(self) -> "EnergyRecorder":
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()
