import socket
from collections.abc import Callable, Iterable
from pathlib import Path
from time import monotonic, time_ns

from .accumulator import SourceEnergy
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
        clock: Callable[[], float] = monotonic,
        wall_clock: Callable[[], int] = time_ns,
    ) -> None:
        host = host or socket.gethostname()
        self._path = str(Path(out_dir) / f"{host}.csv")
        self._writer = TimeSeriesWriter(self._path, flush_interval_s=flush_interval_s)
        self._sampler = Sampler(
            sources,
            interval_s=interval_s,
            clock=clock,
            wall_clock=wall_clock,
            on_tick=self._writer.add,
        )

    @property
    def path(self) -> str:
        return self._path

    @property
    def writer(self) -> TimeSeriesWriter:
        return self._writer

    def sample_once(self) -> None:
        self._sampler.sample_once()

    def snapshot(self) -> list[SourceEnergy]:
        return self._sampler.snapshot()

    def total_joules(self) -> float:
        return self._sampler.total_joules()

    def start(self) -> "EnergyRecorder":
        self._sampler.start()
        return self

    def stop(self) -> "EnergyRecorder":
        self._sampler.stop()
        self._writer.flush()
        return self

    def __enter__(self) -> "EnergyRecorder":
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()
