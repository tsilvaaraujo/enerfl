import threading
from collections.abc import Callable, Iterable
from time import monotonic

from .._safe import guard
from .accumulator import EnergyAccumulator, SourceEnergy
from .types import EnergySource

DEFAULT_INTERVAL_S = 1.0


class Sampler:
    def __init__(
        self,
        sources: Iterable[EnergySource],
        *,
        interval_s: float = DEFAULT_INTERVAL_S,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._sources = list(sources)
        self._accumulator = EnergyAccumulator(self._sources)
        self._interval_s = interval_s
        self._clock = clock
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ticks = 0

    @property
    def ticks(self) -> int:
        return self._ticks

    def sample_once(self) -> None:
        now = self._clock()
        for source in self._sources:
            with guard(f"energy.sample.{source.device}"):
                value = source.read()
                with self._lock:
                    self._accumulator.observe_one(source, now, value)
        self._ticks += 1

    def snapshot(self) -> list[SourceEnergy]:
        with self._lock:
            return self._accumulator.snapshot()

    def total_joules(self) -> float:
        with self._lock:
            return self._accumulator.total_joules()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self._interval_s)

    def start(self) -> "Sampler":
        if self._thread is not None:
            return self
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="enerfl-energy-sampler", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> "Sampler":
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._interval_s + 5.0)
            self._thread = None
        self.sample_once()
        return self

    def __enter__(self) -> "Sampler":
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()
