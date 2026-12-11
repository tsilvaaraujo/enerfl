import threading
from collections.abc import Callable, Iterable
from time import monotonic, thread_time, time_ns

from .._safe import guard
from .accumulator import EnergyAccumulator, SourceEnergy
from .types import EnergySource

DEFAULT_INTERVAL_S = 1.0

TickCallback = Callable[[int, list[SourceEnergy]], None]


class Sampler:
    def __init__(
        self,
        sources: Iterable[EnergySource],
        *,
        interval_s: float = DEFAULT_INTERVAL_S,
        clock: Callable[[], float] = monotonic,
        wall_clock: Callable[[], int] = time_ns,
        on_tick: TickCallback | None = None,
    ) -> None:
        self._sources = list(sources)
        self._accumulator = EnergyAccumulator(self._sources)
        self._interval_s = interval_s
        self._clock = clock
        self._wall_clock = wall_clock
        self._on_tick = on_tick
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ticks = 0
        self._cpu_seconds = 0.0

    @property
    def ticks(self) -> int:
        return self._ticks

    @property
    def cpu_seconds(self) -> float:
        return self._cpu_seconds

    def sample_once(self) -> None:
        now = self._clock()
        wall_ns = self._wall_clock()
        for source in self._sources:
            with guard(f"energy.sample.{source.device}"):
                value = source.read()
                with self._lock:
                    self._accumulator.observe_one(source, now, value)
        self._ticks += 1
        if self._on_tick is not None:
            with guard("energy.on_tick"):
                self._on_tick(wall_ns, self.snapshot())

    def snapshot(self) -> list[SourceEnergy]:
        with self._lock:
            return self._accumulator.snapshot()

    def total_joules(self) -> float:
        with self._lock:
            return self._accumulator.total_joules()

    def _run(self) -> None:
        cpu_start = thread_time()
        try:
            while not self._stop.is_set():
                self.sample_once()
                self._stop.wait(self._interval_s)
        finally:
            self._cpu_seconds += thread_time() - cpu_start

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
