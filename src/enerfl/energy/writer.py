import csv
import os
from collections.abc import Sequence

from .accumulator import SourceEnergy

HEADER = ["timestamp_ns", "domain", "device", "method", "joules"]


class TimeSeriesWriter:
    def __init__(self, path: str, *, flush_interval_s: float = 60.0) -> None:
        self._path = path
        self._flush_interval_ns = int(flush_interval_s * 1_000_000_000)
        self._buffer: list[tuple] = []
        self._last_flush_ns: int | None = None
        self._writes = 0

    @property
    def path(self) -> str:
        return self._path

    @property
    def writes(self) -> int:
        return self._writes

    def add(self, wall_ns: int, snapshot: Sequence[SourceEnergy]) -> None:
        for energy in snapshot:
            self._buffer.append(
                (
                    wall_ns,
                    energy.domain.value,
                    energy.device,
                    energy.method.value,
                    energy.joules,
                )
            )
        if self._last_flush_ns is None:
            self._last_flush_ns = wall_ns
        elif wall_ns - self._last_flush_ns >= self._flush_interval_ns:
            self.flush()
            self._last_flush_ns = wall_ns

    def flush(self) -> None:
        if not self._buffer:
            return
        new_file = not os.path.exists(self._path) or os.path.getsize(self._path) == 0
        parent = os.path.dirname(self._path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self._path, "a", newline="") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(HEADER)
            writer.writerows(self._buffer)
        self._buffer.clear()
        self._writes += 1
