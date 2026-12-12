import csv
import os
import socket
from collections.abc import Callable
from pathlib import Path
from time import time_ns

HEADER = ["timestamp_ns", "phase"]


class PhaseLogWriter:
    def __init__(
        self,
        path: str,
        *,
        wall_clock: Callable[[], int] = time_ns,
        flush_each: bool = True,
    ) -> None:
        self._path = path
        self._wall_clock = wall_clock
        self._flush_each = flush_each
        self._buffer: list[tuple[int, str]] = []
        self._writes = 0

    @classmethod
    def for_host(
        cls, out_dir: str, host: str | None = None, **kwargs
    ) -> "PhaseLogWriter":
        host = host or socket.gethostname()
        path = str(Path(out_dir) / f"{host}.events.csv")
        return cls(path, **kwargs)

    @property
    def path(self) -> str:
        return self._path

    @property
    def writes(self) -> int:
        return self._writes

    def mark(self, phase: str, *, wall_ns: int | None = None) -> int:
        stamp = self._wall_clock() if wall_ns is None else wall_ns
        self._buffer.append((stamp, phase))
        if self._flush_each:
            self.flush()
        return stamp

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

    def close(self) -> None:
        self.flush()

    def __enter__(self) -> "PhaseLogWriter":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
