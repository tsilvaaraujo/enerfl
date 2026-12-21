import functools
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Generator

from ._safe import guard, guarded_seconds_total
from .csv_writer import MetricsCSVWriter

if TYPE_CHECKING:
    from .energy import PhaseLogWriter

FL_CLIENT_STAGES = (
    "data_loading",
    "model_deserialization",
    "local_training",
    "local_evaluation",
    "model_serialization",
    "send_update",
)

class ClientProfiler:
    def __init__(
        self,
        algorithm_name: str = "",
        enabled: bool = True,
        phase_log: "PhaseLogWriter | None" = None,
    ) -> None:
        self._enabled = enabled
        self._timings: dict[str, float] = {}
        self._payload_bytes: dict[str, int] = {}
        self._extras: dict[str, dict[str, Any]] = {}
        self._algorithm_name = algorithm_name
        self._phase_log = phase_log if enabled else None
        self._guard_baseline = guarded_seconds_total()

    @contextmanager
    def stage(
        self,
        name: str,
        *,
        payload_bytes: int | None = None,
        **extra: Any,
    ) -> Generator[None, None, None]:
        if not self._enabled:
            yield
            return
        if payload_bytes is not None:
            self._payload_bytes[name] = payload_bytes
        if extra:
            self._extras.setdefault(name, {}).update(extra)
        self.mark(name)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._timings[name] = time.perf_counter() - t0

    measure = stage

    def mark(self, phase: str) -> None:
        if self._phase_log is None:
            return
        with guard("client.phase.mark"):
            self._phase_log.mark(phase)

    def mark_idle(self) -> None:
        """Mark the client idle between rounds, mirroring the server wait phase.

        The client is dormant after it replies while the server aggregates and
        the slowest peer finishes. Emitting a wait marker here closes the last
        work phase so idle time is attributed to wait rather than inflating it.
        """
        self.mark("wait")

    def record(self, name: str, **metrics: Any) -> None:
        self._extras.setdefault(name, {}).update(metrics)

    def get_metrics(self) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        for stage_name, timing in self._timings.items():
            metrics[f"{stage_name}_time"] = timing
        for stage_name, nbytes in self._payload_bytes.items():
            metrics[f"{stage_name}_payload_bytes"] = nbytes
        for stage_name, extra in self._extras.items():
            for key, value in extra.items():
                metrics[f"{stage_name}_{key}"] = value
        return metrics

    def get_total_time(self) -> float:
        return sum(self._timings.values())

    def self_cost_seconds(self) -> float:
        return guarded_seconds_total() - self._guard_baseline

    def intrusion_fraction(self) -> float:
        workload = self.get_total_time()
        return self.self_cost_seconds() / workload if workload > 0 else 0.0

    def to_metric_record(self) -> dict[str, float]:
        if not self._enabled:
            return {}
        out: dict[str, float] = {}
        for stage_name, timing in self._timings.items():
            out[f"{stage_name}_time"] = timing
        out["client_total_time"] = self.get_total_time()
        out["profiler_self_time"] = self.self_cost_seconds()
        out["profiler_intrusion_fraction"] = self.intrusion_fraction()
        return out

    def to_csv(self, path: str) -> None:
        row = self.get_metrics()
        if self._algorithm_name:
            row["algorithm_name"] = self._algorithm_name
        writer = MetricsCSVWriter(path, base_fields=["algorithm_name"])
        writer.rewrite_rows([row])

    @classmethod
    def from_metric_record(cls, metrics: dict[str, Any]) -> "ClientProfiler":
        cp = cls()
        for key, value in metrics.items():
            if key.endswith("_time") and isinstance(value, (int, float)):
                stage = key.removesuffix("_time")
                if stage not in ("client_total", "profiler_self"):
                    cp._timings[stage] = float(value)
        return cp

    def get_timing(self, stage_name: str) -> float | None:
        return self._timings.get(stage_name)

    def get_payload_bytes(self, stage_name: str) -> int | None:
        return self._payload_bytes.get(stage_name)

    def summary(self) -> None:
        if not self._enabled:
            return
        print("\n" + "-" * 50)
        title = "CLIENT PROFILER SUMMARY"
        if self._algorithm_name:
            title += f" [{self._algorithm_name}]"
        print(title)
        print("-" * 50)

        for stage_name in FL_CLIENT_STAGES:
            self._print_stage(stage_name)
        for stage_name in self._timings:
            if stage_name not in FL_CLIENT_STAGES:
                self._print_stage(stage_name)
        self_time = self.self_cost_seconds()
        print(
            f"  profiler self-cost: {self_time:.4f}s "
            f"({self.intrusion_fraction() * 100:.2f}% intrusion)"
        )
        print("-" * 50)

    def _print_stage(self, stage_name: str) -> None:
        t = self._timings.get(stage_name)
        b = self._payload_bytes.get(stage_name)
        if t is None and b is None:
            return
        parts = []
        if t is not None:
            parts.append(f"{t:.4f}s")
        if b is not None:
            parts.append(f"{b:,} bytes")
        print(f"  {stage_name}: {' | '.join(parts)}")


def profiled_client(
    profiler_factory: Callable[[Any], "ClientProfiler"],
) -> Callable[[Callable], Callable]:
    """Wrap a Flower ClientApp handler so the profiler owns the round lifecycle.

    This mirrors ``profiled`` on the server. ``profiler_factory`` is called with
    the round ``Context`` and returns the ClientProfiler for that round, the
    handler is invoked as ``handler(message, context, profiler)``, and when it
    returns normally the client is marked idle so the inter-round wait is
    attributed to a wait phase instead of inflating the last work phase. A
    handler that raises is left to propagate without an idle marker.
    """

    def decorator(handler: Callable) -> Callable:
        @functools.wraps(handler)
        def wrapper(message: Any, context: Any) -> Any:
            profiler = profiler_factory(context)
            result = handler(message, context, profiler)
            if profiler is not None:
                profiler.mark_idle()
            return result

        return wrapper

    return decorator
