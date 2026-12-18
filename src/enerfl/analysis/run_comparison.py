import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from .server_metrics import ServerMetrics

_NAME_RE = re.compile(
    r"^metrics_(?P<dataset>[^_]+)_(?P<algorithm>[^_]+)_(?P<model>.+?)"
    r"_c(?P<clients>\d+)_.*?(?P<job_id>\d+)$"
)

_SUMMARY_METRICS = (
    "num_rounds",
    "total_energy_joules",
    "total_emissions_kg",
    "total_bytes",
    "total_time",
    "profiler_self_time",
    "profiler_intrusion_fraction",
)

_META_COLUMNS = ("dataset", "model", "algorithm", "clients", "job_id")

_METRIC_COLUMNS = (
    "num_rounds",
    "total_energy_joules",
    "energy_per_round",
    "final_accuracy",
    "profiler_intrusion_fraction",
    "profiler_self_time",
    "total_emissions_kg",
    "total_bytes",
    "total_time",
)


@dataclass(frozen=True)
class RunSummary:
    path: str
    dataset: str
    algorithm: str
    model: str
    clients: int | None
    job_id: str
    metrics: dict[str, float] = field(default_factory=dict)


def parse_run_name(stem: str) -> dict:
    match = _NAME_RE.match(stem)
    if match is None:
        return {}
    data = match.groupdict()
    return {
        "dataset": data["dataset"],
        "algorithm": data["algorithm"],
        "model": data["model"],
        "clients": int(data["clients"]),
        "job_id": data["job_id"],
    }


def load_run(metrics_csv: str) -> RunSummary:
    path = Path(metrics_csv)
    name = parse_run_name(path.stem)
    server = ServerMetrics.from_csv(metrics_csv)

    metrics: dict[str, float] = {}
    for key in _SUMMARY_METRICS:
        value = server.run_total(key)
        if value is not None:
            metrics[key] = value

    rounds = server.rounds()
    if rounds and "num_rounds" not in metrics:
        metrics["num_rounds"] = float(len(rounds))

    energy = metrics.get("total_energy_joules")
    num_rounds = metrics.get("num_rounds")
    if energy is not None and num_rounds:
        metrics["energy_per_round"] = energy / num_rounds

    accuracy = server.round_series("accuracy_evaluate")
    if accuracy:
        metrics["final_accuracy"] = accuracy[max(accuracy)]

    return RunSummary(
        path=str(path),
        dataset=name.get("dataset", "unknown"),
        algorithm=name.get("algorithm", "unknown"),
        model=name.get("model", "unknown"),
        clients=name.get("clients"),
        job_id=name.get("job_id", ""),
        metrics=metrics,
    )


def load_runs(root: str) -> list[RunSummary]:
    summaries: list[RunSummary] = []
    for metrics_csv in sorted(Path(root).rglob("metrics_*.csv")):
        try:
            summaries.append(load_run(str(metrics_csv)))
        except (OSError, ValueError, KeyError):
            continue
    return summaries


def _summary_row(summary: RunSummary) -> dict:
    row: dict = {
        "dataset": summary.dataset,
        "model": summary.model,
        "algorithm": summary.algorithm,
        "clients": summary.clients,
        "job_id": summary.job_id,
    }
    row.update(summary.metrics)
    return row


def summary_rows(summaries) -> list[dict]:
    return [_summary_row(summary) for summary in summaries]


def comparison_columns(rows) -> list[str]:
    columns = list(_META_COLUMNS) + list(_METRIC_COLUMNS)
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    return columns


def write_comparison_csv(summaries, path: str) -> None:
    rows = summary_rows(summaries)
    columns = comparison_columns(rows)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
