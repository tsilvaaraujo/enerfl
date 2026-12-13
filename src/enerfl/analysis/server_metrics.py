import csv

_STAGE_TIMES = (
    "initial_evaluation_time",
    "configure_train_time",
    "send_receive_train_time",
    "weight_aggregation_train_time",
    "global_model_update_train_time",
    "configure_evaluate_time",
    "send_receive_evaluate_time",
    "metric_aggregation_evaluate_time",
    "server_evaluation_time",
)


def _as_float(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


class ServerMetrics:
    def __init__(self, rows: list[dict[str, float]]) -> None:
        self._rows = list(rows)

    @classmethod
    def from_csv(cls, path: str) -> "ServerMetrics":
        rows: list[dict[str, float]] = []
        with open(path, newline="") as handle:
            for raw in csv.DictReader(handle):
                row: dict[str, float] = {}
                for name, value in raw.items():
                    if value is None or value == "":
                        continue
                    number = _as_float(value)
                    if number is not None:
                        row[name] = number
                rows.append(row)
        return cls(rows)

    def rounds(self) -> list[int]:
        return sorted(int(row["round"]) for row in self._rows if "round" in row)

    def round_series(self, name: str) -> dict[int, float]:
        return {
            int(row["round"]): row[name]
            for row in self._rows
            if "round" in row and name in row
        }

    def run_total(self, name: str) -> float | None:
        value: float | None = None
        for row in self._rows:
            if name in row:
                value = row[name]
        return value

    def stage_seconds(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for stage in _STAGE_TIMES:
            series = self.round_series(stage)
            if series:
                totals[stage] = sum(series.values())
        return totals

    def communication(self) -> dict[str, float | None]:
        return {
            "sent": self.run_total("total_bytes_sent"),
            "received": self.run_total("total_bytes_received"),
            "total": self.run_total("total_bytes"),
        }

    def carbon(self) -> dict[str, float | None]:
        return {
            "energy_joules": self.run_total("total_energy_joules"),
            "emissions_kg": self.run_total("total_emissions_kg"),
        }
