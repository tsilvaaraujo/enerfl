import subprocess
from collections.abc import Callable
from dataclasses import dataclass

from ..scheduler import scheduler_info

CommandRunner = Callable[[list[str]], str]

_SACCT_FORMAT = "JobID,ConsumedEnergyRaw"


def _default_runner(args: list[str]) -> str:
    completed = subprocess.run(
        args, capture_output=True, text=True, check=True, timeout=30
    )
    return completed.stdout


@dataclass(frozen=True)
class JobEnergy:
    by_step: dict[str, float]
    total_joules: float

    def step(self, name: str) -> float | None:
        return self.by_step.get(name)


def _total(by_step: dict[str, float]) -> float:
    steps = {name: value for name, value in by_step.items() if "." in name}
    if steps:
        return sum(steps.values())
    return sum(by_step.values())


def parse_sacct_energy(output: str) -> JobEnergy:
    by_step: dict[str, float] = {}
    for line in output.splitlines():
        fields = line.split("|")
        if len(fields) < 2:
            continue
        step = fields[0].strip()
        raw = fields[1].strip()
        if not step or not raw:
            continue
        try:
            by_step[step] = float(raw)
        except ValueError:
            continue
    return JobEnergy(by_step, _total(by_step))


def _resolve_job_id(job_id: str | int | None) -> str:
    if job_id is not None:
        return str(job_id)
    info = scheduler_info()
    resolved = info.get("job_id") if info else None
    if not resolved:
        raise ValueError("no job id given and none found in the environment")
    return str(resolved)


def read_sacct_energy(
    job_id: str | int | None = None, *, run: CommandRunner = _default_runner
) -> JobEnergy:
    args = ["sacct", "-j", _resolve_job_id(job_id), "-n", "-P", f"--format={_SACCT_FORMAT}"]
    return parse_sacct_energy(run(args))
