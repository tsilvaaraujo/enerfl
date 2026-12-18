import csv
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from ..energy.types import Domain
from .closure import check_closure
from .emissions import emissions_kg
from .phases import PhaseLog, attribute_by_domain
from .timeseries import EnergyTimeSeries

_META_SUFFIX = ".meta.json"

_EMPTY_LOG = PhaseLog([])

HEADER = ["run_id", "host", "kind", "name", "value"]

PHASE_ENERGY = "phase_energy_j"
PHASE_SECONDS = "phase_seconds"
PHASE_UNATTRIBUTED = "phase_unattributed_j"
DOMAIN_ENERGY = "domain_energy_j"
CLOSURE_ENERGY = "closure_j"
CLOSURE_CLOSED = "closure_closed"
EMISSIONS = "emissions_kg"
SELF_COST = "self_cost"
SELF_COST_SITE = "self_cost_site"

_SELF_COST_SCALARS = (
    "cpu_seconds",
    "guarded_seconds",
    "intrusion_fraction",
    "setup_seconds",
)


@dataclass(frozen=True)
class ClientRun:
    host: str
    energy: EnergyTimeSeries
    phases: PhaseLog | None = None
    timings: Mapping[str, float] = field(default_factory=dict)
    payload_bytes: Mapping[str, int] = field(default_factory=dict)
    reference_joules: float | None = None
    self_cost: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Fact:
    run_id: str
    host: str
    kind: str
    name: str
    value: float


class EnergyAnalysis:
    def __init__(self, facts: Iterable[Fact]) -> None:
        self._facts = list(facts)

    @classmethod
    def from_clients(
        cls,
        clients: Iterable[ClientRun],
        *,
        job_id: str | None = None,
        algorithm: str | None = None,
        domain: Domain = Domain.NODE,
        tolerance: float = 0.10,
        carbon_intensity_gco2_per_kwh: float | None = None,
    ) -> "EnergyAnalysis":
        run_id = job_id or algorithm or "run"
        facts: list[Fact] = []
        for client in clients:
            host = client.host
            attribution = attribute_by_domain(
                client.energy, client.phases or _EMPTY_LOG, domain
            )
            if carbon_intensity_gco2_per_kwh is not None:
                facts.append(
                    Fact(
                        run_id,
                        host,
                        EMISSIONS,
                        "",
                        emissions_kg(
                            attribution.total_joules,
                            carbon_intensity_gco2_per_kwh,
                        ),
                    )
                )
            for entry in attribution.phases:
                facts.append(Fact(run_id, host, PHASE_ENERGY, entry.phase, entry.joules))
                facts.append(
                    Fact(
                        run_id,
                        host,
                        PHASE_SECONDS,
                        entry.phase,
                        entry.duration_ns / 1e9,
                    )
                )
            facts.append(
                Fact(
                    run_id,
                    host,
                    PHASE_UNATTRIBUTED,
                    "",
                    attribution.unattributed_joules,
                )
            )
            span = client.energy.span()
            for domain_value in client.energy.domains():
                total = (
                    client.energy.domain_energy_in_window(
                        domain_value, span[0], span[1]
                    )
                    if span
                    else 0.0
                )
                facts.append(
                    Fact(run_id, host, DOMAIN_ENERGY, domain_value.value, total)
                )
            closure = check_closure(
                client.energy,
                reference_joules=client.reference_joules,
                tolerance=tolerance,
            )
            for term in closure.terms:
                facts.append(Fact(run_id, host, CLOSURE_ENERGY, term.label, term.joules))
            facts.append(
                Fact(run_id, host, CLOSURE_CLOSED, "", 1.0 if closure.closed else 0.0)
            )
            facts.extend(_self_cost_facts(run_id, host, client.self_cost))
        return cls(facts)

    @classmethod
    def load(
        cls,
        run_dir: str,
        *,
        job_id: str | None = None,
        algorithm: str | None = None,
        domain: Domain = Domain.NODE,
        tolerance: float = 0.10,
        carbon_intensity_gco2_per_kwh: float | None = None,
    ) -> "EnergyAnalysis":
        return cls.from_clients(
            load_clients(run_dir),
            job_id=job_id,
            algorithm=algorithm,
            domain=domain,
            tolerance=tolerance,
            carbon_intensity_gco2_per_kwh=carbon_intensity_gco2_per_kwh,
        )

    @classmethod
    def read_csv(cls, path: str) -> "EnergyAnalysis":
        with open(path, newline="") as handle:
            facts = [
                Fact(
                    row["run_id"],
                    row["host"],
                    row["kind"],
                    row["name"],
                    float(row["value"]),
                )
                for row in csv.DictReader(handle)
            ]
        return cls(facts)

    def write_csv(self, path: str) -> None:
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(HEADER)
            for fact in self._facts:
                writer.writerow(
                    [fact.run_id, fact.host, fact.kind, fact.name, fact.value]
                )

    def facts(self) -> list[Fact]:
        return list(self._facts)

    def phase_energy(self) -> dict[str, dict[str, tuple[float, float]]]:
        joules: dict[str, dict[str, float]] = {}
        seconds: dict[str, dict[str, float]] = {}
        for fact in self._facts:
            if fact.kind == PHASE_ENERGY:
                joules.setdefault(fact.host, {})[fact.name] = fact.value
            elif fact.kind == PHASE_SECONDS:
                seconds.setdefault(fact.host, {})[fact.name] = fact.value
        return {
            host: {
                phase: (value, seconds.get(host, {}).get(phase, 0.0))
                for phase, value in phases.items()
            }
            for host, phases in joules.items()
        }

    def emissions(self) -> dict[str, float]:
        return {
            fact.host: fact.value
            for fact in self._facts
            if fact.kind == EMISSIONS
        }

    def domain_energy(self) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for fact in self._facts:
            if fact.kind == DOMAIN_ENERGY:
                result.setdefault(fact.host, {})[fact.name] = fact.value
        return result

    def closures(self) -> dict[str, tuple[dict[str, float], bool]]:
        terms: dict[str, dict[str, float]] = {}
        closed: dict[str, bool] = {}
        for fact in self._facts:
            if fact.kind == CLOSURE_ENERGY:
                terms.setdefault(fact.host, {})[fact.name] = fact.value
            elif fact.kind == CLOSURE_CLOSED:
                closed[fact.host] = fact.value != 0.0
        return {
            host: (host_terms, closed.get(host, False))
            for host, host_terms in terms.items()
        }

    def self_cost(self) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for fact in self._facts:
            if fact.kind == SELF_COST:
                result.setdefault(fact.host, {})[fact.name] = fact.value
        return result

    def self_cost_sites(self) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for fact in self._facts:
            if fact.kind == SELF_COST_SITE:
                result.setdefault(fact.host, {})[fact.name] = fact.value
        return result


def _self_cost_facts(
    run_id: str, host: str, self_cost: Mapping[str, object]
) -> list[Fact]:
    facts: list[Fact] = []
    for key in _SELF_COST_SCALARS:
        value = self_cost.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            facts.append(Fact(run_id, host, SELF_COST, key, float(value)))
    sites = self_cost.get("guarded_sites")
    if isinstance(sites, Mapping):
        for site, seconds in sites.items():
            if isinstance(seconds, (int, float)) and not isinstance(seconds, bool):
                facts.append(
                    Fact(run_id, host, SELF_COST_SITE, str(site), float(seconds))
                )
    return facts


def _self_cost(meta_path: Path) -> dict:
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, ValueError):
        return {}
    value = meta.get("self_cost")
    return value if isinstance(value, dict) else {}


def _reference_joules(meta_path: Path) -> float | None:
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, ValueError):
        return None
    value = meta.get("reference_joules")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def load_clients(run_dir: str) -> list[ClientRun]:
    clients: list[ClientRun] = []
    for meta_path in sorted(Path(run_dir).rglob(f"*{_META_SUFFIX}")):
        host = meta_path.name[: -len(_META_SUFFIX)]
        host_dir = meta_path.parent
        energy_path = host_dir / f"{host}.csv"
        if not energy_path.exists():
            continue
        try:
            energy = EnergyTimeSeries.from_csv(str(energy_path))
        except (KeyError, ValueError):
            continue
        events_path = host_dir / f"{host}.events.csv"
        phases = (
            PhaseLog.from_csv(str(events_path)) if events_path.exists() else None
        )
        clients.append(
            ClientRun(
                host,
                energy,
                phases=phases,
                reference_joules=_reference_joules(meta_path),
                self_cost=_self_cost(meta_path),
            )
        )
    return clients
