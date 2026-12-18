import argparse
import os
import sys
from pathlib import Path

from .dashboard import build_dashboard
from .emissions import intensity_for
from .energy_analysis import EnergyAnalysis
from .server_metrics import ServerMetrics


def _find_metrics(run_dir: Path) -> Path | None:
    matches = sorted(run_dir.rglob("metrics_*.csv"))
    return matches[0] if matches else None


def _resolve_intensity(
    region: str | None, carbon_intensity: float | None
) -> float | None:
    if carbon_intensity is not None:
        return carbon_intensity
    if region is not None:
        return intensity_for(region)
    env_intensity = os.environ.get("ENERFL_CARBON_INTENSITY")
    if env_intensity:
        try:
            return float(env_intensity)
        except ValueError:
            pass
    env_region = os.environ.get("ENERFL_CARBON_REGION")
    if env_region:
        return intensity_for(env_region)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="enerfl-dashboard",
        description="Build an energy dashboard from a run directory.",
    )
    parser.add_argument(
        "run_dir",
        nargs="?",
        default=".",
        help="run directory holding the per node files (default: current directory)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="output html path (default: dashboard.html inside the run directory)",
    )
    parser.add_argument(
        "--metrics",
        default=None,
        help="server metrics csv (default: metrics_*.csv in the run directory)",
    )
    parser.add_argument("--title", default=None, help="page title")
    parser.add_argument("--dark", action="store_true", help="use the dark theme")
    parser.add_argument(
        "--region",
        default=None,
        help="grid region for carbon intensity (e.g. USA-TVA); defaults to $ENERFL_CARBON_REGION",
    )
    parser.add_argument(
        "--carbon-intensity",
        type=float,
        default=None,
        help="carbon intensity in gCO2/kWh (overrides --region); defaults to $ENERFL_CARBON_INTENSITY",
    )
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        parser.error(f"not a directory: {run_dir}")

    intensity = _resolve_intensity(args.region, args.carbon_intensity)

    analysis = EnergyAnalysis.load(
        str(run_dir), carbon_intensity_gco2_per_kwh=intensity
    )
    if not analysis.facts():
        print(f"no client energy found under {run_dir}", file=sys.stderr)

    metrics_path = Path(args.metrics) if args.metrics else _find_metrics(run_dir)
    server = ServerMetrics.from_csv(str(metrics_path)) if metrics_path else None

    output = args.output or str(run_dir / "dashboard.html")
    title = args.title or run_dir.resolve().name or "EnerFL energy dashboard"
    try:
        build_dashboard(
            analysis, output, server=server, dark=args.dark, title=title
        )
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(output)
    return 0
