import argparse
import sys
from pathlib import Path

from .dashboard import build_dashboard
from .emissions import intensity_for
from .energy_analysis import EnergyAnalysis
from .server_metrics import ServerMetrics


def _find_metrics(run_dir: Path) -> Path | None:
    matches = sorted(run_dir.glob("metrics_*.csv"))
    return matches[0] if matches else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="enerfl-dashboard",
        description="Build an energy dashboard from a run directory.",
    )
    parser.add_argument("run_dir", help="directory holding the per node files")
    parser.add_argument(
        "-o", "--output", default="dashboard.html", help="output html path"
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
        help="grid region for carbon intensity (e.g. USA-TVA)",
    )
    parser.add_argument(
        "--carbon-intensity",
        type=float,
        default=None,
        help="carbon intensity in gCO2/kWh (overrides --region)",
    )
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        parser.error(f"not a directory: {run_dir}")

    if args.carbon_intensity is not None:
        intensity = args.carbon_intensity
    elif args.region is not None:
        intensity = intensity_for(args.region)
    else:
        intensity = None

    analysis = EnergyAnalysis.load(
        str(run_dir), carbon_intensity_gco2_per_kwh=intensity
    )
    if not analysis.facts():
        print(f"no client energy found under {run_dir}", file=sys.stderr)

    metrics_path = Path(args.metrics) if args.metrics else _find_metrics(run_dir)
    server = ServerMetrics.from_csv(str(metrics_path)) if metrics_path else None

    title = args.title or run_dir.name or "EnerFL energy dashboard"
    try:
        build_dashboard(
            analysis, args.output, server=server, dark=args.dark, title=title
        )
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(args.output)
    return 0
