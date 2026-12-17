"""Command-line entry point for the analyst factor research project."""

import argparse
import sqlite3
import sys
from typing import Optional, Sequence
from pathlib import Path


STAGES = ("data", "factors", "preprocessing", "evaluation", "portfolio", "backtest")
ORGANIZATION_STAGES = ("data-organize", "data-inventory")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse CLI arguments and report the current availability of the requested run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=(*STAGES, *ORGANIZATION_STAGES, "data-audit", "panel-design", "panel-build", "baseline-factors", "analyst-consensus", "analyst-revision", "analyst-dispersion", "analyst-attention", "factor-integration", "factor-preprocessing", "factor-evaluation", "factor-combination", "composite-evaluation", "performance", "research-full"),
        help="Run one research stage. Omit this option to run the full pipeline.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Scan and write an organization plan without moving files.")
    mode.add_argument("--apply", action="store_true", help="Apply an explicitly reviewed organization plan.")
    parser.add_argument("--plan-sha256", help="Exact SHA-256 of the reviewed plan, required with --apply.")
    parser.add_argument("--source", type=Path, help="Override the desktop source directory for an inventory or plan.")
    parser.add_argument("--period", choices=("development","train","validation","test","extension"), default="development", help="Fast research period; test/extension require --unlock-test.")
    parser.add_argument("--scheme", choices=("main","extended"), default="main", help="Registered sample-split scheme.")
    parser.add_argument("--debug", action="store_true", help="Use a small deterministic security-month subset for pipeline checks.")
    parser.add_argument("--unlock-test", action="store_true", help="Explicitly enable independent test or extension period.")
    arguments = parser.parse_args(argv)

    if arguments.apply and (arguments.stage != "data-organize" or not arguments.plan_sha256):
        parser.error("--apply requires --stage data-organize and --plan-sha256")
    if arguments.plan_sha256 and not arguments.apply:
        parser.error("--plan-sha256 requires --apply")
    if (arguments.dry_run or arguments.source) and arguments.stage not in ORGANIZATION_STAGES:
        parser.error("--dry-run and --source are available only for data organization or inventory")
    fast={"factor-preprocessing","factor-evaluation","factor-combination","composite-evaluation","backtest","performance","research-full"}
    if arguments.stage is None:
        arguments.stage="research-full"
    if arguments.stage in fast:
        if arguments.period in {"test","extension"} and not arguments.unlock_test:
            parser.error("test/extension requires explicit --unlock-test; fix training choices first")
        from analyst_factors.research_pipeline.stages import run as run_fast
        try:
            for output in run_fast(Path(__file__).resolve().parent,arguments.stage,
                                   period=arguments.period,debug=arguments.debug,scheme=arguments.scheme):
                print(output)
        except (OSError,ValueError,KeyError,sqlite3.Error) as error:
            print(f"Error: {error}",file=sys.stderr)
            return 1
        return 0
    if arguments.stage in {"panel-build", "baseline-factors", "analyst-consensus", "analyst-revision", "analyst-dispersion", "analyst-attention", "factor-integration"}:
        if arguments.stage == "panel-build":
            from analyst_factors.data.panel_build import run
        elif arguments.stage == "baseline-factors":
            from analyst_factors.factors.baseline_stage import run
        elif arguments.stage == "analyst-consensus":
            from analyst_factors.analyst.consensus_stage import run
        elif arguments.stage == "analyst-revision":
            from analyst_factors.analyst.revision_stage import run
        elif arguments.stage == "analyst-dispersion":
            from analyst_factors.analyst.dispersion_stage import run
        elif arguments.stage == "factor-integration":
            from analyst_factors.factors.integration_stage import run
        else:
            from analyst_factors.analyst.attention_stage import run
        try:
            print(run(Path(__file__).resolve().parent))
        except (OSError, ValueError, KeyError, sqlite3.Error) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        return 0
    if arguments.stage == "panel-design":
        from analyst_factors.data.panel_diagnostics import run

        try:
            print(run(Path(__file__).resolve().parent))
        except (OSError, ValueError, KeyError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        return 0
    if arguments.stage == "data-audit":
        from analyst_factors.data.audit_stage import run

        try:
            run(Path(__file__).resolve().parent)
        except (OSError, ValueError, KeyError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        return 0
    if arguments.stage in ORGANIZATION_STAGES:
        from analyst_factors.data.organization_stage import run

        try:
            run(Path(__file__).resolve().parent, arguments)
        except (OSError, ValueError, KeyError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        return 0

    requested_run = (
        f"Research stage '{arguments.stage}'"
        if arguments.stage is not None
        else "The full research pipeline"
    )
    print(f"Error: {requested_run} is not implemented yet.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
