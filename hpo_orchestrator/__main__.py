"""Command line: one subcommand per stage. Stages never run each other; the test stage is never chained."""

from __future__ import annotations

import argparse
import logging
import sys

from . import run_analysis, run_confirm, run_explore, run_final_test, run_focus, run_noise_floor


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hpo-orchestrator", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_ in [("noise-floor", "measure the score spread of the reference configuration"),
                        ("explore", "stage 1: random-sampled rounds until importances settle"),
                        ("focus", "stage 2: TPE rounds over the relevant parameters until a plateau"),
                        ("confirm", "stage 3a: paired re-run of the top configurations on fresh seeds"),
                        ("analyze", "importances, their spread and plots for one study"),
                        ("test", "stage 3b: single-use test evaluation of the chosen configuration")]:
        p = sub.add_parser(name, help=help_)
        p.add_argument("--config", required=True, help="path to the protocol YAML file")
        if name == "analyze":
            p.add_argument("--study", help="study name (default: the current Explore study)")
        if name == "test":
            p.add_argument("--confirm-single-use", action="store_true", help="required: acknowledges single use")
            p.add_argument("--allow-repeat", action="store_true", help="evaluate again; recorded as a repeat use")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command == "noise-floor":
            run_noise_floor(args.config)
        elif args.command == "explore":
            run_explore(args.config)
        elif args.command == "focus":
            run_focus(args.config)
        elif args.command == "confirm":
            run_confirm(args.config)
        elif args.command == "analyze":
            run_analysis(args.config, args.study)
        else:
            print(run_final_test(args.config, args.confirm_single_use, args.allow_repeat))
    except (RuntimeError, PermissionError, ValueError, FileNotFoundError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
