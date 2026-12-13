"""Compare BP filters on identical simulated measurements."""

import argparse
import sys
from pathlib import Path

from bp_filters.filters import FILTERS

from .experiment import mean_distances, run_trial, write_metrics
from .scenarios import SCENARIOS


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="bp-simulate",
        description=__doc__,
        epilog="Try bp-simulate --scenario crossing --filters bp-ekf bp-pf ne_bp --seed 7",
    )
    parser.add_argument(
        "--filters",
        nargs="+",
        default=["all"],
        metavar="NAME",
        help="Choose " + ", ".join(FILTERS) + ", or all compatible filters (default)",
    )
    parser.add_argument(
        "--scenario",
        choices=(*SCENARIOS, "extended"),
        metavar="NAME",
        help="Choose " + ", ".join(SCENARIOS) + " or extended (ETT only)",
    )
    parser.add_argument("--scans", type=int, default=101, help="Frames per trial (default 101)")
    parser.add_argument(
        "--dimensions",
        type=int,
        choices=(2, 3),
        default=2,
        help="Point-target dimensions (default 2). In 3D range-bearing adds elevation.",
    )
    parser.add_argument(
        "--trials", type=int, default=1, help="Independent Monte Carlo trials (default 1)"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="First trial seed, incremented by one per trial"
    )
    parser.add_argument(
        "--clutter-rate",
        type=float,
        help="Mean false detections per scan (10 point, 15 extended)",
    )
    parser.add_argument(
        "--measurement-model",
        choices=("cartesian", "range-bearing"),
        help="Default cartesian for point targets, range-bearing for extended",
    )
    parser.add_argument(
        "--features",
        action="store_true",
        help="Simulate detector scores and appearance for point targets",
    )
    parser.add_argument(
        "--particles", type=int, default=1024, help="Particles per track for BP-PF and NE_BP"
    )
    parser.add_argument("--output", type=Path, help="Save per-scan scores to this CSV file")
    parser.add_argument("--plot", type=Path, help="Save a figure, e.g. results/crossing.png")
    args = parser.parse_args()
    if args.particles < 2:
        parser.error("--particles must be at least 2")
    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.plot and args.plot.is_dir():
        parser.error("--plot needs a file name")
    if args.output and args.output.is_dir():
        parser.error("--output needs a file name")
    # Resolve the default extension before checking for collisions with the CSV.
    if args.plot and not args.plot.suffix:
        args.plot = args.plot.with_suffix(".png")
    if args.output and args.plot and args.output.resolve() == args.plot.resolve():
        parser.error("Choose different paths for the CSV and the figure")

    try:
        trials = [
            run_trial(
                args.filters,
                scenario=args.scenario,
                seed=args.seed + i,
                scans=args.scans,
                clutter_rate=args.clutter_rate,
                num_particles=args.particles,
                features=args.features,
                measurement_model=args.measurement_model,
                dimensions=args.dimensions,
            )
            for i in range(args.trials)
        ]
        first = trials[0]
        sensor = first.measurement_model
        if first.dimensions == 3:
            sensor = f"3D | {sensor}"
        print(
            f"{first.scenario} | {sensor} | features {first.features} | "
            f"{args.scans} scan{'s' if args.scans != 1 else ''} | "
            f"{args.trials} trial{'s' if args.trials != 1 else ''} | first seed {args.seed}"
        )
        print("Filter       Mean GOSPA (m)     Capped scans")
        for name in first.scores:
            count = 0
            for trial in trials:
                capped = [i for i, ok in enumerate(trial.bp_converged[name]) if not ok]
                count += len(capped)
                if capped:
                    print(
                        f"{name} reached the BP iteration limit at seed {trial.seed}, scans {capped}. "
                        "These estimates use the last pass.",
                        file=sys.stderr,
                    )
            print(f"{name:<12} {mean_distances(trials, name).mean():>10.3f} {count:>17d}")
        if args.output:
            write_metrics(args.output, trials)
        if args.plot:
            from .plot import plot_results

            plot_results(args.plot, trials, first.scenario)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
