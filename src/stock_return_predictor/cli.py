from __future__ import annotations

import argparse
import json

from .config import ExperimentConfig
from .pipeline import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Leakage-safe Random Forest return forecasting experiment"
    )
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--start", default="2005-01-01")
    parser.add_argument("--end")
    parser.add_argument("--csv", dest="csv_path")
    parser.add_argument("--output-dir", default="outputs/spy")
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--embargo", type=int, default=2)
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--search-iterations", type=int, default=16)
    parser.add_argument("--refit-every", type=int, default=63)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--threshold-bps", type=float, default=5.0)
    parser.add_argument("--cost-bps", type=float, default=5.0)
    parser.add_argument("--bootstrap-samples", type=int, default=2_000)
    parser.add_argument("--block-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Reduce search, forest, and bootstrap sizes for a smoke run",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = ExperimentConfig(
        ticker=args.ticker,
        start=args.start,
        end=args.end,
        csv_path=args.csv_path,
        output_dir=args.output_dir,
        test_fraction=args.test_fraction,
        embargo=args.embargo,
        cv_splits=args.cv_splits,
        search_iterations=4 if args.quick else args.search_iterations,
        refit_every=args.refit_every,
        n_estimators=100 if args.quick else args.n_estimators,
        signal_threshold_bps=args.threshold_bps,
        transaction_cost_bps=args.cost_bps,
        bootstrap_samples=250 if args.quick else args.bootstrap_samples,
        bootstrap_block_size=args.block_size,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )
    summary = run_experiment(config)
    concise = {
        "output_dir": config.output_dir,
        "predictive_metrics": summary["predictive_metrics"],
        "performance_metrics": summary["performance_metrics"],
        "monte_carlo": {
            key: value
            for key, value in summary["monte_carlo"].items()
            if key.startswith("probability_") or key.startswith("annual_return_difference_")
        },
    }
    print(json.dumps(concise, indent=2))


if __name__ == "__main__":
    main()

