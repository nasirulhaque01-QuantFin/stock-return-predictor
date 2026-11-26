from __future__ import annotations

import argparse
import json

from .config import PortfolioConfig
from .portfolio_pipeline import run_portfolio_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Purged cross-sectional Random Forest portfolio experiment"
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=list(PortfolioConfig().tickers),
        help="Fixed research universe (space-separated)",
    )
    parser.add_argument("--start", default="2008-01-01")
    parser.add_argument("--end")
    parser.add_argument("--data-dir", default="data/portfolio")
    parser.add_argument("--output-dir", default="outputs/portfolio")
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--embargo", type=int, default=2)
    parser.add_argument("--cv-splits", type=int, default=4)
    parser.add_argument("--search-iterations", type=int, default=12)
    parser.add_argument("--refit-every", type=int, default=63)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--tail-fraction", type=float, default=0.20)
    parser.add_argument("--gross-leverage", type=float, default=1.0)
    parser.add_argument("--max-weight", type=float, default=0.25)
    parser.add_argument("--cost-bps", type=float, default=5.0)
    parser.add_argument("--bootstrap-samples", type=int, default=2_000)
    parser.add_argument("--block-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--quick", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = PortfolioConfig(
        tickers=tuple(ticker.upper() for ticker in args.tickers),
        start=args.start,
        end=args.end,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        test_fraction=args.test_fraction,
        embargo_dates=args.embargo,
        cv_splits=args.cv_splits,
        search_iterations=3 if args.quick else args.search_iterations,
        refit_every=args.refit_every,
        n_estimators=75 if args.quick else args.n_estimators,
        tail_fraction=args.tail_fraction,
        gross_leverage=args.gross_leverage,
        max_weight=args.max_weight,
        transaction_cost_bps=args.cost_bps,
        bootstrap_samples=250 if args.quick else args.bootstrap_samples,
        bootstrap_block_size=args.block_size,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )
    summary = run_portfolio_experiment(config)
    print(
        json.dumps(
            {
                "output_dir": config.output_dir,
                "sample": summary["sample"],
                "predictive_metrics": summary["predictive_metrics"],
                "performance_metrics": {
                    name: summary["performance_metrics"][name]
                    for name in (
                        "random_forest",
                        "ridge",
                        "momentum",
                        "equal_weight_buy_hold",
                    )
                },
                "bootstrap": summary["bootstrap"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
