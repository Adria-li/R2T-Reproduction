import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from eval.plot import plot_r2t_mechanism
from src.config import load_config
from src.r2t import r2t_penalty
from src.sensitivity import load_reporting_csv
from src.truncation import NaiveTruncation

TAUS = [2**power for power in range(1, 10)]


def run_mechanism_illustration(query_id: int | None = None) -> Path:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    paths = cfg["paths"]
    dp = cfg["dp_params"]
    gs_q = int(dp["GS_Q"])
    eps = float(dp["eps"])
    beta = float(dp["beta"])
    if gs_q < TAUS[-1]:
        raise ValueError(f"GS_Q={gs_q} must be at least {TAUS[-1]} for this plot")

    reporting = load_reporting_csv(
        str(PROJECT_ROOT / paths["reporting_all_csv"])
    )
    query_groups = {
        int(group_id): group
        for group_id, group in reporting.groupby("query_id", sort=True)
    }
    if not query_groups:
        raise ValueError("Reporting data contains no queries")
    if query_id is None:
        query_id = next(iter(query_groups))
    if query_id not in query_groups:
        raise ValueError(f"query_id={query_id} is not present in reporting data")

    sensitivities = query_groups[query_id].groupby("c_custkey").size()
    oracle = NaiveTruncation(sensitivities)
    truncated_counts = [oracle(tau) for tau in TAUS]
    penalized_counts = [
        count - r2t_penalty(tau, gs_q, eps, beta)
        for tau, count in zip(TAUS, truncated_counts)
    ]

    output_path = PROJECT_ROOT / paths["mechanism_plot"]
    plot_r2t_mechanism(
        TAUS,
        truncated_counts,
        penalized_counts,
        query_id,
        gs_q,
        eps,
        beta,
        output_path,
    )
    print(f"Illustration saved to: {output_path}")
    print(f"Selected query_id={query_id}; no random noise was added.")
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Plot the R2T truncation curve and its penalized scores."
    )
    parser.add_argument(
        "--query-id",
        type=int,
        help="query to illustrate (defaults to the smallest query_id)",
    )
    args = parser.parse_args(argv)
    run_mechanism_illustration(args.query_id)


if __name__ == "__main__":
    main()
