import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from eval.plot import plot_sensitivity_results
from src.config import load_config
from src.metrics import trimmed_mean
from src.r2t import r2t
from src.sensitivity import compute_sensitivities, load_reporting_csv
from src.truncation import NaiveTruncation

GS_Q_VALUES = [10**2, 10**3, 10**4, 10**5, 10**6]
EPSILON_VALUES = [0.1, 0.5, 1.0, 2.0, 5.0]


@dataclass(frozen=True)
class RepresentativeQuery:
    query_id: int
    truth: int
    ds_q: int
    oracle: NaiveTruncation
    label: str


def load_sensitivity_context() -> tuple[dict[str, Any], dict[str, Any], list[RepresentativeQuery]]:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    dp = cfg["dp_params"]
    if dp["repetitions"] <= 2 * dp["trim_each_end"]:
        raise ValueError("repetitions must be greater than twice trim_each_end")

    paths = cfg["paths"]
    queries = _load_representative_queries(
        PROJECT_ROOT / paths["reporting_all_csv"],
        PROJECT_ROOT / paths["ground_truth_csv"],
    )
    return cfg, dp, queries


def _load_representative_queries(
    reporting_path: Path, truth_path: Path
) -> list[RepresentativeQuery]:
    reporting = load_reporting_csv(str(reporting_path))
    truth = pd.read_csv(truth_path)

    required_columns = {"query_id", "true_count"}
    if not required_columns.issubset(truth.columns):
        raise ValueError("Ground truth CSV must contain query_id and true_count columns")
    if truth["query_id"].duplicated().any():
        raise ValueError("Ground truth CSV contains duplicate query_id values")

    groups = {
        int(query_id): group
        for query_id, group in reporting.groupby("query_id", sort=True)
    }
    truth_by_id = truth.set_index("query_id")["true_count"]
    if set(groups) != set(truth_by_id.index):
        raise ValueError(
            "Reporting data and ground truth contain different query_id values"
        )

    queries = []
    for query_id, query_data in groups.items():
        true_answer = int(truth_by_id.loc[query_id])
        if len(query_data) != true_answer:
            raise ValueError(
                f"query_id={query_id}: {len(query_data)} reporting rows "
                f"do not match truth {true_answer}"
            )

        sensitivities, ds_q = compute_sensitivities(query_data)
        if ds_q <= 0:
            raise ValueError(f"query_id={query_id}: DS_Q must be positive")

        oracle = NaiveTruncation(sensitivities)
        if oracle(ds_q) != true_answer:
            raise ValueError(
                f"query_id={query_id}: Q(DS_Q)={oracle(ds_q)} "
                f"does not match truth {true_answer}"
            )
        queries.append((query_id, true_answer, ds_q, oracle))

    smallest = min(queries, key=lambda query: (query[2], query[0]))
    largest = max(queries, key=lambda query: (query[2], -query[0]))
    if smallest[0] == largest[0]:
        raise ValueError("Cannot select distinct small-DS_Q and large-DS_Q queries")

    return [
        RepresentativeQuery(*smallest, label="DS_Q small"),
        RepresentativeQuery(*largest, label="DS_Q large"),
    ]


def run_sweep(
    queries: list[RepresentativeQuery],
    x_values: list[float],
    x_column: str,
    fixed_gs_q: int,
    fixed_eps: float,
    beta: float,
    repetitions: int,
    trim_each_end: int,
    random_seed: int,
) -> pd.DataFrame:
    rows = []
    for query in queries:
        for x_value in x_values:
            gs_q = int(x_value) if x_column == "GS_Q" else fixed_gs_q
            eps = float(x_value) if x_column == "eps" else fixed_eps
            if gs_q < query.ds_q:
                raise ValueError(
                    f"query_id={query.query_id}: GS_Q={gs_q} must be at least "
                    f"DS_Q={query.ds_q}"
                )
            if eps <= 0:
                raise ValueError("eps must be positive")

            rng = np.random.default_rng(
                np.random.SeedSequence([random_seed, query.query_id])
            )
            r2t_errors = []
            naive_errors = []
            for _ in range(repetitions):
                estimate = r2t(query.oracle, gs_q, eps, beta, rng=rng)
                naive_estimate = query.truth + rng.laplace(0.0, gs_q / eps)
                r2t_errors.append(abs(estimate - query.truth))
                naive_errors.append(abs(naive_estimate - query.truth))

            r2t_error = trimmed_mean(r2t_errors, trim_each_end)
            naive_error = trimmed_mean(naive_errors, trim_each_end)
            rows.append(
                {
                    "representative": query.label,
                    "query_id": query.query_id,
                    "truth": query.truth,
                    "DS_Q": query.ds_q,
                    "GS_Q": gs_q,
                    "eps": eps,
                    "beta": beta,
                    "repetitions": repetitions,
                    "trim_each_end": trim_each_end,
                    "r2t_mean_abs_error": r2t_error,
                    "naive_mean_abs_error": naive_error,
                    "naive_over_r2t": (
                        naive_error / r2t_error if r2t_error else np.inf
                    ),
                }
            )
    return pd.DataFrame(rows)


def verify_gs_q_baseline(
    gs_q_results: pd.DataFrame, main_results_path: Path, gs_q: int
) -> None:
    main_results = pd.read_csv(main_results_path, float_precision="round_trip")
    for query_id in gs_q_results["query_id"].unique():
        sweep_row = gs_q_results[
            (gs_q_results["query_id"] == query_id)
            & (gs_q_results["GS_Q"] == gs_q)
        ]
        main_row = main_results[main_results["query_id"] == query_id]
        if len(sweep_row) != 1 or len(main_row) != 1:
            raise ValueError(
                f"Expected exactly one main and GS_Q={gs_q} result for "
                f"query_id={query_id}"
            )
        for column in ("DS_Q", "r2t_mean_abs_error", "naive_mean_abs_error"):
            if not np.isclose(
                float(sweep_row.iloc[0][column]),
                float(main_row.iloc[0][column]),
                rtol=0.0,
                atol=1e-12,
            ):
                raise ValueError(
                    f"GS_Q={gs_q} result for query_id={query_id} does not match "
                    f"the main experiment in column {column}"
                )


def save_sensitivity_results(
    results: pd.DataFrame,
    x_column: str,
    x_values: list[float],
    x_label: str,
    title: str,
    csv_path: Path,
    plot_path: Path,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(csv_path, index=False)
    plot_sensitivity_results(
        results, x_column, x_values, x_label, title, plot_path
    )
    print(f"Results saved to: {csv_path}")
    print(f"Plot saved to: {plot_path}")


def print_representative_queries(queries: list[RepresentativeQuery]) -> None:
    print(
        "Representative queries: "
        + ", ".join(
            f"{query.label} = query {query.query_id} (DS_Q={query.ds_q})"
            for query in queries
        )
    )


def run_gs_q_experiment() -> pd.DataFrame:
    cfg, dp, queries = load_sensitivity_context()
    fixed_gs_q = dp["GS_Q"]
    if fixed_gs_q not in GS_Q_VALUES:
        raise ValueError(
            f"Configured GS_Q={fixed_gs_q} must be included in {GS_Q_VALUES}"
        )
    if any(min(GS_Q_VALUES) < query.ds_q for query in queries):
        raise ValueError("Every GS_Q sweep value must be at least each selected DS_Q")

    results = run_sweep(
        queries,
        GS_Q_VALUES,
        "GS_Q",
        fixed_gs_q,
        dp["eps"],
        dp["beta"],
        dp["repetitions"],
        dp["trim_each_end"],
        dp["random_seed"],
    )
    paths = cfg["paths"]
    verify_gs_q_baseline(
        results,
        PROJECT_ROOT / paths["main_results_csv"],
        fixed_gs_q,
    )
    save_sensitivity_results(
        results,
        "GS_Q",
        GS_Q_VALUES,
        "GS_Q",
        "Error vs GS_Q",
        PROJECT_ROOT / paths["gs_q_results_csv"],
        PROJECT_ROOT / paths["gs_q_results_plot"],
    )
    print_representative_queries(queries)
    return results


def run_epsilon_experiment() -> pd.DataFrame:
    cfg, dp, queries = load_sensitivity_context()
    results = run_sweep(
        queries,
        EPSILON_VALUES,
        "eps",
        dp["GS_Q"],
        dp["eps"],
        dp["beta"],
        dp["repetitions"],
        dp["trim_each_end"],
        dp["random_seed"],
    )
    paths = cfg["paths"]
    save_sensitivity_results(
        results,
        "eps",
        EPSILON_VALUES,
        "Epsilon",
        "Error vs Epsilon",
        PROJECT_ROOT / paths["epsilon_results_csv"],
        PROJECT_ROOT / paths["epsilon_results_plot"],
    )
    print_representative_queries(queries)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run exactly one of the sensitivity experiments."
    )
    parser.add_argument(
        "experiment",
        choices=("gs_q", "epsilon"),
        help="'gs_q' runs experiment 2; 'epsilon' runs experiment 3",
    )
    args = parser.parse_args(argv)
    if args.experiment == "gs_q":
        run_gs_q_experiment()
    else:
        run_epsilon_experiment()


if __name__ == "__main__":
    main()
