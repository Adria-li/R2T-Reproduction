import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from eval.plot import plot_main_results
from src.config import load_config
from src.metrics import trimmed_mean
from src.r2t import r2t
from src.sensitivity import compute_sensitivities, load_reporting_csv
from src.truncation import NaiveTruncation


def run_main_experiment() -> pd.DataFrame:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    dp = cfg["dp_params"]
    reps = dp["repetitions"]
    drop = dp["trim_each_end"]
    gs_q = dp["GS_Q"]
    eps = dp["eps"]
    beta = dp["beta"]
    if reps <= 2 * drop:
        raise ValueError("repetitions must be greater than twice trim_each_end")

    paths = cfg["paths"]
    reporting_path = PROJECT_ROOT / paths["reporting_all_csv"]
    truth_path = PROJECT_ROOT / paths["ground_truth_csv"]
    reporting = load_reporting_csv(str(reporting_path))
    truth = pd.read_csv(truth_path)

    required_truth_columns = {"query_id", "true_count"}
    if not required_truth_columns.issubset(truth.columns):
        raise ValueError("Ground truth CSV must contain query_id and true_count columns")
    if truth["query_id"].duplicated().any():
        raise ValueError("Ground truth CSV contains duplicate query_id values")

    groups = {
        int(query_id): group
        for query_id, group in reporting.groupby("query_id", sort=True)
    }
    truth_by_id = truth.set_index("query_id")["true_count"]
    if set(groups) != set(truth_by_id.index):
        raise ValueError("Reporting data and ground truth contain different query_id values")

    rows = []
    for query_id in sorted(groups):
        query_data = groups[query_id]
        true_answer = int(truth_by_id.loc[query_id])
        if len(query_data) != true_answer:
            raise ValueError(
                f"query_id={query_id}: {len(query_data)} reporting rows "
                f"do not match truth {true_answer}"
            )

        sensitivities, tau_star = compute_sensitivities(query_data)
        if tau_star <= 0 or tau_star > gs_q:
            raise ValueError(
                f"query_id={query_id}: tau*={tau_star} must be in [1, GS_Q={gs_q}]"
            )

        query = NaiveTruncation(sensitivities)
        if query(tau_star) != true_answer:
            raise ValueError(
                f"query_id={query_id}: Q(tau*)={query(tau_star)} "
                f"does not match truth {true_answer}"
            )

        rng = np.random.default_rng(
            np.random.SeedSequence([dp["random_seed"], query_id])
        )
        r2t_errors = []
        naive_errors = []
        for _ in range(reps):
            estimate = r2t(query, gs_q, eps, beta, rng=rng)
            naive_estimate = true_answer + rng.laplace(0.0, gs_q / eps)
            r2t_errors.append(abs(estimate - true_answer))
            naive_errors.append(abs(naive_estimate - true_answer))

        r2t_error = trimmed_mean(r2t_errors, drop)
        naive_error = trimmed_mean(naive_errors, drop)
        rows.append(
            {
                "query_id": query_id,
                "truth": true_answer,
                "DS_Q": tau_star,
                "tau_star": tau_star,
                "r2t_mean_abs_error": r2t_error,
                "naive_mean_abs_error": naive_error,
                "naive_over_r2t": naive_error / r2t_error if r2t_error else np.inf,
            }
        )

    results = pd.DataFrame(rows)
    results_path = PROJECT_ROOT / paths["main_results_csv"]
    plot_path = PROJECT_ROOT / paths["main_results_plot"]
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)
    plot_main_results(results, plot_path)

    better_count = int((results["r2t_mean_abs_error"] < results["naive_mean_abs_error"]).sum())
    ratios = results["naive_over_r2t"].replace([np.inf, -np.inf], np.nan).dropna()
    print(f"Results saved to: {results_path}")
    print(f"Plot saved to: {plot_path}")
    print(f"R2T has lower trimmed mean error in {better_count}/{len(results)} queries")
    if not ratios.empty:
        print(f"Mean improvement ratio: {ratios.mean():.2f}x")
        print(f"Median improvement ratio: {ratios.median():.2f}x")
    return results


def main() -> None:
    run_main_experiment()


if __name__ == "__main__":
    main()