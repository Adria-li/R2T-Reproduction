from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_main_results(results: pd.DataFrame, output_path: Path) -> None:
    query_ids = results["query_id"].astype(str)
    positions = range(len(results))
    bar_width = 0.4

    figure, axis = plt.subplots(figsize=(14, 6))
    axis.bar(
        [position - bar_width / 2 for position in positions],
        results["r2t_mean_abs_error"],
        bar_width,
        label="R2T",
    )
    axis.bar(
        [position + bar_width / 2 for position in positions],
        results["naive_mean_abs_error"],
        bar_width,
        label="Naive Laplace",
    )
    axis.hlines(
        results["DS_Q"],
        [position - bar_width for position in positions],
        [position + bar_width for position in positions],
        colors="tab:blue",
        linestyles="--",
        linewidth=1.2,
        label="DS_Q (counts.max())",
    )
    for position, ds_q in zip(positions, results["DS_Q"]):
        axis.annotate(
            str(int(ds_q)),
            (position, ds_q),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color="tab:blue",
            fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.2},
        )
    axis.set_yscale("log")
    axis.set_xlabel("Query ID")
    axis.set_ylabel("Trimmed mean absolute error")
    axis.set_title("R2T vs Naive Laplace")
    axis.set_xticks(list(positions), query_ids)
    axis.legend()
    axis.grid(axis="y", which="both", linestyle=":", alpha=0.5)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_sensitivity_results(
    results: pd.DataFrame,
    x_column: str,
    x_values: list[float],
    x_label: str,
    title: str,
    output_path: Path,
) -> None:
    representatives = results["representative"].drop_duplicates().tolist()
    if len(representatives) != 2:
        raise ValueError("Sensitivity plots require exactly two representative queries")

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for axis, representative in zip(axes, representatives):
        query_results = results[results["representative"] == representative].sort_values(
            x_column
        )
        query_id = int(query_results["query_id"].iloc[0])
        ds_q = int(query_results["DS_Q"].iloc[0])
        axis.plot(
            query_results[x_column],
            query_results["r2t_mean_abs_error"],
            marker="o",
            label="R2T",
        )
        axis.plot(
            query_results[x_column],
            query_results["naive_mean_abs_error"],
            marker="s",
            label="Naive Laplace",
        )
        axis.axhline(
            ds_q,
            color="tab:blue",
            linestyle=":",
            linewidth=1,
            label=f"DS_Q={ds_q}",
        )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xticks(x_values, [f"{value:g}" for value in x_values])
        axis.set_xlabel(x_label)
        axis.set_title(f"{representative}: Query {query_id} (DS_Q={ds_q})")
        axis.grid(axis="y", which="both", linestyle=":", alpha=0.5)
        axis.legend()

    axes[0].set_ylabel("Trimmed mean absolute error")
    figure.suptitle(title)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_r2t_mechanism(
    taus: list[int],
    truncated_counts: list[float],
    penalized_counts: list[float],
    query_id: int,
    gs_q: int,
    eps: float,
    beta: float,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        taus,
        truncated_counts,
        marker="o",
        color="tab:blue",
        label=r"$Q(I,\tau)$",
    )
    axis.plot(
        taus,
        penalized_counts,
        marker="o",
        color="tab:red",
        markerfacecolor="none",
        label=r"$Q(I,\tau)-\mathrm{penalty}$",
    )
    axis.set_xscale("log", base=2)
    axis.set_xticks(taus, [str(tau) for tau in taus])
    axis.set_xlabel(r"Truncation threshold $\tau$")
    axis.set_ylabel("Count")
    axis.set_title(
        f"R2T mechanism illustration (query {query_id}, "
        f"GS_Q={gs_q}, eps={eps:g}, beta={beta:g})"
    )
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    axis.legend()
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)