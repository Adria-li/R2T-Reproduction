# Reproducing the R2T Paper Experiments

This project reproduces experiments from a paper on R2T using TPC-H SF=0.1 Q3 reporting data. It compares R2T query error with the Naive Laplace baseline and studies how error changes with the global sensitivity bound `GS_Q` and privacy budget ε.

## Experimental Design

All experiments use β=0.1. Each parameter point is run 100 times. The 20 smallest and 20 largest errors are discarded, and the mean absolute error is calculated over the remaining 60 runs, as in the paper. These settings and the random seed are configured in `config.yaml`.

| Experiment | Queries and varying parameters |
|---|---|
| Main experiment | 20 Q3 queries; fixed `GS_Q=10⁶` and ε=0.8 |
| Sensitivity experiment 1 | Queries with the smallest and largest `DS_Q`; fixed ε=0.8, sweep `GS_Q ∈ {10², 10³, 10⁴, 10⁵, 10⁶}` |
| Sensitivity experiment 2 | The same two representative queries; fixed `GS_Q=10⁶`, sweep `ε ∈ {0.1, 0.5, 1, 2, 5}` |

Representative queries are selected automatically from the data. Currently, query 3 has the smallest `DS_Q` (18), and query 2 has the largest (24). The Naive Laplace noise scale is `GS_Q/ε`; the same R2T and baseline implementations are used in the sensitivity experiments.

## Environment and Data

Create a Python 3.10 Conda environment named `r2t` and install the project dependencies:

```powershell
conda create -n r2t python=3.10 -y
conda run -n r2t python -m pip install -r requirements.txt
```

Before running the experiments, prepare:

- `data/reporting_all.csv`: reporting rows for the 20 queries.
- `data/ground_truth.csv`: query parameters and true counts.

To regenerate either dataset from PostgreSQL, verify the database settings in `config.yaml` and set the environment variable specified by `password_env` (default: `TPCH_DB_PASSWORD`). Then run the relevant script:

```powershell
# Ground-truth counts
conda run -n r2t python .\src\ground_truth.py

# Reporting rows
conda run -n r2t python .\scripts\generate_all_reporting.py
```

## Running the Experiments

Run these commands from the project root. Both sensitivity experiments use the same entry point, but each command runs only the selected experiment:

```powershell
# Experiment 1: main comparison
conda run -n r2t python .\eval\run_experiments.py

# Experiment 2: error vs. GS_Q
conda run -n r2t python .\eval\run_sensitivity_experiments.py gs_q

# Experiment 3: error vs. ε
conda run -n r2t python .\eval\run_sensitivity_experiments.py epsilon

# Noise-free illustration of the truncation curve and outer penalty
conda run -n r2t python .\eval\run_mechanism_illustration.py

# Run the unit tests
conda run -n r2t python -m pytest -q
```

The mechanism illustration uses the smallest `query_id` by default; pass
`--query-id` to select another query. It plots `Q(I, τ)` and
`Q(I, τ) - penalty` for `τ ∈ {2, 4, ..., 512}` without adding random noise.
The configured `GS_Q`, ε, and β determine the penalty.

## Outputs

Each experiment writes a CSV results table and a PNG plot to `results/`:

- Main experiment: `main_experiment.csv`, `main_experiment.png`
- `GS_Q` sensitivity: `gs_q_experiment.csv`, `gs_q_experiment.png`
- ε sensitivity: `epsilon_experiment.csv`, `epsilon_experiment.png`
- R2T mechanism illustration: `r2t_mechanism.png`

The `GS_Q=10⁶` results in sensitivity experiment 1 are checked against the corresponding main-experiment results. The manual single-query test script and its data are in `tests/manual/`; the paper-reproduction runs use the 20-query dataset described above.
