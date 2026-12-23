import pandas as pd
import pytest

from eval.run_sensitivity_experiments import verify_gs_q_baseline


def test_gs_q_baseline_csv_round_trip(tmp_path):
    results = pd.DataFrame(
        [
            {
                "query_id": 2,
                "GS_Q": 1_000_000,
                "DS_Q": 24,
                "r2t_mean_abs_error": 1899.4787138494328,
                "naive_mean_abs_error": 1133894.6487156039,
            }
        ]
    )
    main_path = tmp_path / "main.csv"
    results.to_csv(main_path, index=False)

    verify_gs_q_baseline(results, main_path, 1_000_000)

    results.loc[0, "naive_mean_abs_error"] += 1
    with pytest.raises(ValueError, match="does not match"):
        verify_gs_q_baseline(results, main_path, 1_000_000)
