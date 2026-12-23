import pandas as pd

def compute_sensitivities(reporting_df: pd.DataFrame,
                          cust_col: str = "c_custkey"):
    """
    Returns:
      sens_series: Sensitivity S_Q(I, t_j) for each customer
      DS_Q: Instance-specific downward local sensitivity max_j S_Q(I, t_j)
            (the paper's tau*)
    """
    sens_series = reporting_df.groupby(cust_col).size()
    DS_Q = int(sens_series.max()) if len(sens_series) > 0 else 0
    return sens_series, DS_Q


def load_reporting_csv(path: str, cust_col: str = "c_custkey"):
    df = pd.read_csv(path)
    assert cust_col in df.columns, f"Reporting CSV is missing column {cust_col}"
    return df