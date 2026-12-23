import pandas as pd
from src.truncation import NaiveTruncation

def test_naive_truncation_properties():
    sens = pd.Series([1, 3, 10], index=["a", "b", "c"])
    Q = NaiveTruncation(sens)

    assert Q(0) == 0
    assert Q(2) == 1 + 2 + 2      # 1, min(3,2), min(10,2)
    assert Q(10) == 1 + 3 + 10    # Saturated
    assert Q(10) == sens.sum()
    # Monotonicity
    assert Q(2) <= Q(5) <= Q(10)