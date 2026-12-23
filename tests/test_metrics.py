import numpy as np
import pytest
from src.metrics import trimmed_mean


def test_trimmed_mean_drops_best_and_worst_20():
    # Drop the smallest 20 and largest 20 values from 1..100; 21..80 average to 50.5.
    errors = np.arange(1, 101, dtype=float)
    assert trimmed_mean(errors, drop_each_end=20) == pytest.approx(50.5)


def test_trimmed_mean_uses_absolute_error_order_not_input_order():
    errors = [100, 1, 50, 3, 2, 80]
    # Sorted: 1,2,3,50,80,100; dropping two from each end leaves 3 and 50.
    assert trimmed_mean(errors, drop_each_end=2) == pytest.approx(26.5)
