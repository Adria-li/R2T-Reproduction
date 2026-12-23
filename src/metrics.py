import numpy as np


def trimmed_mean(errors, drop_each_end=20):
    """
    Paper Section 10.1: errors vary due to noise. Discard the
    drop_each_end smallest and largest errors, then average the rest.
    By default, discard the best and worst 20 of 100 runs and average the middle 60.
    """
    arr = np.sort(np.asarray(errors, dtype=float))
    n = int(arr.size)
    if drop_each_end < 0:
        raise ValueError("drop_each_end must be non-negative")
    if n <= 2 * drop_each_end:
        raise ValueError(
            f"Not enough repetitions ({n}) to discard {drop_each_end} from each end"
        )
    kept = arr[drop_each_end:n - drop_each_end]
    return float(kept.mean())
