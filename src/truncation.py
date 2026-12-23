from abc import ABC, abstractmethod
import pandas as pd

class TruncationOracle(ABC):
    """Abstract interface for the inner R2T query Q(I, tau)."""
    @abstractmethod
    def __call__(self, tau: int) -> float:
        ...


class NaiveTruncation(TruncationOracle):
    """
    Naive truncation for the self-join-free setting (start of Section 6):
    clip each customer's contribution to min(S_j, tau), then sum.
    Returns 0 when tau=0.
    """
    def __init__(self, sens_series: pd.Series):
        # sens_series: index=customer, value=S_Q(I, t_j)
        self._sens = sens_series.astype(float)

    def __call__(self, tau: int) -> float:
        if tau <= 0:
            return 0.0
        return float(self._sens.clip(upper=tau).sum())