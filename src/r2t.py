import math
import numpy as np
from src.truncation import TruncationOracle


def r2t_penalty(tau: int, GS_Q: int, eps: float, beta: float) -> float:
    log_GS = math.log2(GS_Q)
    return log_GS * math.log(log_GS / beta) * tau / eps


def r2t(Q: TruncationOracle,
        GS_Q: int,
        eps: float,
        beta: float = 0.1,
        rng: np.random.Generator | None = None) -> float:
    """
    Race-to-the-Top outer mechanism, corresponding to Equations (7) and (8).
    Q:    Inner Q(I, tau), any truncation method satisfying the three properties
    GS_Q: Assumed global sensitivity upper bound
    eps:  Privacy budget
    beta: Failure probability
    Returns a differentially private query estimate.
    """
    if rng is None:
        rng = np.random.default_rng()

    # tau^(j) = 2^j, j = 1, ..., floor(log2(GS_Q))
    max_j = int(math.floor(math.log2(GS_Q))) if GS_Q >= 2 else 0
    if max_j < 1:
        raise ValueError("GS_Q must be at least 2")
    
    log_GS = math.log2(GS_Q)

    scores = []
    for j in range(1, max_j + 1):
        tau = 2 ** j
        q_tau = Q(tau)                            # Q(I, tau^j)

        # Noise scale b = log(GS) * tau / eps
        noise_scale = log_GS * tau / eps
        noise = rng.laplace(loc=0.0, scale=noise_scale)

        # Penalty = log(GS) * ln(log(GS)/beta) * tau / eps
        penalty = r2t_penalty(tau, GS_Q, eps, beta)

        scores.append(q_tau + noise - penalty)

    # Equation (8): max{ max_j ..., Q(I, 0) }
    return max(max(scores), Q(0))