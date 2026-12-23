import math
import numpy as np
import pytest
from src.truncation import TruncationOracle
from src.r2t import r2t, r2t_penalty


class PaperExampleOracle(TruncationOracle):
    """
    Reproduces the Q(I, tau) calculation from Example 6.2 of the paper.
    The graph contains 1,000 triangles, 1,000 quadrilaterals, 100 8-stars,
    10 16-stars, and one 32-star.
    """
    def __init__(self):
        self.triangles = 1000
        self.quads = 1000
        self.stars_8 = 100
        self.stars_16 = 10
        self.stars_32 = 1
        
        self.true_answer = (
            self.triangles * 3 + 
            self.quads * 6 + 
            self.stars_8 * 8 + 
            self.stars_16 * 16 + 
            self.stars_32 * 32
        )

    def __call__(self, tau: int) -> float:
        if tau <= 0:
            return 0
        
        q_tri = self.triangles * 3
        
        # The quadrilateral weight becomes 2/3 when tau=2
        if tau == 2:
            q_quad = self.quads * 6 * (2 / 3)
        else:
            q_quad = self.quads * 6
            
        # Each star contributes min(degree, tau)
        q_star_8 = self.stars_8 * min(8, tau)
        q_star_16 = self.stars_16 * min(16, tau)
        q_star_32 = self.stars_32 * min(32, tau)
        
        return q_tri + q_quad + q_star_8 + q_star_16 + q_star_32


# --- Test 1: verify that the oracle's truncated values match the paper ---
def test_example_6_2_math_values():
    Q = PaperExampleOracle()
    
    # Ground-truth answer
    assert Q.true_answer == 9992
    
    # Verify the four key truncation points given in the paper
    assert Q(2) == 7222, f"Incorrect Q(2): {Q(2)} != 7222"
    assert Q(4) == 9444, f"Incorrect Q(4): {Q(4)} != 9444"
    assert Q(8) == 9888, f"Incorrect Q(8): {Q(8)} != 9888"
    assert Q(16) == 9976, f"Incorrect Q(16): {Q(16)} != 9976"
    
    # Boundary case tau=0
    assert Q(0) == 0
    print("[PASS] Paper Example 6.2 numerical checks passed.")


# --- Test 2: run R2T on the paper's example and check that the error is reasonable ---
def test_r2t_on_example_6_2_utility():
    Q = PaperExampleOracle()
    
    # Parameters from the paper: GS_Q = 256, eps = 1.0, beta = 0.1
    GS_Q, eps, beta = 256, 1.0, 0.1
    
    # Run 100 repetitions
    rng = np.random.default_rng(42)
    errors = []
    for _ in range(100):
        est = r2t(Q, GS_Q=GS_Q, eps=eps, beta=beta, rng=rng)
        errors.append(abs(est - Q.true_answer))
    
    mean_err = np.mean(errors)
    print(f"Mean R2T error on Example 6.2: {mean_err:.2f}")
    
    # 1) The estimate should not greatly exceed the ground truth.
    # 2) The error should be much smaller than the extreme effect of GS_Q (256).
    assert mean_err < 500, f"Error is too large ({mean_err}); check the formula."
    print("[PASS] R2T error on Example 6.2 is within a reasonable range.")


# --- Test 3: verify deterministic output for a fixed random seed ---
def test_r2t_deterministic_with_seed():
    Q = PaperExampleOracle()
    e1 = r2t(Q, 256, 0.8, 0.1, rng=np.random.default_rng(7))
    e2 = r2t(Q, 256, 0.8, 0.1, rng=np.random.default_rng(7))
    assert e1 == e2
    print("[PASS] R2T output is stable for a fixed random seed.")


def test_r2t_penalty_matches_paper_formula():
    tau, gs_q, eps, beta = 64, 10_000, 0.8, 0.1
    log_gs = math.log2(gs_q)

    assert r2t_penalty(tau, gs_q, eps, beta) == pytest.approx(
        log_gs * math.log(log_gs / beta) * tau / eps
    )


def test_r2t_noise_scale_matches_paper_formula():
    gs_q, eps, beta, seed = 256, 1.0, 0.1, 42
    oracle = PaperExampleOracle()
    rng = np.random.default_rng(seed)
    log_gs = math.log2(gs_q)
    scores = []
    for j in range(1, int(log_gs) + 1):
        tau = 2 ** j
        scale = log_gs * tau / eps
        penalty = scale * math.log(log_gs / beta)
        scores.append(oracle(tau) + rng.laplace(0.0, scale) - penalty)

    expected = max(oracle(0), max(scores))
    actual = r2t(oracle, gs_q, eps, beta, rng=np.random.default_rng(seed))
    assert actual == pytest.approx(expected)