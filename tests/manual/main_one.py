import sys
from pathlib import Path

import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.metrics import trimmed_mean
from src.truncation import NaiveTruncation
from src.r2t import r2t


def test_one_group():
    # Load the configuration
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    dp = cfg["dp_params"]
    
    # Load the single-query data
    csv_path = PROJECT_ROOT / cfg["paths"]["reporting_one_csv"]
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Ground-truth result and sensitivity
    true_answer = len(df)
    sens = df.groupby('c_custkey').size()
    DS_Q = sens.max()
    
    print("="*40)
    print(f"True answer Q(I) = {true_answer}")
    print(f"Instance sensitivity DS_Q = {DS_Q}")
    print("="*40)
    
    Q = NaiveTruncation(sens)
    
    # Experiment parameters
    GS_Q = dp["GS_Q"]
    eps = dp["eps"]
    beta = dp["beta"]
    reps = dp["repetitions"]
    drop = dp["trim_each_end"]
    
    rng = np.random.default_rng(42)
    errors = []
    
    print(f"Running R2T ({reps} repetitions)...")
    for _ in range(reps):
        est = r2t(Q, GS_Q=GS_Q, eps=eps, beta=beta, rng=rng)
        errors.append(abs(est - true_answer))

    kept = reps - 2 * drop
    print(f"R2T mean absolute error over all {reps} runs = {np.mean(errors):.2f}")
    print(f"R2T trimmed mean absolute error (middle {kept} of {reps} runs) = {trimmed_mean(errors, drop):.2f}")
    print(f"R2T maximum absolute error = {np.max(errors):.2f}")
    print("="*40)

if __name__ == "__main__":
    test_one_group()