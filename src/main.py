from src.config import load_config
from src.sensitivity import load_reporting_csv, compute_sensitivities
from src.truncation import NaiveTruncation
from src.r2t import r2t

def main():
    cfg = load_config()
    dp = cfg["dp_params"]

    df = load_reporting_csv(cfg["paths"]["reporting_csv"])
    sens, DS_Q = compute_sensitivities(df)

    Q = NaiveTruncation(sens)
    true_answer = Q(10**9)   # A sufficiently large tau gives the true answer Q(I)

    print(f"[INFO] True answer Q(I) = {true_answer:.0f}")
    print(f"[INFO] Instance local sensitivity DS_Q(I) = {DS_Q}")

    est = r2t(Q, GS_Q=dp["GS_Q"], eps=dp["eps"], beta=dp["beta"])
    print(f"[R2T] Estimate = {est:.2f}, |error| = {abs(est - true_answer):.2f}")

if __name__ == "__main__":
    main()