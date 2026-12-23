import os
import csv
import sys
from pathlib import Path

import psycopg2

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
from src.config import load_config

cfg = load_config(project_root / "config.yaml")
db = cfg["database"]
password_env = db["password_env"]
if password_env not in os.environ:
    raise RuntimeError(f"Set the {password_env} environment variable before connecting.")

out_path = project_root / cfg["paths"]["ground_truth_csv"]
out_path.parent.mkdir(parents=True, exist_ok=True)
conn = psycopg2.connect(
    host=db["host"],
    port=db["port"],
    dbname=db["name"],
    user=db["user"],
    password=os.environ[password_env],
)
cur = conn.cursor()

# Read the query parameters
cur.execute("SELECT query_id, segment, qdate FROM query_params ORDER BY query_id")
params = cur.fetchall()

results = []
for qid, segment, qdate in params:
    sql = """
        SELECT COUNT(*)
        FROM customer, orders, lineitem
        WHERE c_mktsegment = %s
          AND c_custkey = o_custkey
          AND l_orderkey = o_orderkey
          AND o_orderdate < %s
          AND l_shipdate > %s
    """
    cur.execute(sql, (segment, qdate, qdate))
    cnt = cur.fetchone()[0]
    results.append((qid, segment, qdate, cnt))
    print(f"qid={qid}, segment={segment}, date={qdate}, count={cnt}")

# Write the results to CSV
with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["query_id", "segment", "date", "true_count"])
    writer.writerows(results)

cur.close()
conn.close()
print(f"Saved to {out_path}")