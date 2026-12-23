import csv
import os
import sys
from pathlib import Path

import psycopg2

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))
from src.config import load_config

cfg = load_config(project_root / "config.yaml")
db = cfg["database"]
password_env = db["password_env"]
if password_env not in os.environ:
    raise RuntimeError(f"Set the {password_env} environment variable before connecting.")

out_path = project_root / cfg["paths"]["reporting_one_csv"]
out_path.parent.mkdir(parents=True, exist_ok=True)
conn = psycopg2.connect(
    host=db["host"],
    port=db["port"],
    dbname=db["name"],
    user=db["user"],
    password=os.environ[password_env],
)
cur = conn.cursor()

# Use only the first query for testing
cur.execute("SELECT query_id, segment, qdate FROM query_params ORDER BY query_id LIMIT 1")
qid, segment, qdate = cur.fetchone()
print(f"Current test parameters: qid={qid}, segment={segment}, date={qdate}")

sql = """
    SELECT c_custkey, l_orderkey, o_orderdate, o_shippriority
    FROM customer, orders, lineitem
    WHERE c_mktsegment = %s
      AND c_custkey = o_custkey
      AND l_orderkey = o_orderkey
      AND o_orderdate < %s
      AND l_shipdate > %s
"""
cur.execute(sql, (segment, qdate, qdate))

with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["c_custkey", "l_orderkey", "o_orderdate", "o_shippriority"])
    
    row_count = 0
    while True:
        rows = cur.fetchmany(10000)
        if not rows:
            break
        writer.writerows(rows)
        row_count += len(rows)

print(f"Single-query reporting data exported: {row_count} rows saved to {out_path}")

cur.close()
conn.close()