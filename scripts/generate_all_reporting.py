import os
import sys
import csv
import psycopg2

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
from src.config import load_config

cfg = load_config(os.path.join(project_root, "config.yaml"))
db = cfg["database"]
password_env = db["password_env"]
if password_env not in os.environ:
    raise RuntimeError(f"Set the {password_env} environment variable before connecting.")

out_path = os.path.join(project_root, cfg["paths"]["reporting_all_csv"])
os.makedirs(os.path.dirname(out_path), exist_ok=True)
conn = psycopg2.connect(
    host=db["host"],
    port=db["port"],
    dbname=db["name"],
    user=db["user"],
    password=os.environ[password_env],
)
cur = conn.cursor()

cur.execute("SELECT query_id, segment, qdate FROM query_params ORDER BY query_id")
params = cur.fetchall()

with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["query_id", "c_custkey", "l_orderkey", "o_orderdate", "o_shippriority"])

    for qid, segment, qdate in params:
        print(f"Exporting qid={qid} ...")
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
        
        row_count = 0
        while True:
            rows = cur.fetchmany(10000)
            if not rows:
                break
            # Add the query ID to each row
            for row in rows:
                writer.writerow([qid] + list(row))
            row_count += len(rows)
        print(f"  -> Finished exporting qid={qid}: {row_count} rows")

print(f"All reporting data exported to: {out_path}")
cur.close()
conn.close()