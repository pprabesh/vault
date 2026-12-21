"""Create the schema and load the generated CSV tables into Postgres.

Run with: make db-up && make db-load
"""

import csv

import psycopg

from vault.config import DATABASE_URL, SCHEMA_SQL, TABLES_DIR
from vault.db import apply_rls

# Load order matters because of foreign keys.
TABLES = ["employees", "salaries", "pto_balances", "holidays", "salary_bands"]


def load(url: str = DATABASE_URL) -> dict[str, int]:
    counts = {}
    with psycopg.connect(url) as conn:
        conn.execute(SCHEMA_SQL.read_text())
        for table in TABLES:
            with open(TABLES_DIR / f"{table}.csv", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                columns = next(reader)
                cols = ", ".join(columns)
                with conn.cursor().copy(f"COPY {table} ({cols}) FROM STDIN") as copy:
                    for row in reader:
                        # Empty manager_id means "no manager" (the CEO).
                        copy.write_row([None if v == "" and c == "manager_id" else v
                                        for c, v in zip(columns, row, strict=True)])
            counts[table] = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        conn.commit()  # run the deferred foreign-key checks before altering the tables
        apply_rls(conn)
    return counts


if __name__ == "__main__":
    for table, n in load().items():
        print(f"{table}: {n} rows")
