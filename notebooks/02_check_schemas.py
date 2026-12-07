"""Check the schema functions survive every database, and measure size.

Run:  python notebooks/02_check_schemas.py

Two jobs in one pass:

1. Crash test. We have only ever run these on two databases. There
   are 166, some with 26 tables, some empty, some with tables named
   after SQL keywords. Any of those could break the function.

2. Size. We have been guessing at "60 tokens" and "200 tokens" all
   week. The real numbers decide sequence_length, which decides
   whether training fits in memory.

Characters are used as the size measure, with a rough 1 token per
3.5 characters for code and SQL. Close enough to choose a ceiling.
"""

import json
import os
import sys

sys.path.insert(0, "src")
from schema import compact_schema, create_schema, create_schema_with_rows  # noqa: E402
from template import format_prompt                                         # noqa: E402

TABLES = "data/spider_data/tables.json"
DB_DIR = "data/spider_data/database"
CHARS_PER_TOKEN = 3.5

all_dbs = sorted(json.load(open(TABLES)), key=lambda d: d["db_id"])
db_ids = [d["db_id"] for d in all_dbs
          if os.path.exists(f"{DB_DIR}/{d['db_id']}/{d['db_id']}.sqlite")]

print(f"{len(db_ids)} databases found\n")

formats = {
    "L0 compact":    lambda db: compact_schema(db, TABLES),
    "L1 ddl":        lambda db: create_schema(db, DB_DIR),
    "L1 ddl+rows":   lambda db: create_schema_with_rows(db, DB_DIR),
}

question = "How many records are there?"     # a stand-in, length barely matters

for name, fn in formats.items():
    sizes, errors = [], []
    for db in db_ids:
        try:
            prompt = format_prompt(question, fn(db))
            sizes.append((len(prompt), db))
        except Exception as e:                                  # noqa: BLE001
            errors.append((db, f"{type(e).__name__}: {e}"))

    sizes.sort()
    g = lambda p: sizes[int(len(sizes) * p)][0]
    tok = lambda c: int(c / CHARS_PER_TOKEN)

    print(f"{name}")
    print(f"  worked on {len(sizes)}/{len(db_ids)} databases")
    if sizes:
        print(f"  prompt chars   median {g(.5):6d}   p90 {g(.9):6d}   "
              f"p99 {g(.99):6d}   max {sizes[-1][0]:6d}")
        print(f"  approx tokens  median {tok(g(.5)):6d}   p90 {tok(g(.9)):6d}   "
              f"p99 {tok(g(.99)):6d}   max {tok(sizes[-1][0]):6d}")
        print(f"  biggest: {sizes[-1][1]}")
    for db, err in errors[:5]:
        print(f"  ERROR  {db}: {err}")
    print()
