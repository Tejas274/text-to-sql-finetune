"""Sanity check: score the gold queries against themselves.

Run:  python notebooks/01_check_scorer.py

The answer must be 100%. Anything less means our scorer is broken,
not the model - and every number we produce afterwards would be
quietly wrong without us knowing.

This is the cheapest possible test of the most important code.
"""

import collections
import json
import sys
import time

sys.path.insert(0, "src")
from execute import score_one          # noqa: E402

DEV = "data/spider_data/dev.json"
DB_DIR = "data/spider_data/database"

dev = json.load(open(DEV))
counts = collections.Counter()
failures = []

t0 = time.time()
for i, e in enumerate(dev):
    db = f"{DB_DIR}/{e['db_id']}/{e['db_id']}.sqlite"
    # Feed the gold query in as if the model had written it.
    r = score_one(e["query"], e["query"], db)
    counts[r["outcome"]] += 1
    if r["outcome"] != "correct":
        failures.append((e["db_id"], r["outcome"], r.get("error"), e["query"]))

n = len(dev)
print(f"{n} gold queries scored against themselves in {time.time()-t0:.1f}s\n")
for outcome, c in counts.most_common():
    print(f"  {outcome:14s} {c:5d}   {100*c/n:6.2f}%")

print()
if counts["correct"] == n:
    print("PASS - the scorer agrees a query matches itself, every time.")
else:
    print(f"FAIL - {n - counts['correct']} did not match themselves.")
    print("\nfirst few:")
    for db, outcome, err, q in failures[:10]:
        print(f"\n  {db}  [{outcome}]  {err}")
        print(f"    {q[:160]}")
