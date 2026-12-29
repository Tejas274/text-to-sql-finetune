"""Re-score saved runs after an extractor fix, without touching a GPU.

    python notebooks/08_rescore.py results/*.jsonl          # dry run
    python notebooks/08_rescore.py results/*.jsonl --apply  # rewrite them

Every result file keeps the model's `raw` output alongside the parsed
query. That means a bug in extract_sql can be undone after the fact:
re-parse the raw, re-run it against the database, re-score. The models
never have to generate anything again.

Why this exists: extract_sql cut a query off at the first line that
didn't look like SQL, and had no case for a line ENDING in a keyword.
A model that wrote "SELECT" and put the columns underneath had its
query reduced to the word "SELECT". The 1.5B writes one-line SQL and
was never touched; the 14B was hit 17 times. The scorer was penalising
models for formatting their output.

The loud failures are easy to count. The quiet ones are the reason to
re-score everything: a query cut short can still be valid SQL, run
without complaint, and return the wrong rows - scored as `wrong`, not
as an error, and invisible in any error breakdown.

Dry run by default. Nothing is overwritten until the diff is read.
"""

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from template import extract_sql            # noqa: E402
from execute import score_one               # noqa: E402

DATA = "data/spider_data"


def rescore(path, apply):
    rows = [json.loads(l) for l in open(path)]
    if not rows or "raw" not in rows[0]:
        print(f"{os.path.basename(path):<34} no raw field - skipped")
        return

    changed, moves = 0, collections.Counter()
    out = []
    for r in rows:
        new_sql = extract_sql(r.get("raw", ""))
        if new_sql == r["pred_sql"]:
            out.append(r)
            continue
        db = f"{DATA}/database/{r['db_id']}/{r['db_id']}.sqlite"
        s = score_one(new_sql, r["gold_sql"], db)
        moves[(r["outcome"], s["outcome"])] += 1
        changed += 1
        r = {**r, "pred_sql": new_sql, **{k: s[k] for k in s if k in r or k in
             ("outcome", "correct", "error", "n_pred_rows", "n_gold_rows")}}
        out.append(r)

    before = sum(1 for r in rows if r["correct"])
    after = sum(1 for r in out if r["correct"])
    n = len(rows)
    flag = "" if before == after else "   <-- changed"
    print(f"\n{os.path.basename(path):<34} {100*before/n:5.1f}% -> "
          f"{100*after/n:5.1f}%   ({after-before:+d} correct, "
          f"{changed} queries re-parsed){flag}")
    for (a, b), c in sorted(moves.items(), key=lambda x: -x[1]):
        print(f"      {a:>8} -> {b:<8} {c}")

    if apply and changed:
        with open(path, "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        print(f"      rewritten")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--apply", action="store_true",
                    help="rewrite the files in place (default is a dry run)")
    args = ap.parse_args()
    for f in args.files:
        rescore(f, args.apply)
    if not args.apply:
        print("\ndry run - nothing written. add --apply once the diff looks right.")


if __name__ == "__main__":
    main()
