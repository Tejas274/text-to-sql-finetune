"""Compare result files: accuracy, where the errors are, and whether a
difference is real.

    python notebooks/07_compare.py results/a.jsonl results/b.jsonl ...
    python notebooks/07_compare.py --mcnemar results/a.jsonl results/b.jsonl

Every number in the README was worked out by hand the first time round,
which was fine for one comparison and is not fine for five. The three
things worth knowing about any run are always the same:

1. The outcome split. Accuracy alone hides the mechanism. A model that
   fixes broken queries is doing something different from one that
   fixes wrong answers, and the counts say which.

2. The complexity breakdown. The 1.5B scored 80.7% on single-table and
   31.9% on multi-join. One number would have hidden that entirely.

3. Whether a gap is real. 1.0 points on 1,034 questions is noise;
   16.6 is not. McNemar says where the line falls, and it is the right
   test here because both models answer the SAME questions - what
   matters is how often they disagree, not their totals.

McNemar is run exact rather than chi-squared: when the models disagree
on only a handful of questions the chi-squared approximation is poor,
and the exact version needs no scipy.
"""

import argparse
import collections
import json
import math
import os
import re


def load(path):
    return [json.loads(l) for l in open(path)]


def kind(gold):
    """Same bucketing as 06_make_charts.py - keep these in step."""
    g = (gold or "").lower()
    if "select" in g[g.find("select") + 6:]:
        return "nested"
    n = len(re.findall(r"\bjoin\b", g))
    return "single" if n == 0 else ("one join" if n == 1 else "multi join")


def error_kind(err):
    """Group sqlite errors into the handful of things that actually go
    wrong, so 'no such column: T2.name' and 'no such column: foo' count
    together."""
    if not err:
        return None
    e = err.lower()
    for pat in ("no such column", "no such table", "syntax error",
                "ambiguous column", "no such function", "wrong number of",
                "incomplete input", "timeout"):
        if pat in e:
            return pat
    return "other"


def summarise(path):
    rows = load(path)
    n = len(rows)
    out = collections.Counter(r["outcome"] for r in rows)
    correct = sum(1 for r in rows if r["correct"])

    print(f"\n{'=' * 64}\n{os.path.basename(path)}   n={n}\n{'=' * 64}")
    print(f"  accuracy   {100 * correct / n:5.1f}%   ({correct}/{n})")
    for k in ("correct", "wrong", "error", "timeout", "empty"):
        if out.get(k):
            print(f"  {k:<10} {out[k]:>5}")

    print("\n  by query shape")
    buckets = collections.defaultdict(list)
    for r in rows:
        buckets[kind(r["gold_sql"])].append(r["correct"])
    for k in ("single", "one join", "multi join", "nested"):
        v = buckets.get(k, [])
        if v:
            print(f"  {k:<12} {100 * sum(v) / len(v):5.1f}%   n={len(v)}")

    errs = collections.Counter(
        error_kind(r.get("error")) for r in rows if r.get("error"))
    if errs:
        print("\n  errors by type")
        for k, c in errs.most_common():
            print(f"  {k:<18} {c:>5}")
    return rows


def mcnemar(a_rows, b_rows, a_name, b_name):
    """Exact two-sided McNemar on paired outcomes.

    Only the disagreements carry information. b = A right, B wrong;
    c = A wrong, B right. Under the null the two are equally likely, so
    the test is a coin-flip question: given b+c disagreements, is a
    split this lopsided surprising?
    """
    assert len(a_rows) == len(b_rows), "files must cover the same questions"
    for x, y in zip(a_rows, b_rows):
        assert x["idx"] == y["idx"], "files are not in the same order"

    b = sum(1 for x, y in zip(a_rows, b_rows) if x["correct"] and not y["correct"])
    c = sum(1 for x, y in zip(a_rows, b_rows) if not x["correct"] and y["correct"])
    n = b + c

    if n == 0:
        print("\n  the two runs agree on every question")
        return
    k = min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

    print(f"\n{'-' * 64}\nMcNemar   {a_name}  vs  {b_name}\n{'-' * 64}")
    print(f"  {a_name} right, {b_name} wrong   {b}")
    print(f"  {a_name} wrong, {b_name} right   {c}")
    print(f"  disagreements                    {n}")
    print(f"  net to {b_name:<22} {c - b:+d}")
    print(f"  p = {p:.4f}   {'significant' if p < 0.05 else 'NOT significant'}")
    if p >= 0.05:
        print("  -> the gap is within what chance would produce. Report it "
              "as a null result, not a small win.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--mcnemar", action="store_true",
                    help="also run the paired test between the first two files")
    args = ap.parse_args()

    loaded = [(f, summarise(f)) for f in args.files]

    if args.mcnemar:
        if len(loaded) < 2:
            raise SystemExit("--mcnemar needs two files")
        (fa, ra), (fb, rb) = loaded[0], loaded[1]
        mcnemar(ra, rb, os.path.basename(fa).replace(".jsonl", ""),
                os.path.basename(fb).replace(".jsonl", ""))


if __name__ == "__main__":
    main()
