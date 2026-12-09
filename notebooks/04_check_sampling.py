"""Does this model vary its answers enough for self-consistency to work?

Self-consistency generates several queries per question and returns the
result set that comes up most often. That only works if the samples
differ. A model trained hard on one output format can have a sharp
enough distribution that five samples are five copies of the same
query, in which case there is nothing to vote on.

There is already a hint that this model is like that: on the retry run
it regenerated a byte-identical query 27% of the time, and that was
with a different prompt containing an error message.

So before building the voting logic, measure two things on questions
the model currently gets wrong:

  distinct   how many different answers do 5 samples produce?
  oracle@5   does the CORRECT answer appear anywhere in the 5?

oracle@5 is the ceiling. Voting can only ever pick an answer that was
generated, so if the right one never shows up, no voting scheme helps.

    python notebooks/04_check_sampling.py
    python notebooks/04_check_sampling.py --n 50 --k 5 --temperature 0.7
"""

import argparse
import json
import os
import random
import sqlite3
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from schema import create_schema
from template import format_prompt, extract_sql, MAX_NEW_TOKENS

DATA = "data/spider_data"
DB_DIR = f"{DATA}/database"


def result_key(sql, db_path, timeout=5.0):
    """A hashable summary of what a query returns.

    Two differently-written queries that return the same rows get the
    same key - that is the whole point, we vote on results not text.
    Order is ignored unless the query asks for it, matching the scorer.
    """
    if not sql:
        return ("empty",)
    try:
        con = sqlite3.connect(db_path)
        con.text_factory = lambda b: b.decode("utf-8", errors="replace")
        import time
        deadline = time.time() + timeout
        con.set_progress_handler(lambda: time.time() > deadline, 1000)
        rows = con.execute(sql).fetchall()
        con.close()
    except Exception as e:
        # Group by error type, not the full message - "no such column: a"
        # and "no such column: b" are the same kind of failure.
        return ("error", str(e).split(":")[0][:40])
    if "order by" in sql.lower():
        return ("rows_ordered", tuple(rows))
    return ("rows", tuple(sorted(Counter(rows).items(), key=repr)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--adapter", default="adapters/r16_all_e2")
    ap.add_argument("--results", default="results/qwen15b_r16all_e2_L1.jsonl",
                    help="a previous run, used to find the failures")
    ap.add_argument("--n", type=int, default=30, help="how many failures to test")
    ap.add_argument("--k", type=int, default=5, help="samples per question")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42,
                    help="which random sample of failures to take")
    args = ap.parse_args()

    prev = [json.loads(l) for l in open(args.results) if l.strip()]
    # Spider dev is ordered by database, so the first N failures come
    # from two or three databases and tell you about those rather than
    # about the benchmark. Sample across the whole split instead.
    all_failures = [r for r in prev if r["outcome"] != "correct"]
    random.seed(args.seed)
    failures = random.sample(all_failures, min(args.n, len(all_failures)))
    print(f"{len(failures)} of {len(all_failures)} failures, sampled at "
          f"random (seed {args.seed})")
    print(f"{args.k} samples each, temperature {args.temperature}")
    print(f"databases covered: {len({r['db_id'] for r in failures})}\n")

    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if device == "cpu" else torch.float16
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model = model.to(device).eval()
    print("model loaded\n")

    distinct_counts, oracle_hits, majority_hits, ties = [], 0, 0, 0

    for i, r in enumerate(failures):
        db = r["db_id"]
        db_path = f"{DB_DIR}/{db}/{db}.sqlite"
        prompt = format_prompt(r["question"], create_schema(db, DB_DIR))
        text = prompt
        if getattr(tok, "chat_template", None):
            text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           tokenize=False, add_generation_prompt=True)

        inputs = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            # One call, k sequences. The prompt is processed once and the
            # k continuations run in parallel, so this is much cheaper
            # than k separate calls.
            out = model.generate(**inputs,
                                 max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=True,
                                 temperature=args.temperature,
                                 top_p=0.95,
                                 num_return_sequences=args.k,
                                 pad_token_id=tok.eos_token_id)

        n_prompt = inputs["input_ids"].shape[1]
        sqls = [extract_sql(tok.decode(o[n_prompt:], skip_special_tokens=True))
                for o in out]

        keys = [result_key(s, db_path) for s in sqls]
        gold_key = result_key(r["gold_sql"], db_path)
        distinct = len(set(keys))
        gold_ok = gold_key[0] != "error"      # guard: some Spider golds are broken
        hit = gold_key in keys and gold_ok

        # What majority voting would actually return. Counter.most_common
        # breaks ties by first-seen, which is arbitrary - so count how
        # often that arbitrary choice is doing the work.
        votes = Counter(keys)
        top = votes.most_common()
        winner, top_n = top[0]
        tied = len(top) > 1 and top[1][1] == top_n
        maj = winner == gold_key and gold_ok

        distinct_counts.append(distinct)
        oracle_hits += bool(hit)
        majority_hits += bool(maj)
        ties += bool(tied)

        flag = ("VOTE WINS" if maj else
                "present, outvoted" if hit else "")
        print(f"  {i+1:3}/{len(failures)}  {db[:18]:18}  "
              f"{distinct} distinct  {top_n}/{args.k} top  "
              f"{'tie ' if tied else '    '}{flag}")

    n = len(failures)
    print()
    print("=" * 58)
    print("how many distinct results did 5 samples produce?")
    for d, c in sorted(Counter(distinct_counts).items()):
        bar = "#" * c
        print(f"  {d} distinct   {c:3}  {c/n*100:5.1f}%  {bar}")
    print()
    print(f"oracle@{args.k}   correct answer was generated at all   "
          f"{oracle_hits}/{n}  ({oracle_hits/n*100:.1f}%)   <- ceiling")
    print(f"majority@{args.k} correct answer won the vote            "
          f"{majority_hits}/{n}  ({majority_hits/n*100:.1f}%)   <- what voting gets")
    lost = oracle_hits - majority_hits
    print(f"          generated but outvoted               {lost}/{n}")
    print(f"          vote was tied                        {ties}/{n}")
    print()
    if sum(1 for d in distinct_counts if d == 1) / n > 0.6:
        print("VERDICT: samples barely vary. Self-consistency has little")
        print("         to work with - voting would mostly re-elect the")
        print("         same answer the greedy decode already gave.")
    elif majority_hits / n < 0.10:
        print("VERDICT: samples vary and sometimes contain the right answer,")
        print("         but majority voting rarely picks it. The gap between")
        print("         oracle and majority is where this dies.")
    else:
        fixable = majority_hits / n
        print(f"VERDICT: worth building. Voting would recover about")
        print(f"         {fixable*100:.0f}% of current failures, which on 281 failures")
        print(f"         is roughly +{281*fixable/1034*100:.1f} points before counting")
        print(f"         anything it breaks among the 753 it gets right.")


if __name__ == "__main__":
    main()
