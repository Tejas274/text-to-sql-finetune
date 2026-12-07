"""Turn Spider's training questions into examples we can train on.

    python src/prepare_data.py --harness L1 --out data/train_L1.jsonl

Each output line has three fields:

    prompt      everything the model is shown
    completion  the SQL it should produce
    db_id       kept for debugging, not used in training

Keeping prompt and completion apart is what lets the trainer mask the
prompt - scoring the model only on the SQL. Our prompts are ~324 tokens
and the SQL is ~15, so without masking about 95% of the training signal
would go into learning to copy schemas back.
"""

import argparse
import json
import os

from schema import compact_schema, create_schema, create_schema_with_rows
from template import format_prompt

DATA = "data/spider_data"

HARNESS = {
    "L0":     lambda db: compact_schema(db, f"{DATA}/tables.json"),
    "L1":     lambda db: create_schema(db, f"{DATA}/database"),
    "L1rows": lambda db: create_schema_with_rows(db, f"{DATA}/database"),
}

# These databases ship with no rows at all. A query against them always
# returns nothing, so right and wrong answers look identical. Useless
# for training and actively misleading for scoring.
EMPTY_DBS = {"academic", "geo", "imdb", "music_2",
             "restaurants", "scholar", "yelp"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--harness", default="L1", choices=list(HARNESS))
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    rows = json.load(open(f"{DATA}/train_spider.json"))
    print(f"{len(rows)} questions in train_spider.json")

    # train_others.json is deliberately not used - every one of its
    # 1,659 questions sits on an empty database.
    kept = [r for r in rows if r["db_id"] not in EMPTY_DBS]
    print(f"{len(rows)-len(kept)} dropped (empty databases), {len(kept)} kept")

    if args.limit:
        kept = kept[:args.limit]

    schema_for = HARNESS[args.harness]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    with open(args.out, "w") as f:
        for r in kept:
            example = {
                # Metadata, for reading the file ourselves. The model
                # never sees these - the trainer only reads prompt and
                # completion. The question is duplicated here so the
                # file can be scanned without wading through 300 tokens
                # of schema on every line.
                "db_id": r["db_id"],
                "question": r["question"],
                # What the model actually sees, and what it must produce.
                "prompt": format_prompt(r["question"], schema_for(r["db_id"])),
                "completion": r["query"].strip(),
            }
            f.write(json.dumps(example) + "\n")

    print(f"wrote {len(kept)} examples to {args.out}")
    print("\n--- first example ---")
    first = json.loads(open(args.out).readline())
    print(f"db_id      {first['db_id']}")
    print(f"question   {first['question']}")
    print(f"completion {first['completion']}")
    print(f"prompt     ...{first['prompt'][-120:]}")


if __name__ == "__main__":
    main()
