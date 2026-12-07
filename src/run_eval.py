"""Generate SQL for every question in a split, and score it.

One script for every cell of the grid. Change the arguments, get a
different run. Using one script rather than a copy per run matters:
if the copies drift, the numbers stop being comparable.

    python src/run_eval.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
                           --harness L1 \
                           --out results/qwen15b_base_L1.jsonl

    # quick check before committing to the full 13 minutes
    python src/run_eval.py --model ... --harness L1 --limit 20 --out /tmp/t.jsonl
"""

import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from schema import compact_schema, create_schema, create_schema_with_rows
from template import format_prompt, extract_sql, MAX_NEW_TOKENS
from execute import score_one

DATA = "data/spider_data"

# The harness levels. The only difference between them is how much of
# the database we describe - the instruction and everything else stays
# identical, so any score difference is down to the schema alone.
HARNESS = {
    "L0":     lambda db: compact_schema(db, f"{DATA}/tables.json"),
    "L1":     lambda db: create_schema(db, f"{DATA}/database"),
    "L1rows": lambda db: create_schema_with_rows(db, f"{DATA}/database"),
}


def pick_device():
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def load_model(model_name, adapter=None):
    device, dtype = pick_device()
    print(f"device {device}  dtype {dtype}")
    print(f"loading {model_name} ...")
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)

    if adapter:
        # Bolt a trained LoRA adapter onto the frozen base model.
        from peft import PeftModel
        print(f"  + adapter {adapter}")
        model = PeftModel.from_pretrained(model, adapter)

    model = model.to(device).eval()
    print(f"loaded in {time.time()-t0:.1f}s")
    return model, tokenizer, device


def build_input(tokenizer, prompt):
    """Wrap the prompt the way this model expects to be spoken to.

    An Instruct model was trained with conversation markers around the
    user's text. Feeding it the bare prompt still works but gives
    noticeably worse answers - which would make our baseline unfairly
    low and inflate the apparent gain from fine-tuning.

    A base model has no chat template, so we send the prompt as-is.
    """
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True)
    return prompt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", default=None,
                   help="a trained LoRA adapter to bolt on")
    p.add_argument("--harness", default="L1", choices=list(HARNESS))
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None,
                   help="only the first N questions - for a quick check")
    args = p.parse_args()

    questions = json.load(open(f"{DATA}/{args.split}.json"))
    if args.limit:
        questions = questions[:args.limit]

    # The test split has its own databases, kept apart from train/dev
    # so a model cannot have memorised them.
    db_dir = f"{DATA}/database" if args.split == "dev" else f"{DATA}/test_database"
    schema_for = HARNESS[args.harness]

    model, tokenizer, device = load_model(args.model, args.adapter)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    counts, t0 = {}, time.time()

    # Append one line per question as we go, rather than holding
    # everything and writing at the end. A crash at question 900 then
    # costs one question, not 900.
    with open(args.out, "w") as f:
        for i, q in enumerate(questions):
            schema = schema_for(q["db_id"])
            prompt = format_prompt(q["question"], schema)
            text = build_input(tokenizer, prompt)

            inputs = tokenizer(text, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,                 # greedy - same answer every run
                    pad_token_id=tokenizer.eos_token_id)

            raw = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                   skip_special_tokens=True)
            pred = extract_sql(raw)

            db_path = f"{db_dir}/{q['db_id']}/{q['db_id']}.sqlite"
            r = score_one(pred, q["query"], db_path)

            r.update({"idx": i, "db_id": q["db_id"],
                      "question": q["question"], "raw": raw})
            f.write(json.dumps(r) + "\n")
            f.flush()                                 # survive a crash

            counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
            if (i + 1) % 50 == 0 or i + 1 == len(questions):
                done = i + 1
                acc = 100 * counts.get("correct", 0) / done
                rate = done / (time.time() - t0)
                left = (len(questions) - done) / rate
                print(f"  {done:5d}/{len(questions)}   "
                      f"accuracy {acc:5.1f}%   {rate:.1f} q/s   "
                      f"{left/60:4.1f} min left")

    n = len(questions)
    print(f"\n{n} questions in {(time.time()-t0)/60:.1f} min")
    for outcome, c in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {outcome:12s} {c:5d}   {100*c/n:5.1f}%")
    print(f"\nEXECUTION ACCURACY  {100*counts.get('correct',0)/n:.1f}%")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
