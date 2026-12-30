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
from template import format_prompt, format_repair, extract_sql, MAX_NEW_TOKENS
from execute import score_one

DATA = "data/spider_data"

# Outcomes that justify a second attempt. Both are things a deployed
# system can see for itself: the database threw, or it took too long.
# "wrong" is deliberately not here - spotting a wrong answer needs the
# gold query, which no real system has, so retrying on it would mean
# using the test labels at inference time and reporting a number that
# cannot be reproduced in production.
RETRY_ON = {"error", "timeout"}

# USD per million tokens, from platform.claude.com/docs/en/about-claude/pricing
# as of 2026-12-09. Only used to print an estimated cost at the end of a
# run - check the console for the real figure. Prices change; if this
# table is stale the accuracy numbers are still fine, only the cost line
# is wrong.
PRICES = {
    "claude-haiku-5-5":  (0.10,  0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5":   (4.00, 20.00),
}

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


def generate(model, tokenizer, device, prompt):
    """One greedy pass. Returns the raw text and the SQL pulled out of it."""
    text = build_input(tokenizer, prompt)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,                     # greedy - same answer every run
            pad_token_id=tokenizer.eos_token_id)
    raw = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                           skip_special_tokens=True)
    return raw, extract_sql(raw)


def make_api_generator(model_id, usage):
    """Returns a prompt -> (raw, sql) function that calls the Claude API.

    Deliberately minimal: no system prompt, no tools, no effort setting.
    The model gets exactly the same text a local model would get, so a
    difference in score is a difference in model rather than a
    difference in scaffolding.

    One asymmetry worth knowing about when reading these numbers. The
    local runs use greedy decoding, so they give the same answer every
    time. anthropic 2.17.0 has no temperature parameter - it was removed
    from the API surface - so these runs use whatever the service
    defaults to and are not guaranteed reproducible. Two runs of the
    same model could differ by a few questions. That is a real
    limitation of the comparison, not something to paper over.
    """
    import anthropic
    client = anthropic.Anthropic(max_retries=5)   # SDK backs off on 429/5xx

    # How to ask a model not to think, in descending order of preference.
    # There is no single setting that works across the family, and the
    # API tells you which one it wants:
    #   Haiku 5.5   accepts "disabled"
    #   Sonnet 5.5  wants "between_tools" - it does not reason before
    #               answering anyway, and what looks like thinking is the
    #               notes it writes between tool calls
    #   Opus 5.5    has no off switch; "adaptive" with effort "low" is as
    #               close as it gets
    # Rather than hardcode a lookup that goes stale when models change,
    # try each in turn on the first call and keep whichever is accepted.
    THINKING_OFF = [
        {"thinking": {"type": "disabled"}},
        {"thinking": {"type": "between_tools"}},
        {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}},
        {},                                   # last resort: whatever it defaults to
    ]
    chosen = {}

    def gen(prompt):
        for cfg in ([chosen["cfg"]] if chosen else THINKING_OFF):
            try:
                msg = client.messages.create(
                    model=model_id,
                    # Not MAX_NEW_TOKENS. That is 256, a generous ceiling
                    # for a local model answering in ~15 tokens of SQL, but
                    # it is a cap and not a reservation - raising it costs
                    # nothing unless the tokens are used. At 256, 8.5% of
                    # answers came back truncated to '```sql\nSELEC'.
                    max_tokens=1024,
                    messages=[{"role": "user", "content": prompt}],
                    **cfg)
            except anthropic.BadRequestError as e:
                if "thinking" not in str(e).lower():
                    raise
                continue                      # try the next way of asking
            if not chosen:
                chosen["cfg"] = cfg
                print(f"  thinking config accepted: {cfg or 'model default'}")
            break
        else:
            raise RuntimeError(f"no usable thinking config for {model_id}")
        usage["input"] += msg.usage.input_tokens
        usage["output"] += msg.usage.output_tokens
        raw = "".join(b.text for b in msg.content if b.type == "text")
        return raw, extract_sql(raw)

    return gen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None,
                   help="a local HuggingFace model. Mutually exclusive with --api")
    p.add_argument("--api", default=None,
                   help="a Claude model id (claude-opus-5-5, claude-haiku-5-5, "
                        "...) to call instead of running a model locally. Same "
                        "prompt, same scorer - only the model differs.")
    p.add_argument("--adapter", default=None,
                   help="a trained LoRA adapter to bolt on")
    p.add_argument("--harness", default="L1", choices=list(HARNESS))
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None,
                   help="only the first N questions - for a quick check")
    p.add_argument("--resume", action="store_true",
                   help="continue an interrupted run. Reads the questions "
                        "already answered out of --out and skips them. "
                        "Colab Pro ends the session when the laptop sleeps, "
                        "and a 70-minute eval is long enough that this "
                        "happened three times on the 14B.")
    p.add_argument("--retry", type=int, default=0,
                   help="extra attempts after a query fails to RUN. The "
                        "model is shown its own query and the SQLite error "
                        "and asked to fix it. Never fires on a query that "
                        "ran but returned the wrong rows - see RETRY_ON.")
    args = p.parse_args()

    if bool(args.model) == bool(args.api):
        p.error("give exactly one of --model (local) or --api (Claude API)")
    if args.api and args.adapter:
        p.error("--adapter only applies to a local model")

    questions = json.load(open(f"{DATA}/{args.split}.json"))
    if args.limit:
        questions = questions[:args.limit]

    # The test split has its own databases, kept apart from train/dev
    # so a model cannot have memorised them.
    db_dir = f"{DATA}/database" if args.split == "dev" else f"{DATA}/test_database"
    schema_for = HARNESS[args.harness]

    usage = {"input": 0, "output": 0}
    if args.api:
        print(f"calling {args.api} over the API")
        gen = make_api_generator(args.api, usage)
    else:
        model, tokenizer, device = load_model(args.model, args.adapter)
        gen = lambda prompt: generate(model, tokenizer, device, prompt)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    counts, t0, retried = {}, time.time(), 0

    # Append one line per question as we go, rather than holding
    # everything and writing at the end. A crash at question 900 then
    # costs one question, not 900.
    # Resume reads back what is already on disk. Each line was flushed
    # as it was written, so the only risk is a half-written final line
    # from a kill mid-flush - hence the per-line try. A question whose
    # line did not parse is simply re-answered.
    already = {}
    if args.resume and os.path.exists(args.out):
        keep = []
        for line in open(args.out):
            try:
                row = json.loads(line)
            except Exception:
                continue          # half-written final line - drop it
            already[row["idx"]] = row["outcome"]
            keep.append(line if line.endswith("\n") else line + "\n")
        # Rewrite with only the lines that parsed. Otherwise a broken
        # line survives in the finished file, and every reader of these
        # results does a plain json.loads on every line.
        with open(args.out, "w") as f:
            f.writelines(keep)
        for outcome in already.values():
            counts[outcome] = counts.get(outcome, 0) + 1
        print(f"resuming: {len(already)} already answered, "
              f"{len(questions) - len(already)} to go")

    with open(args.out, "a" if already else "w") as f:
        for i, q in enumerate(questions):
            if i in already:
                continue
            schema = schema_for(q["db_id"])
            db_path = f"{db_dir}/{q['db_id']}/{q['db_id']}.sqlite"

            raw, pred = gen(format_prompt(q["question"], schema))
            r = score_one(pred, q["query"], db_path)

            # Keep what the first attempt did before any retry overwrites
            # it. Without this you cannot tell whether retry fixed things,
            # broke things, or both - only the net, which hides the churn.
            first = {"first_outcome": r["outcome"], "first_sql": pred,
                     "first_error": r.get("error")}
            attempts = 1

            while attempts <= args.retry and r["outcome"] in RETRY_ON:
                raw, pred = gen(format_repair(q["question"], schema,
                                               pred, r.get("error")))
                r = score_one(pred, q["query"], db_path)
                attempts += 1
                retried += 1

            r.update({"idx": i, "db_id": q["db_id"],
                      "question": q["question"], "raw": raw,
                      "attempts": attempts})
            if args.retry:
                r.update(first)
            f.write(json.dumps(r) + "\n")
            f.flush()                                 # survive a crash

            counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
            if (i + 1) % 50 == 0 or i + 1 == len(questions):
                done = sum(counts.values())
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
    if args.api:
        pin, pout = PRICES.get(args.api, (None, None))
        print(f"\ntokens: {usage['input']:,} in, {usage['output']:,} out")
        if pin:
            cost = usage["input"]/1e6*pin + usage["output"]/1e6*pout
            print(f"estimated cost: ${cost:.2f}  "
                  f"(${cost/n*1000:.2f} per 1,000 questions)")
        else:
            print(f"no price on file for {args.api} - check the console")
    if args.retry:
        print(f"\n{retried} retries fired "
              f"({100*retried/n:.1f}% of questions)")
    print(f"\nEXECUTION ACCURACY  {100*counts.get('correct',0)/n:.1f}%")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
