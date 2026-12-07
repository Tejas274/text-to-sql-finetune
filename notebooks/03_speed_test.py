"""How fast is this model on this machine?

Run:  python notebooks/03_speed_test.py

The biggest unknown in the project. We need roughly 6,000 generations
for the full grid, plus reruns. At 0.5s each that is under an hour.
At 10s each it is 17 hours and the laptop plan falls apart.

Twenty questions is enough to get the per-question time.
"""

import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "src")
from schema import create_schema          # noqa: E402
from template import format_prompt, extract_sql   # noqa: E402

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
N = 20
DB_DIR = "data/spider_data/database"

# Apple Silicon exposes its GPU as "mps". Nvidia is "cuda".
if torch.backends.mps.is_available():
    device, dtype = "mps", torch.float16
elif torch.cuda.is_available():
    device, dtype = "cuda", torch.float16
else:
    device, dtype = "cpu", torch.float32

print(f"device: {device}   dtype: {dtype}")
print(f"loading {MODEL} ...")

t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device)
model.eval()
print(f"loaded in {time.time()-t0:.1f}s\n")

dev = json.load(open("data/spider_data/dev.json"))[:N]

times, lengths = [], []
for i, e in enumerate(dev):
    prompt = format_prompt(e["question"], create_schema(e["db_id"], DB_DIR))

    # It is an Instruct model, so wrap the prompt the way it was trained
    # to be spoken to. Skipping this makes an instruct model noticeably
    # worse, which would make our baseline unfairly low.
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(text, return_tensors="pt").to(device)
    lengths.append(inputs["input_ids"].shape[1])

    t = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=128,
                             do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    times.append(time.time() - t)

    answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                              skip_special_tokens=True)
    if i < 3:
        print(f"--- example {i+1} ({times[-1]:.1f}s) ---")
        print(f"Q:    {e['question']}")
        print(f"gold: {e['query']}")
        print(f"got:  {extract_sql(answer)}")
        print()

total = sum(times)
print(f"{N} questions in {total:.1f}s")
print(f"  per question   {total/N:.2f}s")
print(f"  prompt tokens  median {sorted(lengths)[len(lengths)//2]}")
print()
print(f"estimated for 1,034 dev questions:  {total/N*1034/60:.1f} min")
print(f"estimated for the full grid (~6k):  {total/N*6000/3600:.1f} hours")
