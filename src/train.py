"""Fine-tune a model with LoRA, driven by a config file.

    python src/train.py --config configs/r16_all.yaml

Written with plain transformers.Trainer rather than TRL. TRL would be
fewer lines, but its API moves fast and we want runs that reproduce in
a month. The one thing we actually need from it - masking the prompt -
is about forty lines, below.
"""

import argparse
import json
import os
import time

import torch
import yaml
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model

# PyTorch's cross-entropy loss ignores any position labelled -100.
# That is how we mask the prompt: give the real token ids as labels
# for the completion, and -100 everywhere else.
IGNORE = -100


class SQLDataset(Dataset):
    """Tokenizes prompt and completion separately so we can mask.

    The model sees prompt + completion as one sequence. But the labels
    are -100 across the prompt, so the loss only counts the SQL.

    Without this, ~95% of the training signal goes into learning to
    reproduce schemas - which we never ask the model to do.
    """

    def __init__(self, path, tokenizer, max_len, mask_prompt=True):
        self.rows = [json.loads(l) for l in open(path)]
        self.tok = tokenizer
        self.max_len = max_len
        self.mask_prompt = mask_prompt

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]

        # Wrap the prompt the way the model expects to be spoken to -
        # the same wrapping run_eval.py uses at inference. If these
        # differed, the model would be trained on one format and
        # asked in another.
        if getattr(self.tok, "chat_template", None):
            prompt = self.tok.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}],
                tokenize=False, add_generation_prompt=True)
        else:
            prompt = r["prompt"]

        completion = r["completion"] + self.tok.eos_token

        p_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        c_ids = self.tok(completion, add_special_tokens=False)["input_ids"]

        ids = p_ids + c_ids

        if self.mask_prompt:
            labels = [IGNORE] * len(p_ids) + c_ids[:]
        else:
            labels = ids[:]

        # Truncate from the LEFT if too long. Cutting from the right
        # would remove the SQL - the one thing we are training on.
        # Losing some schema is survivable; losing the answer is not.
        if len(ids) > self.max_len:
            ids = ids[-self.max_len:]
            labels = labels[-self.max_len:]

        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    """Pad a batch to its own longest example, not to max_len.

    Most examples are ~366 tokens while max_len is 2400, so padding
    everything to 2400 would waste most of the compute.
    """
    width = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        gap = width - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * gap)
        labels.append(b["labels"] + [IGNORE] * gap)      # never score padding
        attn.append([1] * len(b["input_ids"]) + [0] * gap)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attn),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None,
                    help="train on only the first N examples - for a quick check")
    ap.add_argument("--out", default=None,
                    help="override output_dir from the config. Colab's local "
                         "disk is wiped when the session ends, so point this "
                         "at a Drive folder there.")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the newest checkpoint in output_dir, "
                         "restoring weights, optimizer state, LR position and "
                         "place in the data. Use after a killed Colab session.")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.out:
        cfg["output_dir"] = args.out
    print(json.dumps(cfg, indent=2, default=str))

    if torch.backends.mps.is_available():
        device = "mps"
        # bf16 on MPS. bf16 has fp32's exponent range and only gives
        # up mantissa precision, so it needs no gradient scaler (that
        # is an fp16 problem, and the scaler is CUDA-only anyway).
        # Halves the weights, 6.2 GB -> 3.1 GB, and halves activation
        # memory too. fp32 here drove 18 GB into swap and the run
        # degraded from 16 s/step to 167 s/step.
        dtype = torch.bfloat16
    elif torch.cuda.is_available():
        device = "cuda"
        # Native bf16 needs Ampere (compute capability 8.0+). Older cards
        # report bf16 as "supported" because torch can emulate it, but
        # emulation is slow. Measured on a T4 (cc 7.5), one 4096x4096
        # matmul: fp16 6.4 ms, fp32 33.5 ms, bf16 56.6 ms - emulated bf16
        # is worse than full precision. fp16 needs a gradient scaler,
        # which does exist on CUDA.
        major, _ = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        device, dtype = "cpu", torch.float32
    print(f"\ndevice {device}  dtype {dtype}")

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=dtype)
    # The KV cache speeds up generation by storing earlier tokens'
    # keys and values. During training the whole sequence goes through
    # in one pass, so there is nothing to reuse - it only costs memory.
    model.config.use_cache = False

    lora = LoraConfig(
        r=cfg["rank"],
        lora_alpha=cfg["alpha"],
        lora_dropout=cfg["dropout"],
        target_modules=cfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    # Gradient checkpointing recomputes activations during the backward
    # pass instead of storing them. With a frozen base the inputs have
    # no grad by default, so the recomputation has nothing to attach to
    # - this line fixes that. Without it, checkpointing silently does
    # nothing and you run out of memory anyway.
    model.enable_input_require_grads()
    # The gradient scaler refuses to unscale fp16 gradients
    # ("Attempting to unscale FP16 gradients"), and an fp16 weight near
    # 1.0 cannot even represent a 2e-4 update - it rounds straight back.
    # So the trainable parameters stay fp32 while the frozen base is
    # fp16: 18.5M * 4 bytes = 74 MB, against 3.1 GB saved on the base.
    if dtype == torch.float16:
        for prm in model.parameters():
            if prm.requires_grad:
                prm.data = prm.data.float()
    model.print_trainable_parameters()
    model = model.to(device)

    data = SQLDataset(cfg["train_file"], tok, cfg["sequence_length"],
                      mask_prompt=cfg.get("mask_prompt", True))
    if args.limit:
        data.rows = data.rows[:args.limit]
    print(f"{len(data)} training examples   mask_prompt={data.mask_prompt}")

    steps_per_epoch = len(data) // (cfg["batch_size"] * cfg["grad_accum"])
    total_steps = steps_per_epoch * cfg["epochs"]

    # transformers 5.x removed warmup_ratio and kept warmup_steps. The
    # ratio is the more useful thing to write in a config - it stays
    # correct when the dataset size changes - so we keep it there and
    # convert here. Checked with inspect.signature rather than guessed.
    warmup_steps = max(1, int(total_steps * cfg["warmup_ratio"]))

    print(f"{steps_per_epoch} updates per epoch, {total_steps} total, "
          f"{warmup_steps} warmup\n")

    targs = TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=float(cfg["learning_rate"]),
        warmup_steps=warmup_steps,
        weight_decay=cfg["weight_decay"],
        lr_scheduler_type=cfg["lr_scheduler"],
        # Store a few activations and recompute the rest during the
        # backward pass. Roughly 30% slower, roughly 70% less memory.
        # Without this, a 2400-token sequence through 28 layers in
        # fp32 needs ~30 GB of activations and MPS runs out.
        gradient_checkpointing=True,
        # Mixed precision: compute in fp16, with a gradient scaler so
        # small gradients do not underflow to zero. No-op off fp16.
        fp16=(dtype == torch.float16),
        logging_steps=20,
        # Colab kills idle sessions after about 90 minutes and wipes the
        # machine. Saving only at the end means a session death costs the
        # whole run, so checkpoint periodically and keep the last two.
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        report_to=[],                   # no wandb
        seed=cfg["seed"],
        use_cpu=(device == "cpu"),
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=data,
        data_collator=lambda b: collate(b, tok.pad_token_id),
    )

    t0 = time.time()
    # True makes the Trainer find the newest checkpoint-* in output_dir
    # itself. None means start from scratch - note that False would be
    # taken as "a checkpoint path" and is not the same thing.
    trainer.train(resume_from_checkpoint=args.resume or None)
    mins = (time.time() - t0) / 60

    os.makedirs(cfg["output_dir"], exist_ok=True)
    model.save_pretrained(cfg["output_dir"])
    tok.save_pretrained(cfg["output_dir"])
    # Save the exact config next to the adapter. Six weeks from now,
    # "which settings produced this?" has an answer.
    with open(f"{cfg['output_dir']}/train_config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(f"\ntrained in {mins:.1f} min")
    print(f"adapter saved to {cfg['output_dir']}")


if __name__ == "__main__":
    main()
