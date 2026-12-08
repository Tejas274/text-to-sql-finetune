# Adapters

LoRA adapters trained on Spider. The weights are not in git (`adapters/`
is ignored) - this file is the index, so the repo records what exists
and what it scored even though the binaries live in Google Drive.

## Naming

```
r{rank}_{modules}_e{epochs}[_{variant}]
```

| part      | values      | meaning                          |
| --------- | ----------- | -------------------------------- |
| `rank`    | `8`, `16`   | LoRA rank                        |
| `modules` | `all`, `qv` | `all-linear`, or `q_proj,v_proj` |
| `epochs`  | `e1`, `e2`  | passes over the training set     |
| `variant` | `nomask`    | anything else that differs       |

So `r16_all_e2` is rank 16, all linear layers, 2 epochs.

## Inside each folder

```
adapter_model.safetensors    the trained matrices
adapter_config.json          rank, alpha, target modules
train_config.yaml            the exact settings used
tokenizer files              copied from the base model
```

## The adapters

| adapter              | rank | modules | epochs | trained on      | dev L1    | asks |
| -------------------- | ---- | ------- | ------ | --------------- | --------- | ---- |
| `r16_all_e2`         | 16   | all     | 2      | Colab T4, 2h21m | **72.8%** | does fine-tuning beat the base model? **yes, +16.6** |
| `r16_all_e1`         | 16   | all     | 1      | Colab T4, 1h10m | **70.3%** | does the second epoch earn its place? **marginally, and only on joins** |
| `r8_all_e2`          | 8    | all     | 2      | Colab T4, 2h18m | **71.8%** | is rank 16 worth double rank 8? **no** |
| `r16_qv_e2`          | 16   | qv      | 2      | -               | -         | do the MLP adapters pay for themselves? |
| `r16_all_e2_nomask`  | 16   | all     | 2      | -               | -         | does masking the prompt matter? |

Baselines, no adapter:

| model                       | L0    | L1    | L1rows |
| --------------------------- | ----- | ----- | ------ |
| Qwen2.5-Coder-1.5B-Instruct | 47.9% | 56.2% | 54.5%  |
| Qwen2.5-1.5B-Instruct       | 39.1% | 47.3% | 45.5%  |

The L1rows column looks like a drop of about 1.7 points, but it does
not survive a significance test. See "Example rows in the schema"
below - treat that column as no measurable effect, not as a penalty.

## Training one

```bash
python src/train.py --config configs/r16_all.yaml
```

On Colab add `--out` pointing at a Drive folder, because Colab's local
disk is wiped when the session ends:

```bash
python src/train.py \
  --config configs/r16_all.yaml \
  --out "/content/drive/MyDrive/Colab Notebooks/text-to-sql-finetune/adapters/r16_all_e2"
```

Add `--resume` to continue from the newest checkpoint after a killed
session.

## Evaluating one

```bash
python src/run_eval.py \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --adapter adapters/r16_all_e2 \
  --harness L1 --split dev \
  --out results/qwen15b_r16all_e2_L1.jsonl
```

## Result: r16_all_e2

Spider dev, 1,034 questions, L1 harness, execution accuracy.

```
base Qwen2.5-Coder-1.5B      56.2%
+ LoRA r16 all-linear 2ep    72.8%
                             +16.6
```

### Where the gain came from

```
            base   tuned   change
correct      581     753    +172
wrong        197     199      +2
error        256      82    -174
```

`wrong` barely moved. The model is not noticeably better at choosing
the right query logic - it produces about as many queries that run and
return the wrong rows. Essentially the entire gain is broken SQL
becoming correct SQL.

One error type accounts for most of it:

```
no such column        234  ->   72      -69%
no such table          13  ->    7
misuse of aggregate     7  ->    1
```

This matches the pre-training failure analysis, where 91.4% of baseline
errors were `no such column`. The fine-tune did not teach the model
SQL - it already knew SQL, with 0 syntax errors at baseline. It taught
it to keep track of which columns belong to which table.

### By query complexity

```
                  n     base    tuned   delta
single table    544    67.8%    80.7%   +12.9
one join        284    49.3%    73.9%   +24.6
multi-join       47    14.9%    31.9%   +17.0
nested          159    40.9%    56.0%   +15.1
```

Single joins gained most, which fits the diagnosis: a join is exactly
where you must know which table owns which column. Multi-join more
than doubled but remains weak at 31.9%.

### Caveat

These are dev-set numbers, and from here on every choice - rank,
target modules, epochs - is made by looking at these same 1,034
questions. The test split stays sealed until the choosing stops.

## Result: r16_all_e1 vs r16_all_e2

```
base          56.2%
r16_all_e1    70.3%     1h10m on a T4
r16_all_e2    72.8%     2h21m on a T4
```

### Is the +2.5 real?

Both models were scored on the same 1,034 questions, so the right test
is McNemar's rather than comparing two independent proportions:

```
e2 fixed what e1 got wrong :  82
e2 broke what e1 got right :  56
net                        : +26
chi2 = 4.53   p = 0.033
```

Significant at 0.05, but only just, and this study makes several
comparisons - so this is "a small advantage, marginally significant",
not "two epochs is better".

Note the churn: the two models disagree on 138 questions and happen to
net out 26 in e2's favour. They are not the same model with one of
them slightly improved.

### Where the gain actually is

```
                  n     base      e1      e2
single table    544    67.8%   81.4%   80.7%
one join        284    49.3%   64.4%   73.9%
multi-join       47    14.9%   25.5%   31.9%
nested          159    40.9%   56.0%   56.0%
```

The second epoch buys join accuracy and nothing else. Single-table
accuracy drops slightly, nested queries do not move at all, and the
whole gain is concentrated in multi-table questions.

That fits the failure analysis: the thing fine-tuning fixes is losing
track of which table owns which column, which only bites when there is
more than one table. One pass teaches the model to write clean SQL
from a schema; the second is where it learns the relationships between
tables well enough to join them.

**Practical read:** if the workload is simple lookups, one epoch is
enough and costs half the GPU time. If it involves joins, the second
epoch is worth it.

### Method note

Both runs used a Tesla T4 in fp16, same seed, same data order. The
only config difference is `epochs`, which also halves the cosine
schedule length and the warmup (51 steps -> 25), since `warmup_ratio`
is a fraction of the run.

## Example rows in the schema

`L1rows` puts three sample rows per table into the schema block. I tried
it on the base model early on, saw a 1.75 point drop, and wrote it off.
After fine-tuning I ran it again and got +1.6, so the sign flipped.

```
                 L1       L1rows    delta
base           56.2%      54.5%     -1.6
fine-tuned     72.8%      74.4%     +1.5
```

For about ten minutes I thought this was the most interesting thing in
the project - a prompt change that hurts a base model and helps a tuned
one. Then I ran McNemar on it and neither direction survives:

```
             rows fixed   rows broke   net   p
base              67          84       -17   0.193
fine-tuned        49          33       +16   0.098
```

Something like a hundred questions swap answers each way, and what's
left over is noise. So the -1.75 I put in the baseline table shouldn't
have been there as a number, and I've gone back and softened it. Same
goes for the +1.6.

The one thing that does look consistent is which bucket moves. Errors
drop 82 to 67, wrong answers stay flat at 199 and 198. Rows seem to help
the query run, not help it be right, which makes sense - seeing
`'North America'` in a column tells you how to write the comparison but
says nothing about whether you picked the right column.

They also cost about 28% more time (20.5 min vs 16.0 across dev) since
the prompts get longer. Not using them.

## Rank 8 vs rank 16

Halved the rank and halved alpha along with it, so the adapter's
`alpha/rank` multiplier stays at 2 and the learning rate stays valid.
Everything else is the same - same T4, same seed, same data order.

```
base         56.2%
r8_all_e2    71.8%    9.2M params
r16_all_e1   70.3%    18.5M params, half the training time
r16_all_e2   72.8%    18.5M params
```

Rank 16 finishes a point ahead. McNemar puts that at p=0.305, so
there's nothing in it. Half the adapter does the same job, and rank 8
isn't even faster to train - 2h18m against 2h21m - because the adapter
is about 1% of the computation either way. You pay for rank in
capacity, not in time.

Lining up all three fine-tunes next to each other is the more useful
view:

```
base -> any fine-tune       +14 to +17     clearly real
between the fine-tunes      0 to 2.5       one marginal, two null
```

```
r8 vs r16, both 2 epochs    net +11   p = 0.305
r16_e1 vs r16_e2            net +26   p = 0.033
r16_e1 vs r8_e2             net +15   p = 0.210
```

As far as this benchmark can tell, the three fine-tuned models are the
same model. What mattered was fine-tuning at all. Rank, epochs and
example rows are noise or close to it, and I'd have guessed otherwise
before running them - rank especially, since it's the first knob
everyone reaches for.

### By query complexity

```
                  n     base   r8_e2  r16_e1  r16_e2
single table    544    67.8%   82.4%   81.4%   80.7%
one join        284    49.3%   67.3%   64.4%   73.9%
multi-join       47    14.9%   29.8%   25.5%   31.9%
nested          159    40.9%   56.0%   56.0%   56.0%
```

Nested queries land on exactly 56.0% for all three models, which is 89
of 159 each. Three runs hitting the same count could be luck, but it's
odd enough to be worth a look.
