# text-to-sql-finetune

What makes a small model better at writing SQL: changing the model, or
changing what you show it?

I measured both on the same 1,034 questions with the same scorer.

The short answer is that fine-tuning a 1.5B model moved it from 56.2%
to 72.8% on Spider dev, the biggest single effect I found. But it
didn't learn SQL. It already wrote syntactically valid SQL before
training - zero syntax errors across the whole benchmark. What 6,900
examples taught it was which table a column lives in.

Before any of that, a worse model with a well-formatted schema matched
a better model with a badly-formatted one, 47.3% against 47.9%.
Rewriting a prompt template bought about as much as switching to a
model pretrained on code.

After the fine-tune I tried the three knobs everyone reaches for: LoRA
rank, number of epochs, and how much of the database to show. One came
out marginal, two came out as nothing, and one of the nulls was me
correcting a number I'd already written down as a finding.

Everything here comes out of `src/run_eval.py`, and the raw
per-question results are in `results/`.

## How it's measured

**Execution accuracy.** Run the predicted SQL and the gold SQL against
the real SQLite database and compare the rows they return. If the gold
query has an `ORDER BY`, compare in order; otherwise compare as
multisets, so duplicates count but order doesn't.

This is harder to game than string matching and it's what you'd
actually care about in production - two differently-written queries
that return the same rows are both correct.

**The scorer was built and tested before any model ran.** I scored
every gold query against itself first and got 100.00% on all 1,034.
That sounds trivial, but it catches timeouts, encoding problems and
comparison bugs before they quietly become model results.

Each query gets 5 seconds. Outcomes are `correct`, `wrong` (ran, wrong
rows), `error` (didn't run), `timeout`, `empty`, `gold_failed`.

## Setup

```
model       Qwen/Qwen2.5-Coder-1.5B-Instruct
data        Spider train, 6,900 examples (100 dropped on music_2)
method      LoRA, rank 16, alpha 32, all linear layers
training    2 epochs, lr 2e-4, effective batch 8, 2,400 token cap
hardware    one Colab T4, fp16, 2h21m
adapter     74 MB, 18,464,768 trainable parameters (1.18% of the model)
```

Prompts come from one template in `src/template.py` so training and
evaluation can't drift apart. Loss is computed on the SQL only, not on
the prompt - the prompts run ~366 tokens and the SQL ~15, so without
masking about 95% of the training signal would go into learning to
copy schemas back.

## Results

Spider dev, 1,034 questions, execution accuracy.

Baselines, no fine-tuning. L0 is a compact schema listing, L1 is the
real `CREATE TABLE` DDL, L1rows adds three example rows per table.

| model                       | L0    | L1    | L1rows |
| --------------------------- | ----- | ----- | ------ |
| Qwen2.5-Coder-1.5B-Instruct | 47.9% | 56.2% | 54.5%  |
| Qwen2.5-1.5B-Instruct       | 39.1% | 47.3% | 45.5%  |

Fine-tuned, all at L1:

| adapter      | rank | epochs | accuracy | training |
| ------------ | ---- | ------ | -------- | -------- |
| `r16_all_e2` | 16   | 2      | **72.8%**| 2h21m    |
| `r8_all_e2`  | 8    | 2      | 71.8%    | 2h18m    |
| `r16_all_e1` | 16   | 1      | 70.3%    | 1h10m    |

By query complexity, classified from the gold SQL:

```
                  n     base   r8_e2  r16_e1  r16_e2
single table    544    67.8%   82.4%   81.4%   80.7%
one join        284    49.3%   67.3%   64.4%   73.9%
multi-join       47    14.9%   29.8%   25.5%   31.9%
nested          159    40.9%   56.0%   56.0%   56.0%
```

## What fine-tuning actually changed

This is the part I didn't expect.

```
            base   tuned   change
correct      581     753    +172
error        256      82    -174
wrong        197     199      +2
```

`error` means the query crashed. `wrong` means it ran and returned the
wrong rows.

Errors fell by 174. Wrong answers didn't move at all. So essentially
every point gained came from broken SQL becoming valid SQL, and the
model got no better at choosing the right query.

One error type is nearly the whole story:

```
no such column        234  ->   72      -69%
no such table          13  ->    7
misuse of aggregate     7  ->    1
```

The base model wrote zero syntax errors. It knew SQL fine. What it
kept getting wrong was which table owned which column, and that's what
6,900 schema-and-question pairs fixed. Which, in hindsight, is exactly
what those examples demonstrate - nothing more mysterious than that.

It also explains the complexity table. Single-table queries gained
least, because there's less to confuse. Joins gained most, because a
join is precisely where you have to know which table owns what.

## What didn't matter

| change                 | delta | McNemar p | verdict      |
| ---------------------- | ----- | --------- | ------------ |
| 1 epoch -> 2 epochs    | +2.5  | 0.033     | marginal     |
| rank 8 -> rank 16      | +1.0  | 0.305     | nothing      |
| example rows, base     | -1.6  | 0.193     | nothing      |
| example rows, tuned    | +1.5  | 0.098     | nothing      |

All four are paired comparisons on the same questions, so McNemar's
test is the right one rather than comparing two independent
proportions.

Stand back and the shape is:

```
base -> any fine-tune       +14 to +17     unmistakable
between the fine-tunes      0 to 2.5       one marginal, two null
```

As far as this benchmark can tell, the three fine-tuned models are the
same model. What mattered was fine-tuning at all.

Two details worth keeping:

**The epoch result is noisier than +2.5 suggests.** The two models
disagree on 138 questions - 82 that two epochs fixed, 56 it broke -
and the +26 net is what's left. They aren't the same model with one
slightly improved.

**And the nested row is a coincidence.** All three fine-tunes score
exactly 89 of 159 on nested queries, but on different questions. They
agree on only 75 of them. Three identical totals hiding 27
disagreements is a decent argument for not reading much into any
single aggregate.

I also had example rows recorded as -1.75 in the baseline table and
treated it as a real effect. Re-testing on the fine-tuned model gave
+1.6, and McNemar says neither is distinguishable from noise. I've
corrected it.

## Retry on error

If the query crashes, hand the model its own query plus the SQLite
error and ask it to fix it. One extra attempt, nothing else changed.

```
              before   after   delta   fixed  broke      p
base           56.2%   59.3%   +3.1      32      0   0.0000
fine-tuned     72.8%   74.1%   +1.3      13      0   0.0009
```

The `broke` column is the interesting one. Zero, both times, and not
by luck - retry only fires on queries that already failed to run, so
there's nothing working for it to damage. It's the only change I
tested that can't make things worse, and the only one that clears
p=0.05 without argument.

It only fires on `error` and `timeout`, never on a query that ran and
returned the wrong rows. Spotting a wrong answer needs the gold query,
and a deployed system doesn't have one - retrying on `wrong` would
mean using the test labels at inference time. That caps this at the 82
errors the fine-tuned model has left, so 7.9 points was the ceiling
and it got 1.3 of them.

I expected the fine-tuned model to be worse at this. It's been
specialised on one prompt shape 6,900 times, and the repair prompt is
a format it has never seen, so I thought it would ignore the error and
repeat itself. It does the opposite:

```
                   regenerated the same query    error -> correct
base                    119/256   (46%)              12.5%
fine-tuned               22/82    (27%)              15.9%
```

The fine-tuned model changes its answer more often and converts more
of its errors. The base model gains more points only because it had
256 errors to work with instead of 82.

Most retries still fail - 73.8% of the base model's and 57.3% of the
fine-tuned one's end in another error. One retry fixes roughly one
failure in seven.

## Self-consistency, and why it doesn't work here

The idea: generate five queries instead of one, run all five, return
the result set that comes up most often. It targets the ~200 answers
that run but return the wrong rows, which retry can't touch.

Before building the voting logic I measured whether there was anything
to vote on - 60 failures sampled at random across 14 databases, five
samples each at temperature 0.7.

```
oracle@5     correct answer was generated at all    14/60   23.3%
majority@5   correct answer won the vote             0/60    0.0%
             generated but outvoted                 14/14
```

Zero. Every time the model produced the right answer, the vote threw
it away.

The reason is in how concentrated the votes were. On most questions
four or five of the five samples agreed with each other:

```
5 samples identical     22/60   36.7%
4 of 5 agreeing         ~20/60
```

When this model is wrong, it is wrong the same way four times out of
five, and the correct answer turns up once as the minority.

That breaks the assumption the whole technique rests on. Self-consistency
works when errors are random - scattered in different directions, so the
one thing the samples agree on is the truth. Here it's inverted. The
error is what they agree on and the truth is the outlier.

It follows from the fine-tune. 6,900 examples of one prompt shape
producing one SQL shape gives you a model with very sharp output
distributions. That confidence is what you want when it's right, and
it's exactly why voting can't rescue it when it isn't. The same
property showed up in the retry run, where the model regenerated a
byte-identical query 27% of the time with an error message sitting in
the prompt.

The 23.3% oracle figure does say the headroom is real - a better
selector might reach some of it, maybe by preferring samples that
execute without error. But the ceiling is 23% of 281 failures, about
6 points at absolute best, and majority voting gets none of it. I
stopped here rather than build it.

Metric definitions, since the naming isn't fully standard:
`oracle@k` is whether the correct result appeared among the k samples,
`majority@k` is whether it won the vote.

## Model or harness

Every change measured, grouped by which side it sits on.

| side    | change                  | delta | verdict               |
| ------- | ----------------------- | ----- | --------------------- |
| harness | schema format L0 -> L1  | +8.3  | large, free           |
| harness | example rows            | ~0    | null (p=0.19 / 0.10)  |
| harness | retry on error          | +1.3  | small, certain, no risk |
| harness | self-consistency        | 0     | fails - the error is the majority |
| model   | code pretraining        | +9.0  | large, costs a model swap |
| model   | fine-tuning             | +16.6 | largest               |
| model   | rank 8 -> 16            | +1.0  | null (p=0.31)         |
| model   | 1 epoch -> 2            | +2.5  | marginal (p=0.03)     |

The model side wins on magnitude. Fine-tuning is twice the biggest
harness effect.

The harness wins on effort. Rewriting the schema template took an
afternoon and bought 8.3 points; the fine-tune took a dataset, a
training script, two hours of GPU and a 74 MB artifact to deploy, for
16.6. And the single most quotable number in the project is that
Qwen2.5-Coder at L0 scores 47.9% while plain Qwen at L1 scores 47.3%
- a careless harness threw away the entire advantage of a better
model.

What surprised me is how little the fiddly decisions mattered. Of the
seven changes above, two are large, one is marginal, three are null,
and one is small but reliable. Most of the effort went into the three
nulls.

## Limitations

**Spider's gold queries are not all correct.** Four questions had
predictions and gold that looked textually identical but scored wrong.
Two turned out to be benchmark errors: the gold query searches for
`continent = "north america"` while the data stores `'North America'`,
and SQLite's `=` is case-sensitive, so the gold answer is null and the
model's correct answer is marked wrong.

```sql
-- gold, returns (None, None)
select sum(population), avg(surfacearea) from country
where continent = "north america" and surfacearea > 3000
```

I found those by inspecting only the four easiest-to-spot cases, so
"at least two" is the honest claim, not "exactly two". Execution
accuracy on Spider dev therefore has a ceiling below 100%, and small
gaps between systems should be read with that in mind.

**Everything here is the dev split.** Every decision I made - rank,
epochs, schema format - was made by looking at these same 1,034
questions. The test split is untouched.

**One seed per configuration.** I haven't measured run-to-run variance,
so some of what I'm calling a null could be a real effect smaller than
the noise, and the one marginal result could be luck.

## Reproducing it

```bash
pip install -r requirements.txt

# prepare training data from the Spider download
python src/prepare_data.py

# train (on a GPU; --out sends the adapter somewhere that survives)
python src/train.py --config configs/r16_all.yaml

# evaluate
python src/run_eval.py \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --adapter adapters/r16_all_e2 \
  --harness L1 --split dev \
  --out results/qwen15b_r16all_e2_L1.jsonl
```

`adapters/README.md` has the full index of what was trained, with the
settings and the result for each one.

## What's next

The same 1,034 questions through a frontier model on this harness and
this scorer, with cost per thousand queries next to the accuracy, so
the comparison is measured rather than cited from a leaderboard.
