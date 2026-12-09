"""Build a side-by-side page of what each model actually wrote.

Accuracy tables say one model is worse than another. They don't show
how. This renders a handful of questions with every model's SQL next
to the gold query, so the failure modes are visible rather than
summarised.

The questions are chosen by hand - each one illustrates something the
results tables claim - but everything else comes out of the result
files, so the page regenerates if the numbers change.

    python notebooks/05_make_examples.py                 -> docs/examples.html
    python notebooks/05_make_examples.py --artifact      -> docs/examples.body.html
"""

import argparse
import html
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

RESULTS = "results"
MODELS = [
    ("This 1.5B + LoRA", "qwen15b_r16all_e2_L1.jsonl",   "72.8%", "free"),
    ("Claude Haiku 5.5", "claude_haiku_5_5_L1.jsonl",    "78.1%", "$0.10"),
    ("Claude Sonnet 5.5", "claude_sonnet_5_5_L1.jsonl",  "83.0%", "$2.06"),
    ("Claude Opus 5.5",  "claude_opus_5_5_L1.jsonl",     "92.6%", "$4.14"),
]

# idx -> (what this one shows, longer note)
PICKS = [
    (0, "Everyone gets the easy ones",
     "Two thirds of Spider dev looks like this. A single table, no join, "
     "no aggregation to speak of. All four models answer it identically "
     "and the 1.5B is no worse than Opus. The benchmark is decided on "
     "the other third."),
    (35, "Where the 1.5B beats Haiku",
     "Haiku uses a LEFT JOIN, which keeps singers who have never played "
     "a concert and counts them as having one. The fine-tuned model "
     "picks the inner join. This is the only category where anything "
     "here beats a frontier model - single-join queries, 73.9% against "
     "Haiku's 68.3% - and it is exactly what the fine-tune was shown "
     "6,900 examples of."),
    (12, "The 1.5B's signature failure: over-joining",
     "The answer is one table. The fine-tuned model joins to "
     "singer_in_concert anyway, looking for a column that lives "
     "somewhere else, and the query fails to run. Fine-tuning taught it "
     "that schemas have relationships; it did not teach it when to "
     "ignore them. 33 of its 82 remaining errors are this shape."),
    (53, "Three tables is where it falls apart",
     "All three frontier models get this. The 1.5B joins the same three "
     "tables and still returns the wrong rows. On multi-join queries it "
     "scores 31.9% against Haiku's 68.1% - the single widest gap in the "
     "whole comparison. Holding three tables at once is capability, and "
     "fine-tuning does not add it."),
    (810, "A question nobody can get right",
     "Every model produced the same correct query and every one was "
     "marked wrong. The gold query searches for \"north america\" in "
     "lowercase; the column contains 'North America', and SQLite's = is "
     "case-sensitive, so the answer key returns nulls. 44 of the 1,034 "
     "gold queries have been lowercased this way and at least 8 of them "
     "return nothing at all."),
]

BADGE = {"correct": ("ok", "correct"), "wrong": ("bad", "wrong rows"),
         "error": ("err", "failed to run"), "timeout": ("err", "timed out"),
         "empty": ("err", "no SQL")}


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return [json.loads(l) for l in f if l.strip()]


def sql_block(sql):
    """SQL as one statement per clause, so long queries stay readable."""
    import re
    s = " ".join((sql or "").split())
    if not s:
        return "<em>no query produced</em>"
    s = re.sub(r"\s+(FROM|WHERE|GROUP BY|ORDER BY|HAVING|LIMIT|JOIN|"
               r"LEFT JOIN|INNER JOIN|AND|OR|UNION|EXCEPT|INTERSECT)\s+",
               r"\n\1 ", s, flags=re.I)
    return html.escape(s)


def build(body_only=False):
    data = {name: load(f) for name, f, _, _ in MODELS}
    gold = data[MODELS[0][0]]

    out = []
    out.append('<meta name="claude:viewport-fit-sides" content="cover">')
    out.append("<title>Four Models, Five Questions</title>")
    out.append('<meta name="claude:search" content="A side-by-side comparison '
               'of SQL written by a fine-tuned 1.5B model and by Claude Haiku, '
               'Sonnet and Opus, for five questions from the Spider benchmark. '
               'Each example shows every model\'s query, whether it ran, and '
               'what it got wrong. Reads like a code review or a diff of model '
               'outputs.">')
    out.append(STYLE)

    out.append('<div class="wrap">')
    out.append('<header class="masthead">')
    out.append('<p class="eyebrow">Spider dev &middot; 1,034 questions &middot; execution accuracy</p>')
    out.append('<h1>Four models, five questions</h1>')
    out.append('<p class="standfirst">An accuracy table tells you one model is '
               'worse than another. It does not tell you how. These five '
               'questions are picked from the 1,034 because each one shows '
               'something a number cannot.</p>')
    out.append('<div class="scores">')
    for name, _, acc, cost in MODELS:
        mine = " mine" if "1.5B" in name else ""
        out.append(f'<div class="score{mine}"><span class="sname">{html.escape(name)}</span>'
                   f'<span class="sacc">{acc}</span>'
                   f'<span class="scost">{cost} / 1k</span></div>')
    out.append('</div>')
    out.append('</header>')

    for idx, headline, note in PICKS:
        g = gold[idx]
        out.append('<section class="case">')
        out.append(f'<p class="kicker">{html.escape(headline)}</p>')
        out.append(f'<h2>{html.escape(g["question"])}</h2>')
        out.append(f'<p class="db">database <code>{html.escape(g["db_id"])}</code>'
                   f' &middot; question {idx} of 1,034</p>')
        out.append(f'<p class="note">{html.escape(note)}</p>')

        out.append('<div class="answer gold">')
        out.append('<div class="who"><span class="label">Spider\'s answer key</span></div>')
        out.append(f'<pre><code>{sql_block(g["gold_sql"])}</code></pre>')
        out.append('</div>')

        for name, _, _, _ in MODELS:
            r = data[name][idx]
            cls, word = BADGE.get(r["outcome"], ("err", r["outcome"]))
            mine = " mine" if "1.5B" in name else ""
            out.append(f'<div class="answer{mine}">')
            out.append(f'<div class="who"><span class="label">{html.escape(name)}</span>'
                       f'<span class="badge {cls}">{word}</span></div>')
            out.append(f'<pre><code>{sql_block(r.get("pred_sql"))}</code></pre>')
            if r.get("error"):
                out.append(f'<p class="errline">{html.escape(str(r["error"])[:120])}</p>')
            out.append('</div>')
        out.append('</section>')

    out.append('<footer><p>Every model answered the same prompt, built by the '
               'same template, and was scored by running its query against the '
               'real database and comparing rows. Nothing here is graded by '
               'string match.</p></footer>')
    out.append('</div>')

    body = "\n".join(out)
    if body_only:
        return body
    return ("<!doctype html>\n<html lang=\"en\">\n<head>\n"
            "<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
            f"{body}\n</head>\n<body>\n</body>\n</html>")


STYLE = """<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>
/* Layout: one column, each question a stack of answers that read like a
   diff. Type from IBM Plex - the family grew up around data terminals,
   which is where SQL lives. */
:root{
  --bg:#fbfaf8; --panel:#ffffff; --line:#e3e0da; --fg:#1c1b19;
  --muted:#6b675f; --accent:#0f6b63;
  --ok:#1b6b3a; --ok-bg:#e8f3ec; --bad:#8a5a00; --bad-bg:#fbf1dd;
  --err:#9b2c2c; --err-bg:#fbeaea;
  --sans:"IBM Plex Sans",system-ui,-apple-system,sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --bg:#16181a; --panel:#1e2124; --line:#2e3338; --fg:#e8e6e2;
  --muted:#9aa0a6; --accent:#4fd6c6;
  --ok:#7fd6a0; --ok-bg:#15291e; --bad:#e3b465; --bad-bg:#2a2214;
  --err:#f0908f; --err-bg:#2c1a1a; color-scheme:dark;
}}
:root[data-theme="dark"]{
  --bg:#16181a; --panel:#1e2124; --line:#2e3338; --fg:#e8e6e2;
  --muted:#9aa0a6; --accent:#4fd6c6;
  --ok:#7fd6a0; --ok-bg:#15291e; --bad:#e3b465; --bad-bg:#2a2214;
  --err:#f0908f; --err-bg:#2c1a1a; color-scheme:dark;
}
body{background:var(--bg);color:var(--fg);font-family:var(--sans);
  font-size:16px;line-height:1.55;-webkit-font-smoothing:antialiased}
.wrap{max-width:62rem;margin:0 auto;
  padding-left:max(16px,env(safe-area-inset-left,0px));
  padding-right:max(16px,env(safe-area-inset-right,0px));
  padding-block:3.5rem 4rem}
.masthead{border-bottom:2px solid var(--fg);padding-bottom:2rem;margin-bottom:3rem}
.eyebrow{font-family:var(--mono);font-size:.75rem;letter-spacing:.08em;
  text-transform:uppercase;color:var(--muted);margin:0 0 .75rem}
h1{font-size:clamp(1.9rem,5vw,2.9rem);line-height:1.08;margin:0 0 1rem;
  font-weight:600;letter-spacing:-.02em;text-wrap:balance}
.standfirst{max-width:38rem;color:var(--muted);margin:0 0 2rem;font-size:1.05rem}
.scores{display:grid;grid-template-columns:repeat(auto-fit,minmax(10rem,1fr));gap:1px;
  background:var(--line);border:1px solid var(--line)}
.score{background:var(--panel);padding:.9rem 1rem;display:flex;flex-direction:column;gap:.15rem;min-width:0}
.score.mine{background:color-mix(in srgb,var(--accent) 9%,var(--panel))}
.sname{font-size:.8rem;color:var(--muted)}
.sacc{font-family:var(--mono);font-size:1.4rem;font-variant-numeric:tabular-nums;font-weight:500}
.scost{font-family:var(--mono);font-size:.75rem;color:var(--muted)}
.case{margin-bottom:4rem}
.kicker{font-family:var(--mono);font-size:.75rem;letter-spacing:.06em;
  text-transform:uppercase;color:var(--accent);margin:0 0 .5rem}
h2{font-size:clamp(1.15rem,3vw,1.5rem);line-height:1.3;margin:0 0 .4rem;
  font-weight:600;text-wrap:balance}
.db{font-family:var(--mono);font-size:.78rem;color:var(--muted);margin:0 0 1rem}
.db code{font-size:inherit}
.note{max-width:40rem;color:var(--muted);margin:0 0 1.5rem}
.answer{border:1px solid var(--line);border-radius:3px;background:var(--panel);
  margin-bottom:.6rem;overflow:hidden;min-width:0}
.answer.gold{border-color:var(--fg);border-width:1px}
.answer.mine{border-left:3px solid var(--accent)}
.who{display:flex;align-items:center;justify-content:space-between;gap:1rem;
  padding:.55rem .9rem;border-bottom:1px solid var(--line);flex-wrap:wrap}
.label{font-size:.82rem;font-weight:500}
.badge{font-family:var(--mono);font-size:.68rem;letter-spacing:.05em;
  text-transform:uppercase;padding:.15rem .5rem;border-radius:2px;white-space:nowrap}
.badge.ok{color:var(--ok);background:var(--ok-bg)}
.badge.bad{color:var(--bad);background:var(--bad-bg)}
.badge.err{color:var(--err);background:var(--err-bg)}
pre{margin:0;padding:.8rem .9rem;overflow-x:auto;font-family:var(--mono);
  font-size:.82rem;line-height:1.5;white-space:pre}
.errline{font-family:var(--mono);font-size:.75rem;color:var(--err);
  margin:0;padding:.5rem .9rem;border-top:1px solid var(--line);background:var(--err-bg)}
footer{border-top:1px solid var(--line);padding-top:1.5rem;color:var(--muted);font-size:.9rem}
footer p{max-width:40rem;margin:0}
@media (max-width:560px){.scores{grid-template-columns:repeat(2,1fr)}}
</style>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", action="store_true",
                    help="emit without the html/head/body skeleton, for publishing")
    a = ap.parse_args()
    os.makedirs("docs", exist_ok=True)
    path = "docs/examples.body.html" if a.artifact else "docs/examples.html"
    with open(path, "w") as f:
        f.write(build(body_only=a.artifact))
    print(f"wrote {path}  ({os.path.getsize(path):,} bytes)")
