"""Two charts for the README, generated from the result files.

    python notebooks/06_make_charts.py     -> docs/*.svg (light and dark)

Chart 1 is the trade-off: accuracy against cost per thousand queries.
Chart 2 is where a 1.5B competes and where it doesn't, by query shape.

Both are emitted twice, once per theme, because GitHub shows one or the
other depending on the reader's setting (see the <picture> block in the
README). The dark versions are stepped for the dark surface rather than
being an automatic inversion of the light ones.

Colours come from a validated categorical palette - all four slots pass
the lightness band, chroma floor, colour-vision separation and
normal-vision floors in both modes. On the light surface three of them
sit below 3:1 against white, so every bar carries a visible value
label; identity is never left to colour alone.
"""

import json
import os
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = "results"

THEME = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666",
                  grid="#e7e7e7", axis="#c2c2c2",
                  series=["#257de0", "#f47230", "#00b894", "#f2a600"],
                  accent="#257de0", muted="#9c9c9c"),
    "dark":  dict(surface="#191919", ink="#efefef", ink2="#9c9c9c",
                  grid="#303030", axis="#474747",
                  series=["#338ced", "#e76624", "#00a888", "#d28e05"],
                  accent="#338ced", muted="#666666"),
}

FILES = {
    "base":   "qwen15b_base_L1.jsonl",
    "lora":   "qwen15b_r16all_e2_L1.jsonl",
    "retry":  "qwen15b_r16all_e2_L1_retry.jsonl",
    "haiku":  "claude_haiku_5_5_L1.jsonl",
    "sonnet": "claude_sonnet_5_5_L1.jsonl",
    "opus":   "claude_opus_5_5_L1.jsonl",
}
COST = {"haiku": 0.10, "sonnet": 2.06, "opus": 4.14}


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return [json.loads(l) for l in f if l.strip()]


def acc(rows):
    return sum(1 for r in rows if r["outcome"] == "correct") / len(rows) * 100


def kind(gold):
    g = (gold or "").lower()
    if "select" in g[g.find("select") + 6:]:
        return "nested"
    n = len(re.findall(r"\bjoin\b", g))
    return "single\ntable" if n == 0 else ("one\njoin" if n == 1 else "multi\njoin")


def style(ax, t):
    ax.set_facecolor(t["surface"])
    ax.figure.set_facecolor(t["surface"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["axis"])
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=t["ink2"], labelsize=9, length=0)
    ax.grid(axis="y", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def chart_tradeoff(data, mode):
    t = THEME[mode]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=100)
    style(ax, t)

    base, retry = acc(data["base"]), acc(data["retry"])

    # The local model is one entity at x=0, not three points stacked on
    # the axis: an arrow from where it started to where it ended.
    ax.annotate("", xy=(0, retry), xytext=(0, base),
                arrowprops=dict(arrowstyle="-|>", color=t["accent"],
                                linewidth=2.4, shrinkA=0, shrinkB=0))
    ax.plot([0], [base], "o", ms=7, color=t["accent"], alpha=0.45,
            markeredgecolor=t["surface"], markeredgewidth=1.5, zorder=3)
    ax.plot([0], [retry], "o", ms=10, color=t["accent"],
            markeredgecolor=t["surface"], markeredgewidth=1.5, zorder=3)
    ax.text(0.13, base - 0.4, f"Qwen2.5-Coder 1.5B, untouched   {base:.1f}%",
            color=t["ink2"], fontsize=9, va="center")
    ax.text(0.13, retry + 1.6, f"+ LoRA + retry   {retry:.1f}%",
            color=t["ink"], fontsize=10, va="center", fontweight="bold")
    ax.text(0.13, retry - 1.2, "two GPU hours, 74 MB, runs on a laptop",
            color=t["ink2"], fontsize=8.5, va="center")

    for i, (key, label) in enumerate([("haiku", "Claude Haiku 5.5"),
                                      ("sonnet", "Claude Sonnet 5.5"),
                                      ("opus", "Claude Opus 5.5")]):
        x, y = COST[key], acc(data[key])
        ax.plot([x], [y], "o", ms=10, color=t["series"][i + 1],
                markeredgecolor=t["surface"], markeredgewidth=1.5, zorder=3)
        ax.text(x + 0.11, y + 1.4, f"{label}   {y:.1f}%",
                color=t["ink"], fontsize=10, va="center")

    ax.set_xlim(-0.22, 5.35)
    ax.set_ylim(50, 99)
    ax.set_xlabel("cost per 1,000 queries (USD)", color=t["ink2"], fontsize=9.5,
                  labelpad=9)
    ax.set_ylabel("execution accuracy", color=t["ink2"], fontsize=9.5, labelpad=9)
    ax.set_yticks([50, 60, 70, 80, 90])
    ax.set_yticklabels([f"{v}%" for v in (50, 60, 70, 80, 90)])
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["free", "$1", "$2", "$3", "$4", "$5"])
    # Title and subtitle both anchored to the axes, not the figure -
    # figure coordinates shift under bbox_inches="tight" and the two
    # end up on top of each other.
    ax.set_title("A fine-tuned 1.5B against three frontier models",
                 color=t["ink"], fontsize=12.5, fontweight="bold",
                 loc="left", pad=32)
    ax.text(0, 1.045, "Spider dev, 1,034 questions, same prompt and same scorer",
            transform=ax.transAxes, color=t["ink2"], fontsize=9, va="bottom")
    fig.tight_layout()
    return fig


def chart_complexity(data, mode):
    t = THEME[mode]
    buckets = defaultdict(lambda: defaultdict(list))
    base = data["base"]
    keys = [("lora", "this 1.5B + LoRA"), ("haiku", "Haiku 5.5"),
            ("sonnet", "Sonnet 5.5"), ("opus", "Opus 5.5")]
    for i, b in enumerate(base):
        k = kind(b["gold_sql"])
        for key, _ in keys:
            buckets[k][key].append(data[key][i])

    order = ["single\ntable", "one\njoin", "multi\njoin", "nested"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=100)
    style(ax, t)

    w, n = 0.2, len(keys)
    for j, (key, label) in enumerate(keys):
        xs = [i + (j - (n - 1) / 2) * w for i in range(len(order))]
        ys = [acc(buckets[k][key]) for k in order]
        ax.bar(xs, ys, width=w * 0.88, label=label, color=t["series"][j],
               edgecolor=t["surface"], linewidth=1.2, zorder=2)
        # The light palette sits under 3:1 on white, so every bar is
        # labelled - colour never carries the value on its own.
        for x, y in zip(xs, ys):
            ax.text(x, y + 1.6, f"{y:.0f}", ha="center", color=t["ink2"],
                    fontsize=8, zorder=4)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([o.replace("\n", " ") + f"\nn={len(buckets[o]['lora'])}"
                        for o in order], color=t["ink2"], fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("execution accuracy", color=t["ink2"], fontsize=9.5, labelpad=9)
    ax.set_title("Where a 1.5B competes, and where it doesn't",
                 color=t["ink"], fontsize=12.5, fontweight="bold",
                 loc="left", pad=32)
    ax.text(0, 1.045,
            "It beats Haiku on single joins. On three tables it scores half what Haiku does.",
            transform=ax.transAxes, color=t["ink2"], fontsize=9, va="bottom")
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=4,
                    frameon=False, fontsize=9)
    for text in leg.get_texts():
        text.set_color(t["ink2"])
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    data = {k: load(v) for k, v in FILES.items()}
    os.makedirs("docs", exist_ok=True)
    for mode in ("light", "dark"):
        for name, fn in [("tradeoff", chart_tradeoff), ("complexity", chart_complexity)]:
            fig = fn(data, mode)
            path = f"docs/{name}-{mode}.svg"
            fig.savefig(path, format="svg", facecolor=THEME[mode]["surface"],
                        bbox_inches="tight", pad_inches=0.25)
            plt.close(fig)
            print(f"wrote {path}  ({os.path.getsize(path):,} bytes)")
