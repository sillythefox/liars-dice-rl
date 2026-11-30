"""Turn results/exp_*.csv and results/training_curves.json into the charts on the website.

    python scripts/make_charts.py          # writes web/charts/*.png

Bars and points are the mean over seeds; error bars are one standard deviation
across seeds. Needs matplotlib (pip install matplotlib).
"""
import csv
import json
import os
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                  # noqa: E402
import numpy as np                               # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "web", "charts")

# The site's colours (web/style.css)
FELT, WOOD, PAPER, INK = "#2e5a44", "#8c5a2f", "#f2ead8", "#000000"
BOT_COLOURS = {"bluffer": WOOD, "honest": FELT, "caller": "#777777"}
BOTS = ["bluffer", "honest", "caller"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Georgia", "DejaVu Serif"],
    "font.size": 11,
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "legend.frameon": False,
})


def load(name):
    """setting -> {column: array over seeds}, in file order."""
    groups = OrderedDict()
    with open(os.path.join(ROOT, "results", f"exp_{name}.csv")) as f:
        for row in csv.DictReader(f):
            g = groups.setdefault(row["setting"], {})
            for k, v in row.items():
                if k != "setting" and v != "":
                    g.setdefault(k, []).append(float(v))
    return OrderedDict((s, {k: np.array(v) for k, v in cols.items()}) for s, cols in groups.items())


def ms(g, col):
    x = g[col]
    return x.mean(), (x.std(ddof=1) if len(x) > 1 else 0.0)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join("web", "charts", f"{name}.png"))


def zero_line(ax):
    ax.axhline(0, color=INK, lw=0.8)


def bot_bars(ax, data, labels):
    x = np.arange(len(labels))
    w = 0.26
    for i, b in enumerate(BOTS):
        m = [ms(data[s], f"vs_{b}")[0] for s in data]
        e = [ms(data[s], f"vs_{b}")[1] for s in data]
        ax.bar(x + (i - 1) * w, m, w, yerr=e, capsize=3, color=BOT_COLOURS[b], label=f"vs {b}",
               error_kw={"elinewidth": 1})
    ax.set_xticks(x, labels)
    ax.set_ylabel("average win per hand")
    zero_line(ax)


def bar_chart(name, title, labels=None, show_exploit=True):
    data = load(name)
    labels = labels or list(data)
    if show_exploit:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1, 1.7]})
        m = [ms(data[s], "exploitability")[0] for s in data]
        e = [ms(data[s], "exploitability")[1] for s in data]
        a1.bar(range(len(labels)), m, 0.55, yerr=e, capsize=3, color=INK, error_kw={"ecolor": WOOD})
        a1.set_xticks(range(len(labels)), labels)
        a1.set_ylabel("exploitability (lower = safer)")
        a1.set_ylim(0, 1)
        a1.set_title("How easy it is to beat")
        for i, v in enumerate(m):
            a1.text(i + 0.3, v - 0.04, f"{v:.2f}", fontsize=9)
    else:
        fig, a2 = plt.subplots(figsize=(6.5, 3.6))
    bot_bars(a2, data, labels)
    a2.set_title("Score against each bot")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    save(fig, name)


def line_chart(name, title, xlabel, xs, log=False):
    data = load(name)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for b in BOTS:
        m = [ms(data[s], f"vs_{b}")[0] for s in data]
        e = [ms(data[s], f"vs_{b}")[1] for s in data]
        ax.errorbar(xs, m, yerr=e, marker="o", capsize=3, color=BOT_COLOURS[b], label=f"vs {b}")
    if log:
        ax.set_xscale("log")
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.minorticks_off()
    ax.set_xlabel(xlabel)
    ax.set_ylabel("average win per hand")
    zero_line(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9)
    ax.set_title(title)
    fig.tight_layout()
    save(fig, name)


def q_episodes():
    data = load("q_episodes")
    xs = [int(s.replace(",", "")) for s in data]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for col, colour, label in (("exploitability", INK, "exploitability (lower = safer)"),
                               ("vs_bluffer", WOOD, "score vs the bluffer it trains on")):
        m = [ms(data[s], col)[0] for s in data]
        e = [ms(data[s], col)[1] for s in data]
        ax.errorbar(xs, m, yerr=e, marker="o", capsize=3, color=colour, label=label)
    ax.axhline(0.681, color=WOOD, ls=":", lw=1)
    ax.text(xs[0], 0.695, "best possible vs the bluffer (0.681)", fontsize=8, color=WOOD)
    ax.set_xscale("log")
    ax.set_xticks(xs, [f"{x:,}" for x in xs])
    ax.minorticks_off()
    ax.set_xlabel("training hands")
    ax.set_ylim(0.4, 0.9)
    ax.legend(fontsize=9, loc="lower right")
    ax.set_title("Q-learning vs the bluffer: more training")
    fig.tight_layout()
    save(fig, "q_episodes")


def training_curves():
    curves = json.load(open(os.path.join(ROOT, "results", "training_curves.json")))
    style = {"q_bluffer": (WOOD, "-"), "q_mixed": (FELT, "-"), "q_self": (INK, "-"),
             "pg_bluffer": (WOOD, "--"), "pg_self": (INK, "--")}
    names = {"q_bluffer": "Q-learning vs bluffer", "q_mixed": "Q-learning vs all bots",
             "q_self": "Q-learning self-play", "pg_bluffer": "REINFORCE vs bluffer",
             "pg_self": "REINFORCE self-play"}
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for k, pts in curves.items():
        c, ls = style[k]
        ax.plot([p["episodes"] for p in pts], [p["exploitability"] for p in pts], color=c, ls=ls, label=names[k])
    ax.set_xlabel("training hands")
    ax.set_ylabel("exploitability (lower = safer)")
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x/1000)}k"))
    ax.legend(fontsize=8.5, ncol=2, loc="lower left")
    ax.set_title("Exploitability during training")
    fig.tight_layout()
    save(fig, "training_curves")


def train_opponent():
    data = load("train_opponent")
    rows = list(data)
    cols = [f"vs_{b}" for b in BOTS]
    M = np.array([[ms(data[r], c)[0] for c in cols] for r in rows])
    ex = [ms(data[r], "exploitability")[0] for r in rows]
    cmap = LinearSegmentedColormap.from_list("felt", [PAPER, FELT])
    fig, ax = plt.subplots(figsize=(6.5, 3.9))
    ax.imshow(M, cmap=cmap, vmin=0, vmax=0.7, aspect="auto")
    for i in range(len(rows)):
        best = M[:, :].argmax(axis=0)
        for j in range(len(cols)):
            v = M[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=11,
                    color=PAPER if v > 0.4 else INK, fontweight="bold" if best[j] == i else "normal")
    ax.set_xticks(range(3), [f"tested vs {b}" for b in BOTS])
    ax.set_yticks(range(len(rows)), [f"trained vs {r}\n(exploitability {e:.2f})" for r, e in zip(rows, ex)], fontsize=9.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Q-learning: who you train against (bold = best in column)")
    fig.tight_layout()
    save(fig, "train_opponent")


def q_vs_pg_self():
    data = load("q_vs_pg_self")
    labels = list(data)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 3.4), gridspec_kw={"width_ratios": [1, 1]})
    for ax, col, title, colour in ((a1, "exploitability", "Exploitability (lower = safer)", INK),
                                   (a2, "opening_bluff_rate", "Opening bids that are bluffs", WOOD)):
        m = [ms(data[s], col)[0] for s in labels]
        e = [ms(data[s], col)[1] for s in labels]
        ax.bar(range(2), m, 0.5, yerr=e, capsize=4, color=colour, error_kw={"ecolor": FELT if colour == INK else INK})
        for i, v in enumerate(m):
            ax.text(i + 0.28, v, f"{v:.2f}", va="center", fontsize=9)
        ax.set_xticks(range(2), labels)
        ax.set_ylim(0, 0.7)
        ax.set_title(title)
    fig.suptitle("Self-play: Q-learning vs REINFORCE", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    save(fig, "q_vs_pg_self")


def main():
    q_episodes()
    training_curves()
    train_opponent()
    bar_chart("q_method", "Q-learning update rule (trained vs the bluffer)", ["Q-learning", "SARSA", "Monte Carlo"])
    bar_chart("q_alpha", "Q-learning learning rate alpha", ["0.01", "0.05", "0.2", "0.5"])
    bar_chart("q_epsilon", "Q-learning exploration epsilon", ["0.01", "0.1", "0.3", "0.5"])
    bar_chart("pg_baseline", "REINFORCE self-play: baseline on or off", ["with baseline", "without"])
    bar_chart("pg_lr", "REINFORCE self-play: learning rate", ["0.01", "0.1", "0.5"])
    q_vs_pg_self()
    line_chart("mcts_iterations", "MCTS: iterations per guess", "UCT iterations per guess", [25, 100, 400], log=True)
    line_chart("mcts_determinizations", "MCTS: guesses of the hidden die", "guesses per decision", [1, 4, 16], log=True)
    line_chart("mcts_c", "MCTS: exploration constant c", "c", [0.5, 1.4, 3.0])
    bar_chart("mcts_belief", "MCTS: uniform guesses vs reading the bids", ["uniform guesses", "weighted by bids"],
              show_exploit=False)


if __name__ == "__main__":
    main()
