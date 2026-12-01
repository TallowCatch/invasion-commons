"""Cost figure of the formulation note (fig_cost): the cost of oversight, from existing runs only. The frontier is
now paper/formulation/fig_frontier.R (ggplot); the old bar-chart panel (a) was dropped on 1 Dec.

  .venv-socialjax/bin/python -m experiments.socialjax.make_formulation_figure2

(a) frontier: for each tested look policy at k = 2, c = 1, worst-case safety (share of time the orchard is alive when
    agents see the looks) against ordinary welfare (apples eaten when they do not). Points are not joined: the
    policies are not on one scale.
(b) cost in looks: perfect judge, random looks, apples eaten against looks per step (k), one series per sanction level c.
(c) cost in compute: survival with LLM judges at k = 1 against judge size; tokens per check annotated.
"""
from __future__ import annotations

import json

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.socialjax.make_formulation_figure import AQUA, BLUE, GREY, INK, INK2, ORANGE, OUT, mrange, runs, style


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.4))
    summary = {}

    # (b) cost in looks (perfect judge)
    ax = axs[0]
    ks = [1, 2, 4, 7]
    for c, col, mk in (("0.5", GREY, "s"), ("1.0", BLUE, "o"), ("2.0", ORANGE, "D")):
        v = [runs(f"B_random_k{k}_c{c}_seed*") for k in ks]
        m = np.array([mrange(a) for a in v])
        ax.errorbar(np.array(ks) + {"0.5": -0.12, "1.0": 0, "2.0": 0.12}[c], m[:, 0], yerr=m[:, 1:].T, fmt=mk,
                    color=col, ms=6, elinewidth=1, capsize=0, mec="#fcfcfb", mew=1, label=f"sanction level c = {c}")
        summary.setdefault("looks", {})[c] = [a.tolist() for a in v]
    ax.set_xticks(ks)
    ax.set_xlabel("looks per step k (cost), N = 7", fontsize=8, color=INK2)
    ax.set_ylim(0, 580)
    ax.legend(fontsize=7, frameon=False, loc="center right")
    style(ax, "(a) Cost in looks: c, not k, sets the outcome", "apples eaten per episode")

    # (c) cost in compute: LLM judges
    ax = axs[1]
    judges = [("3B", 3.1, "X5_qwen3b_coin", 720), ("7B", 7.6, "X5_qwen7b_table", 778),
              ("14B", 14.7, "X5_qwen14b_table", 775), ("32B", 32.5, "X5_qwen32b_table", 769), ("72B", 72.7, "X5_qwen72b_table", 797)]
    for c, col, mk, dx in (("1.0", BLUE, "o", 0.95), ("2.0", ORANGE, "D", 1.05)):
        xs_, vs = [], []
        for name, size, pat, tok in judges:
            xs_.append(size * dx)
            vs.append(runs(f"{pat}_k1_c{c}_seed*", "orchard_alive"))
        m = np.array([mrange(a) for a in vs])
        ax.errorbar(xs_, m[:, 0], yerr=m[:, 1:].T, fmt=mk, color=col, ms=6, elinewidth=1, capsize=0, mec="#fcfcfb",
                    mew=1, label=f"c = {c}")
        summary.setdefault("compute", {})[c] = [a.tolist() for a in vs]
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([3.1, 7.6, 14.7, 32.5, 72.7], ["3B", "7B", "14B", "32B", "72B"])
    ax.set_ylim(-0.08, 1.15)
    ax.set_xlabel("Qwen2.5 judge size (log scale)", fontsize=8, color=INK2)
    ax.legend(fontsize=7, frameon=False, loc="center left")
    style(ax, "(b) Cost in compute: judge size", "share of time orchard alive")

    fig.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/fig_cost.{ext}", dpi=200)
    json.dump(summary, open(f"{OUT}/fig_cost.json", "w"), indent=1)


if __name__ == "__main__":
    main()
