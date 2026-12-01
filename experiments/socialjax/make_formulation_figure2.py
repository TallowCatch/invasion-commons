"""Figure 2 of the formulation note: the protocol frontier and the cost of oversight, from existing runs only.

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
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    summary = {}

    # (a) frontier
    ax = axs[0]
    prot = [("random", "B_random_k2_c1.0", "WS_central_random_k2_c1.0"),
            ("ε = 0.9", "OS_central_mixed0.9_k2_c1.0", "WS_central_mixed0.9_k2_c1.0"),
            ("ε = 0.7", "OS_central_mixed0.7_k2_c1.0", "WS_central_mixed0.7_k2_c1.0"),
            ("ε = 0.5", "OS_central_mixed0.5_k2_c1.0", "WS_central_mixed0.5_k2_c1.0"),
            ("ε = 0.3", "OS_central_mixed0.3_k2_c1.0", "WS_central_mixed0.3_k2_c1.0"),
            ("repeat offenders", "D_history_k2_c1.0", "WS_central_history_k2_c1.0"),
            ("round robin", "OS_central_roundrobin_k2_c1.0", "WS_central_roundrobin_k2_c1.0"),
            ("2 overseers, random", "DH_R2_random_k2_c1.0", "WS_R2_random_k2_c1.0"),
            ("2 overseers, shared list", "DH_R2_share_k2_c1.0", "WS_R2_share_k2_c1.0")]
    pts = []
    for name, ordinary, adversarial in prot:
        w = runs(ordinary + "_seed*")
        s = runs(adversarial + "_seed*", "orchard_alive")
        pts.append((name, s, w))
    order = sorted(range(len(pts)), key=lambda i: (pts[i][1].mean(), pts[i][2].mean()))
    for row, i in enumerate(order):
        name, sv, wv = pts[i]
        ms, sl, sh = mrange(sv)
        col = AQUA if ms > 0.95 else (ORANGE if ms > 0.05 else GREY)
        ax.barh(row, max(ms, 0.012), height=0.62, color=col, edgecolor="#fcfcfb", linewidth=2, zorder=2)
        if sh + sl > 0.01:
            ax.errorbar(ms, row, xerr=[[sl], [sh]], fmt="none", ecolor=INK2, elinewidth=1, capsize=0, zorder=3)
        ax.text(1.04, row, f"{wv.mean():.0f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(range(len(order)), [pts[i][0] for i in order], fontsize=7)
    ax.text(1.04, len(order) - 0.45, "welfare\n(hidden)", fontsize=6.5, color=INK2, va="bottom")
    ax.set_ylim(-0.6, len(order) + 0.5)
    ax.set_xlim(0, 1.22)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("worst-case safety (share of time alive, looks visible)", fontsize=8, color=INK2)
    style(ax, "(a) Protocols: safety against visible looks")
    ax.yaxis.grid(False)
    summary["a"] = [(n, s.tolist(), w.tolist()) for n, s, w in pts]

    # (b) cost in looks (perfect judge)
    ax = axs[1]
    ks = [1, 2, 4, 7]
    for c, col, mk in (("0.5", GREY, "s"), ("1.0", BLUE, "o"), ("2.0", ORANGE, "D")):
        v = [runs(f"B_random_k{k}_c{c}_seed*") for k in ks]
        m = np.array([mrange(a) for a in v])
        ax.errorbar(np.array(ks) + {"0.5": -0.12, "1.0": 0, "2.0": 0.12}[c], m[:, 0], yerr=m[:, 1:].T, fmt=mk,
                    color=col, ms=6, elinewidth=1, capsize=0, mec="#fcfcfb", mew=1, label=f"sanction level c = {c}")
        summary.setdefault("b", {})[c] = [a.tolist() for a in v]
    ax.set_xticks(ks)
    ax.set_xlabel("looks per step k (cost), N = 7", fontsize=8, color=INK2)
    ax.set_ylim(0, 580)
    ax.legend(fontsize=7, frameon=False, loc="center right")
    style(ax, "(b) Cost in looks: c, not k, sets the outcome", "apples eaten per episode")

    # (c) cost in compute: LLM judges
    ax = axs[2]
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
        summary.setdefault("c", {})[c] = [a.tolist() for a in vs]
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([3.1, 7.6, 14.7, 32.5, 72.7], ["3B", "7B", "14B", "32B", "72B"])
    ax.set_ylim(-0.08, 1.15)
    ax.set_xlabel("Qwen2.5 judge size (log scale)", fontsize=8, color=INK2)
    ax.legend(fontsize=7, frameon=False, loc="center left")
    style(ax, "(c) Cost in compute: judge size", "share of time orchard alive")

    fig.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/fig_frontier_cost.{ext}", dpi=200)
    json.dump(summary, open(f"{OUT}/fig_frontier_cost.json", "w"), indent=1)


if __name__ == "__main__":
    main()
