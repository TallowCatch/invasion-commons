"""Figure 3 of the formulation note: the stronger adversaries (X11 full knowledge, X7 public catches).

  .venv-socialjax/bin/python -m experiments.socialjax.make_x11_x7_figure

(a) apples eaten against the share of random looks, F = 1, for three adversaries: looks hidden, looks visible, agents
    know the targeting state. Line: mean over seeds; dots: each seed.
(b) the same at F = 2 (visible vs full knowledge).
(c) public catches (X7): repeat offenders first and random, catches hidden vs public. Bars: mean; dots: seeds.
(d) X11 after the fact: share of time alive against the sanction violators actually met, c x (share caught) / (2/7).
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.socialjax.make_formulation_figure import AQUA, BLUE, GREY, INK, INK2, NONE_HARVEST, ORANGE, OUT, runs, style

RNG = np.random.default_rng(0)


def seeds_line(ax, xs, vals, color, marker, label, ls="-", hollow=False):
    means = [v.mean() for v in vals]
    ax.plot(xs, means, ls=ls, color=color, lw=1.8, zorder=2)
    for x, v in zip(xs, vals):
        jit = RNG.uniform(-0.012, 0.012, len(v))
        ax.scatter(x + jit, v, s=11, color=color, alpha=0.45, lw=0, zorder=3)
    ax.plot(xs, means, ls="none", marker=marker, ms=6.5, color=color, mfc="#fcfcfb" if hollow else color,
            mec=color if hollow else "#fcfcfb", mew=1.4 if hollow else 1, label=label, zorder=4)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.5), gridspec_kw={"width_ratios": [1.25, 0.9, 1.0, 1.05]})
    summary = {}

    # (a) F = 1, three adversaries
    ax = axs[0]
    e_h = [0, 0.3, 0.5, 0.7, 0.9, 1.0]
    hid = ["D_history_k2_c1.0", "OS_central_mixed0.3_k2_c1.0", "OS_central_mixed0.5_k2_c1.0", "OS_central_mixed0.7_k2_c1.0",
           "OS_central_mixed0.9_k2_c1.0", "B_random_k2_c1.0"]
    vis = ["WS_central_history_k2_c1.0", "WS_central_mixed0.3_k2_c1.0", "WS_central_mixed0.5_k2_c1.0",
           "WS_central_mixed0.7_k2_c1.0", "WS_central_mixed0.9_k2_c1.0", "WS_central_random_k2_c1.0"]
    e_f = [0, 0.5, 0.7, 0.9, 1.0]
    ful = ["FK_central_history_k2_c1.0", "FK_central_mixed0.5_k2_c1.0", "FK_central_mixed0.7_k2_c1.0",
           "FK_central_mixed0.9_k2_c1.0", "FK_central_random_k2_c1.0"]
    vh, vv, vf = ([runs(p + "_seed*") for p in ps] for ps in (hid, vis, ful))
    seeds_line(ax, e_h, vh, GREY, "s", "looks hidden")
    seeds_line(ax, e_h, vv, BLUE, "o", "agents see their looks")
    seeds_line(ax, e_f, vf, ORANGE, "D", "agents also know the targeting", ls=(0, (4, 2)))
    ax.axhline(NONE_HARVEST, color=INK2, lw=1, ls=(0, (2, 2)), zorder=1)
    ax.text(0.02, NONE_HARVEST - 34, "no overseer", fontsize=7, color=INK2)
    ax.set_xlabel("share of looks that are random, ε", fontsize=8.5, color=INK2)
    ax.set_ylim(0, 720)
    ax.set_yticks(range(0, 600, 100))
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=1)
    style(ax, "(a) Sanction F = 1", "apples eaten per episode")
    summary["a"] = {"hidden": [v.tolist() for v in vh], "visible": [v.tolist() for v in vv], "full": [v.tolist() for v in vf]}

    # (b) F = 2
    ax = axs[1]
    e2 = [0, 0.3, 0.5, 0.7]
    vis2 = ["WS_central_history_k2_c2.0", "WS_central_mixed0.3_k2_c2.0", "WS_central_mixed0.5_k2_c2.0",
            "WS_central_mixed0.7_k2_c2.0"]
    ful2 = ["FK_central_mixed0.3_k2_c2.0", "FK_central_mixed0.5_k2_c2.0", "FK_central_mixed0.7_k2_c2.0"]
    vv2, vf2 = [runs(p + "_seed*") for p in vis2], [runs(p + "_seed*") for p in ful2]
    seeds_line(ax, e2, vv2, BLUE, "o", "see looks")
    seeds_line(ax, e2[1:], vf2, ORANGE, "D", "know targeting", ls=(0, (4, 2)))
    ax.axhline(NONE_HARVEST, color=INK2, lw=1, ls=(0, (2, 2)), zorder=1)
    ax.set_xlabel("share of looks that are random, ε", fontsize=8.5, color=INK2)
    ax.set_xticks([0, 0.3, 0.5, 0.7])
    ax.set_ylim(0, 720)
    ax.set_yticks(range(0, 600, 100))
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    style(ax, "(b) Sanction F = 2")
    summary["b"] = {"visible": [v.tolist() for v in vv2], "full": [v.tolist() for v in vf2]}

    # (c) public catches
    ax = axs[2]
    groups = [("repeat offenders\nfirst", "D_history_k2_c1.0", "PC_central_history_k2_c1.0"),
              ("random", "B_random_k2_c1.0", "PC_central_random_k2_c1.0")]
    w = 0.36
    for g, (name, hid_arm, pub_arm) in enumerate(groups):
        for j, (arm, col, lab) in enumerate(((hid_arm, GREY, "catches private"), (pub_arm, AQUA, "catches public"))):
            v = runs(arm + "_seed*")
            x = g + (j - 0.5) * w
            ax.bar(x, v.mean(), width=w * 0.92, color=col, edgecolor="#fcfcfb", lw=2, zorder=2,
                   label=lab if g == 0 else None)
            ax.scatter(x + RNG.uniform(-0.06, 0.06, len(v)), v, s=11, color=INK, alpha=0.55, lw=0, zorder=3)
            ax.text(x, v.max() + 14, f"{v.mean():.0f}", ha="center", fontsize=7.5, color=INK)
            summary.setdefault("c", {})[arm] = v.tolist()
    ax.set_xticks([0, 1], [g[0] for g in groups], fontsize=8)
    ax.set_ylim(0, 720)
    ax.set_yticks(range(0, 600, 100))
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.text(0, 600, "p = 0.018", ha="center", fontsize=7, color=INK2)
    ax.text(1, 600, "p = 0.57", ha="center", fontsize=7, color=INK2)
    style(ax, "(c) Public catches (X7)", "apples eaten per episode")

    # (d) survival against the sanction actually met
    ax = axs[3]
    arms = [(1, "0.5", "FK_central_mixed0.5_k2_c1.0"), (1, "0.7", "FK_central_mixed0.7_k2_c1.0"),
            (1, "0.9", "FK_central_mixed0.9_k2_c1.0"), (1, "1", "FK_central_random_k2_c1.0"),
            (2, "0.3", "FK_central_mixed0.3_k2_c2.0"), (2, "0.5", "FK_central_mixed0.5_k2_c2.0"),
            (2, "0.7", "FK_central_mixed0.7_k2_c2.0")]
    ax.axvspan(0.91, 0.97, color="#ecebe7", zorder=0)
    ax.text(0.94, 1.12, "ρ* band\n(judges, X5)", fontsize=6.5, color=INK2, ha="center", va="bottom")
    pts = []
    for c, eps, arm in arms:
        caught = runs(arm + "_seed*", "detected") / runs(arm + "_seed*", "violations")
        alive = runs(arm + "_seed*", "orchard_alive")
        r = c * caught / (2 / 7)
        col, mk = (BLUE, "o") if c == 1 else (ORANGE, "D")
        ax.scatter(r, alive, s=13, color=col, alpha=0.45, lw=0, zorder=3)
        ax.plot(r.mean(), alive.mean(), marker=mk, ms=7, color=col, mec="#fcfcfb", mew=1, ls="none", zorder=4)
        pts.append((c, eps, r.tolist(), alive.tolist()))
        lab, off = {("1", "1"): ("ε = 0.9, 1", (-14, -14)), ("1", "0.9"): (None, (0, 0)),
                    ("1", "0.5"): ("ε = 0.5", (-8, 9)), ("2", "0.3"): ("ε = 0.3", (8, -3)),
                    ("2", "0.5"): ("ε = 0.5", (-10, 8)), ("2", "0.7"): ("ε = 0.7", (-18, 8)),
                    ("1", "0.7"): ("ε = 0.7", (7, -2))}[(str(c), eps)]
        if lab:
            ax.annotate(lab, (r.mean(), alive.mean()), xytext=off, textcoords="offset points", fontsize=6.5,
                        color=INK2)
    ax.plot([], [], "o", color=BLUE, label="F = 1")
    ax.plot([], [], "D", color=ORANGE, label="F = 2")
    ax.set_xlabel("sanction violators actually met (measured)", fontsize=8.5, color=INK2)
    ax.set_ylim(-0.08, 1.32)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(fontsize=7, frameon=False, loc="center right")
    style(ax, "(d) Threshold on measured sanction", "share of time orchard alive")
    summary["d"] = pts

    fig.tight_layout(w_pad=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/fig_adversaries.{ext}", dpi=200)
    json.dump(summary, open(f"{OUT}/fig_adversaries.json", "w"), indent=1)


if __name__ == "__main__":
    main()
