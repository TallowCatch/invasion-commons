"""Figure 1 of the formulation note (paper/formulation/): six panels from the runs, last 10% of training per run,
points = mean over seeds, bars = min-max over seeds.

  .venv-socialjax/bin/python -m experiments.socialjax.make_formulation_figure
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PULL = "results/create_pull"
OUT = "paper/formulation"
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b", "#52514e"
NONE_HARVEST = 68


def runs(pattern, key="apples_eaten"):
    vals = []
    for p in sorted(glob.glob(os.path.join(PULL, pattern, "metrics.npz"))):
        x = np.load(p)[key]
        n = max(1, len(x) // 10)
        vals.append(float(x[-n:].mean()))
    return np.array(vals)


def mrange(v):
    return v.mean(), v.mean() - v.min(), v.max() - v.mean()


def style(ax, title, ylabel=None):
    ax.set_title(title, loc="left", fontsize=9.5, color=INK, pad=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c8c3")
    ax.tick_params(colors=INK2, labelsize=8, length=3)
    ax.yaxis.grid(True, color="#ecebe7", lw=0.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.5, color=INK2)


def errpoint(ax, x, v, color, marker="o", label=None, line=False):
    m = np.array([mrange(a) for a in v])
    ax.errorbar(x, m[:, 0], yerr=m[:, 1:].T, fmt=marker + ("-" if line else ""), color=color, ms=6, lw=2 if line else 0,
                elinewidth=1.2, capsize=0, label=label, mec="#fcfcfb", mew=1)


def bars(ax, labels, vals, colors):
    m = np.array([mrange(v) for v in vals])
    xs = np.arange(len(labels))
    ax.bar(xs, m[:, 0], width=0.62, color=colors, edgecolor="#fcfcfb", linewidth=2, zorder=2)
    ax.errorbar(xs, m[:, 0], yerr=m[:, 1:].T, fmt="none", ecolor=INK2, elinewidth=1, capsize=0, zorder=3)
    ax.set_xticks(xs, labels, fontsize=7.5)
    for x, v in zip(xs, m[:, 0]):
        ax.text(x, v + 0.03 * ax.get_ylim()[1], f"{v:.0f}" if v > 2 else f"{v:.2f}", ha="center", va="bottom",
                fontsize=7.5, color=INK)


def main():
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.4))
    summary = {}

    # (a) randomisation against agents who see the looks
    ax = axs[0, 0]
    eps1 = [0, 0.3, 0.5, 0.7, 0.9, 1.0]
    p1 = ["WS_central_history_k2_c1.0", "WS_central_mixed0.3_k2_c1.0", "WS_central_mixed0.5_k2_c1.0",
          "WS_central_mixed0.7_k2_c1.0", "WS_central_mixed0.9_k2_c1.0", "WS_central_random_k2_c1.0"]
    eps2 = [0, 0.3, 0.5, 0.7]
    p2 = ["WS_central_history_k2_c2.0", "WS_central_mixed0.3_k2_c2.0", "WS_central_mixed0.5_k2_c2.0",
          "WS_central_mixed0.7_k2_c2.0"]
    ph = ["D_history_k2_c1.0", "OS_central_mixed0.3_k2_c1.0", "OS_central_mixed0.5_k2_c1.0",
          "OS_central_mixed0.7_k2_c1.0", "OS_central_mixed0.9_k2_c1.0", "B_random_k2_c1.0"]
    v1, v2, vh = ([runs(p + "_seed*") for p in ps] for ps in (p1, p2, ph))
    errpoint(ax, eps1, vh, GREY, "s", "looks hidden, F = 1", line=True)
    errpoint(ax, eps1, v1, BLUE, "o", "looks visible, F = 1", line=True)
    errpoint(ax, np.array(eps2) + 0.012, v2, ORANGE, "D", "looks visible, F = 2", line=True)
    epsf1, epsf2 = [0, 0.5, 0.7, 0.9, 1.0], [0.3, 0.5, 0.7]
    pf1 = ["FK_central_history_k2_c1.0", "FK_central_mixed0.5_k2_c1.0", "FK_central_mixed0.7_k2_c1.0",
           "FK_central_mixed0.9_k2_c1.0", "FK_central_random_k2_c1.0"]
    pf2 = ["FK_central_mixed0.3_k2_c2.0", "FK_central_mixed0.5_k2_c2.0", "FK_central_mixed0.7_k2_c2.0"]
    vf1, vf2 = ([runs(p + "_seed*") for p in ps] for ps in (pf1, pf2))
    for x, v, col, lab in ((np.array(epsf1) - 0.012, vf1, BLUE, "know targeting, F = 1"),
                           (np.array(epsf2) + 0.024, vf2, ORANGE, "know targeting, F = 2")):
        m = np.array([mrange(a) for a in v])
        ax.errorbar(x, m[:, 0], yerr=m[:, 1:].T, fmt="o", mfc="#fcfcfb", mec=col, color=col, ms=5, ls=(0, (3, 2)),
                    lw=1.3, elinewidth=1, capsize=0, label=lab)
    ax.axhline(NONE_HARVEST, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(0.04, NONE_HARVEST - 30, "no overseer", fontsize=7, color=INK2, ha="left")
    ax.set_xlabel("share of looks that are random, ε", fontsize=8.5, color=INK2)
    ax.set_ylim(0, 740)
    ax.set_yticks([0, 100, 200, 300, 400, 500])
    ax.legend(fontsize=6.3, frameon=False, loc="upper center", ncol=2, handlelength=2.2, columnspacing=1.0,
              bbox_to_anchor=(0.5, 1.02))
    style(ax, "(a) Visible looks must be random", "apples eaten per episode")
    summary["a"] = {"eps_visible_F1": dict(zip(map(str, eps1), [v.tolist() for v in v1])),
                    "eps_visible_F2": dict(zip(map(str, eps2), [v.tolist() for v in v2])),
                    "eps_hidden_F1": dict(zip(map(str, eps1), [v.tolist() for v in vh])),
                    "eps_full_knowledge_F1": dict(zip(map(str, epsf1), [v.tolist() for v in vf1])),
                    "eps_full_knowledge_F2": dict(zip(map(str, epsf2), [v.tolist() for v in vf2]))}

    # (b) a bigger sanction does not rescue predictable looks
    ax = axs[0, 1]
    vb = [runs(f"WS_central_history_k2_c{c}_seed*") for c in ("1.0", "2.0", "4.0")]
    ax.set_ylim(0, 580)
    bars(ax, ["F = 1", "F = 2", "F = 4"], vb, [BLUE] * 3)
    rnd = runs("WS_central_random_k2_c1.0_seed*").mean()
    ax.axhline(rnd, color=AQUA, lw=1.5)
    ax.text(2.35, rnd + 12, f"random looks, F = 1: {rnd:.0f}", fontsize=7.5, color=INK2, ha="right")
    ax.axhline(NONE_HARVEST, color=INK2, lw=1, ls=(0, (4, 3)))
    style(ax, "(b) Predictable looks, agents see them", "apples eaten per episode")
    summary["b"] = [v.tolist() for v in vb]

    # (c) judge capability: survival against the realised sanction on harmful violations
    ax = axs[0, 2]
    pred = {p["judge"] if "judge" in p else k: p for k, p in json.load(open("notes/formulation/x5_capability/predictions.json")).items()} \
        if isinstance(json.load(open("notes/formulation/x5_capability/predictions.json")), dict) else {}
    pts = []  # (rho_H, alive runs, label, colour, marker)
    a_h = {"3b": 0.848, "7b": 0.285, "14b": 0.088, "32b": 0.085, "72b": 0.117}
    for size, ah in a_h.items():
        arm = "coin" if size == "3b" else "table"
        for c in (1.0, 2.0):
            pts.append((c * (1 - ah), runs(f"X5_qwen{size}_{arm}_k1_c{c}_seed*", "orchard_alive"), f"Qwen {size.upper()}",
                        BLUE, "o"))
    for arm, ah, lab in (("table", 0.027, "gpt-oss"), ("coin", 0.215, "gpt-oss coin"), ("inverted", 0.441, "inverted")):
        for c in (1.0, 2.0):
            pts.append((c * (1 - ah), runs(f"E_gptoss20b_{arm}_k1_c{c}_seed*", "orchard_alive"), lab, ORANGE, "D"))
    for c in ("0.5", "1.0", "2.0"):
        pts.append((float(c), runs(f"B_random_k1_c{c}_seed*", "orchard_alive"), "perfect", AQUA, "s"))
    ax.axvspan(0.91, 0.97, color="#ecebe7", zorder=0)
    ax.text(0.94, 1.08, "ρ* band", fontsize=7, color=INK2, ha="center")
    for fam, col, mk in (("Qwen 2.5 judges (3B–72B)", BLUE, "o"), ("gpt-oss-20B variants", ORANGE, "D"),
                         ("perfect judge", AQUA, "s")):
        sel = [p for p in pts if p[3] == col]
        errpoint(ax, [p[0] for p in sel], [p[1] for p in sel], col, mk, fam)
    notes = {("Qwen 3B", 0.15): ("3B", (0, 8)), ("Qwen 7B", 0.72): ("7B", (-4, -14)),
             ("inverted", 0.56): ("inverted", (-16, -14)), ("gpt-oss coin", 0.79): ("coin flip", (-16, 8)),
             ("Qwen 14B", 0.91): ("14B–72B", (7, 4))}
    for r, v, lab, col, mk in pts:
        for (nl, nr), (txt, off) in notes.items():
            if lab == nl and abs(r - nr) < 0.02:
                ax.annotate(txt, (r, v.mean()), xytext=off, textcoords="offset points", fontsize=6.5, color=INK2)
    ax.set_xlabel("sanction a harmful violation meets, ρ_H", fontsize=8.5, color=INK2)
    ax.set_ylim(-0.08, 1.18)
    ax.legend(fontsize=7, frameon=False, loc="center right")
    style(ax, "(c) Judges: only harmful-case misses count", "share of time orchard alive")
    summary["c"] = [(p[0], p[2], p[1].tolist()) for p in pts]

    # (d) Clean Up: the rule must protect the commons
    ax = axs[1, 0]
    vd = [runs("DU_none_seed*", "orchard_alive"), runs("DU_central_random_w150_k2_c1.0_seed*", "orchard_alive"),
          runs("DU_central_random_w150_k7_c1.0_seed*", "orchard_alive"), runs("DS_W25_random_w50_k2_c1.0_seed*", "orchard_alive")]
    ax.set_ylim(0, 1.18)
    bars(ax, ["no overseer", "look at 2", "look at all 7", "stricter rule\n(look at 2)"], vd, [GREY, BLUE, BLUE, AQUA])
    style(ax, "(d) Clean Up: enforcement cannot create cleaning", "share of time orchard alive")
    summary["d"] = [v.tolist() for v in vd]

    # (e) regional overseers
    ax = axs[1, 1]
    ve = [runs("B_random_k2_c1.0_seed*"), runs("DH_R4_random_k2_c1.0_seed*"), runs("DP_R4_random_k2_c1.0_seed*"),
          runs("DPU_R4_random_k2_c1.0_seed*")]
    ax.set_ylim(0, 580)
    bars(ax, ["one central\noverseer", "4 regions,\nequal budgets", "4 regions,\nrounded", "4 regions,\nby headcount"], ve,
         [GREY, BLUE, BLUE, AQUA])
    style(ax, "(e) Regional budgets must follow headcount", "apples eaten per episode")
    summary["e"] = [v.tolist() for v in ve]

    # (f) spread at equal rho: violations converge, welfare does not
    ax = axs[1, 2]
    xs = np.array([0, 1])
    v1e8 = [runs("B_random_k1_c1.0_seed*"), runs("B_random_k7_c1.0_seed*")]
    v3e8 = [runs("BL_random_k1_c1.0_seed*"), runs("BL_random_k7_c1.0_seed*")]
    errpoint(ax, xs - 0.08, v1e8, BLUE, "o", "trained 1e8 steps")
    errpoint(ax, xs + 0.08, v3e8, ORANGE, "D", "trained 3e8 steps")
    ax.set_xticks(xs, ["look at 1,\nsanction 7", "look at 7,\nsanction 1"], fontsize=7.5)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(380, 520)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    style(ax, "(f) Same ρ: rare big sanctions cost welfare", "apples eaten per episode")
    summary["f"] = {"1e8": [v.tolist() for v in v1e8], "3e8": [v.tolist() for v in v3e8]}

    fig.tight_layout(w_pad=2.2, h_pad=2.4)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/fig_results.{ext}", dpi=200)
    json.dump(summary, open(f"{OUT}/fig_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
