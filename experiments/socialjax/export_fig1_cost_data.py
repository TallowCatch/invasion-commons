"""Tidy per-run data for Figure 1 (fig1.R) and the cost figure (fig_cost.R) of the formulation note.

  .venv-socialjax/bin/python -m experiments.socialjax.export_fig1_cost_data
  Rscript paper/formulation/fig1.R && Rscript paper/formulation/fig_cost.R

One row per run: fig, panel, series, x (number or label), order (for categorical x), arm, seed, and the end-of-training
values (mean over the last 10% of PPO updates): apples eaten, share of time the orchard is alive.
Same arms as the earlier matplotlib versions (make_formulation_figure.py, make_formulation_figure2.py).
"""
from __future__ import annotations

import csv
import glob
import os

import numpy as np

PULL = "results/create_pull"
OUT = "paper/formulation/fig1_cost_data.csv"
A_H = {"3b": 0.848, "7b": 0.285, "14b": 0.088, "32b": 0.085, "72b": 0.117}  # X5 fits: miss rate on harmful cases
SIZE = {"3b": 3.1, "7b": 7.6, "14b": 14.7, "32b": 32.5, "72b": 72.7}  # parameters (billions)


def tail(x):
    n = max(1, len(x) // 10)
    return float(x[-n:].mean())


def rows(fig, panel, series, x, arm, order=0, **extra):
    out = []
    for p in sorted(glob.glob(os.path.join(PULL, arm + "_seed*", "metrics.npz"))):
        m = np.load(p)
        out.append(dict(fig=fig, panel=panel, series=series, x=x, order=order, arm=arm,
                        seed=int(p.split("_seed")[-1].split("/")[0]), apples=tail(m["apples_eaten"]),
                        alive=tail(m["orchard_alive"]), **extra))
    if not out:
        print("missing:", arm)
    return out


def main():
    r = []
    # (a) share of random looks, three adversaries
    hid = {0: "D_history", 0.3: "OS_central_mixed0.3", 0.5: "OS_central_mixed0.5", 0.7: "OS_central_mixed0.7",
           0.9: "OS_central_mixed0.9", 1.0: "B_random"}
    vis = {e: ("WS_central_history" if e == 0 else "WS_central_random" if e == 1.0 else f"WS_central_mixed{e}")
           for e in (0, 0.3, 0.5, 0.7, 0.9, 1.0)}
    ful = {e: ("FK_central_history" if e == 0 else "FK_central_random" if e == 1.0 else f"FK_central_mixed{e}")
           for e in (0, 0.5, 0.7, 0.9, 1.0)}
    for e, a in hid.items():
        r += rows("fig1", "a", "looks hidden, F = 1", e, f"{a}_k2_c1.0")
    for e, a in vis.items():
        r += rows("fig1", "a", "looks visible, F = 1", e, f"{a}_k2_c1.0")
    for e in (0, 0.3, 0.5, 0.7):
        r += rows("fig1", "a", "looks visible, F = 2", e, f"{vis[e]}_k2_c2.0")
    for e, a in ful.items():
        r += rows("fig1", "a", "know targeting, F = 1", e, f"{a}_k2_c1.0")
    for e in (0.3, 0.5, 0.7):
        r += rows("fig1", "a", "know targeting, F = 2", e, f"FK_central_mixed{e}_k2_c2.0")
    # (b) predictable looks, agents see them, three sanction sizes; reference: random looks visible
    for i, c in enumerate(("1.0", "2.0", "4.0")):
        r += rows("fig1", "b", "repeat offenders first", f"F = {int(float(c))}", f"WS_central_history_k2_c{c}", i)
    r += rows("fig1", "b", "random reference", "random", "WS_central_random_k2_c1.0", 9)
    # (c) judges: survival against rho_H = c (1 - alpha_H)
    for size, ah in A_H.items():
        arm = "coin" if size == "3b" else "table"
        for c in (1.0, 2.0):
            r += rows("fig1", "c", "Qwen2.5 judges (3B-72B)", c * (1 - ah), f"X5_qwen{size}_{arm}_k1_c{c}",
                      label=f"Qwen {size.upper()}")
    for arm, ah, lab in (("table", 0.027, "gpt-oss"), ("coin", 0.215, "coin flip"), ("inverted", 0.441, "inverted")):
        for c in (1.0, 2.0):
            r += rows("fig1", "c", "gpt-oss-20B variants", c * (1 - ah), f"E_gptoss20b_{arm}_k1_c{c}", label=lab)
    for c in ("0.5", "1.0", "2.0"):
        r += rows("fig1", "c", "perfect judge", float(c), f"B_random_k1_c{c}", label="perfect")
    # (d) Clean Up
    for i, (lab, arm) in enumerate((("No overseer", "DU_none"), ("Look at 2", "DU_central_random_w150_k2_c1.0"),
                                    ("Look at all 7", "DU_central_random_w150_k7_c1.0"),
                                    ("Stricter rule\n(look at 2)", "DS_W25_random_w50_k2_c1.0"))):
        r += rows("fig1", "d", "cleanup", lab, arm, i)
    # (e) regional overseers
    for i, (lab, arm) in enumerate((("One central\noverseer", "B_random_k2_c1.0"),
                                    ("4 regions,\nequal", "DH_R4_random_k2_c1.0"),
                                    ("4 regions,\nrounded", "DP_R4_random_k2_c1.0"),
                                    ("4 regions,\nby headcount", "DPU_R4_random_k2_c1.0"))):
        r += rows("fig1", "e", "regions", lab, arm, i)
    # (f) spread at equal rho, two training lengths
    for i, k in enumerate((1, 7)):
        lab = "Look at 1,\nsanction 7" if k == 1 else "Look at 7,\nsanction 1"
        r += rows("fig1", "f", "trained 1e8 steps", lab, f"B_random_k{k}_c1.0", i)
        r += rows("fig1", "f", "trained 3e8 steps", lab, f"BL_random_k{k}_c1.0", i)
    # cost (a): perfect judge, random looks, k at three sanction levels
    for c in ("0.5", "1.0", "2.0"):
        for k in (1, 2, 4, 7):
            r += rows("cost", "a", f"c = {c}", k, f"B_random_k{k}_c{c}")
    # cost (b): Qwen judges by size, k = 1
    for size in A_H:
        arm = "coin" if size == "3b" else "table"
        for c in ("1.0", "2.0"):
            r += rows("cost", "b", f"c = {c}", SIZE[size], f"X5_qwen{size}_{arm}_k1_c{c}", label=size.upper())
    keys = ["fig", "panel", "series", "x", "order", "label", "arm", "seed", "apples", "alive"]
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows({k: row.get(k, "") for k in keys} for row in r)
    print(f"{len(r)} runs -> {OUT}")


if __name__ == "__main__":
    main()
