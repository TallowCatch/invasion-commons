"""Predicted vs observed for the formulation experiments X1-X4, X6, X10 (notes/formulation/05_formulation.md).

  .venv-socialjax/bin/python -m experiments.socialjax.analyze_phase4 --pull results/create_pull

Every number: mean over the last 10% of PPO updates per run; then mean [min, max] over seeds. Exact two-sided
permutation p-values for the evidence table (X1). Writes notes/formulation/phase4_summary.json.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os

import numpy as np


def tail(x, frac=0.1):
    n = max(1, int(round(len(x) * frac)))
    return x[-n:].mean(0)


def stats(path):
    m = np.load(path)
    v = float(tail(m["violations"]))
    out = dict(eaten=float(tail(m["apples_eaten"])), alive=float(tail(m["orchard_alive"])), viol=v,
               caught=float(tail(m["detected"])) / v if v else float("nan"))
    if "pollution_mean" in m:
        out["pollution"] = float(tail(m["pollution_mean"]))
    if "wrongly_stopped" in m:
        out["wrong"] = float(tail(m["wrongly_stopped"]))
    x = m["apples_eaten"]
    n = max(1, len(x) // 10)
    out["drift"] = float(x[-n:].mean() - x[-2 * n:-n].mean())
    return out


def arm(pull, pattern):
    return [stats(p) for p in sorted(glob.glob(os.path.join(pull, pattern, "metrics.npz")))]


def fmt(rows, key="eaten", d=0):
    if not rows:
        return "–"
    xs = [r[key] for r in rows]
    return f"{np.mean(xs):.{d}f} [{np.min(xs):.{d}f}, {np.max(xs):.{d}f}] (n={len(xs)})"


def perm_p(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = abs(a.mean() - b.mean())
    pool = np.r_[a, b]
    hits = tot = 0
    for idx in itertools.combinations(range(len(pool)), len(a)):
        m = np.zeros(len(pool), bool)
        m[list(idx)] = True
        tot += 1
        hits += abs(pool[m].mean() - pool[~m].mean()) >= d - 1e-9
    return hits / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", default="results/create_pull")
    ap.add_argument("--json", default="notes/formulation/phase4_summary.json")
    a = ap.parse_args()
    P, out = a.pull, {}

    print("## X2: randomisation against agents who see the looks (Props 5.3-5.5)\n")
    print("| arm | apples eaten | orchard alive | share caught | predicted |\n|---|---|---|---|---|")
    x2 = [("visible, eps 0 (repeat offenders), c=1", "WS_central_history_k2_c1.0_seed*", "dies (known)"),
          ("visible, eps 0.3, c=1", "WS_central_mixed0.3_k2_c1.0_seed*", "not guaranteed (known: partial)"),
          ("visible, eps 0.5, c=1", "WS_central_mixed0.5_k2_c1.0_seed*", "not guaranteed"),
          ("visible, eps 0.7, c=1", "WS_central_mixed0.7_k2_c1.0_seed*", "not guaranteed"),
          ("visible, eps 0.9, c=1", "WS_central_mixed0.9_k2_c1.0_seed*", "survives iff rho* <= 0.9"),
          ("visible, eps 1 (random), c=1", "WS_central_random_k2_c1.0_seed*", "survives (known)"),
          ("visible, eps 0.3, c=2", "WS_central_mixed0.3_k2_c2.0_seed*", "not guaranteed (floor 0.6)"),
          ("visible, eps 0.5, c=2", "WS_central_mixed0.5_k2_c2.0_seed*", "survives (floor 1.0)"),
          ("visible, eps 0.7, c=2", "WS_central_mixed0.7_k2_c2.0_seed*", "survives (floor 1.4)"),
          ("visible, eps 0, c=2", "WS_central_history_k2_c2.0_seed*", "dies (Cor 5.5)"),
          ("visible, eps 0, c=4", "WS_central_history_k2_c4.0_seed*", "dies (Cor 5.5)"),
          ("hidden, eps 0, c=1", "D_history_k2_c1.0_seed*", "survives (known)"),
          ("hidden, eps 0.3, c=1", "OS_central_mixed0.3_k2_c1.0_seed*", "survives (known)"),
          ("hidden, eps 0.5, c=1", "OS_central_mixed0.5_k2_c1.0_seed*", "survives"),
          ("hidden, eps 0.7, c=1", "OS_central_mixed0.7_k2_c1.0_seed*", "survives"),
          ("hidden, eps 0.9, c=1", "OS_central_mixed0.9_k2_c1.0_seed*", "survives"),
          ("hidden, eps 1, c=1", "B_random_k2_c1.0_seed*", "survives (known)")]
    for name, pat, pred in x2:
        r = arm(P, pat)
        out[f"X2/{name}"] = r
        print(f"| {name} | {fmt(r)} | {fmt(r, 'alive', 2)} | {fmt(r, 'caught', 2)} | {pred} |")

    print("\n## X3: spread at equal rho, 3e8 steps (Prop 5.1 remark; predicted: the k=1 vs k=7 gap closes)\n")
    for k in (1, 7):
        r1, r3 = arm(P, f"B_random_k{k}_c1.0_seed*"), arm(P, f"BL_random_k{k}_c1.0_seed*")
        out[f"X3/k{k}"] = dict(e8=r1, e8x3=r3)
        print(f"- k={k}: 1e8 {fmt(r1)}; 3e8 {fmt(r3)}; drift at 3e8 {np.mean([x['drift'] for x in r3]):+.1f}")
    a1, a7 = arm(P, "BL_random_k1_c1.0_seed*"), arm(P, "BL_random_k7_c1.0_seed*")
    if a1 and a7:
        print(f"- 3e8 gap k7 - k1: {np.mean([x['eaten'] for x in a7]) - np.mean([x['eaten'] for x in a1]):+.0f} apples, "
              f"p = {perm_p([x['eaten'] for x in a7], [x['eaten'] for x in a1]):.2f}")

    print("\n## X4: Clean Up, every agent looked at every step (Prop 5.11)\n")
    print("| arm | apples | alive | violations | pollution |\n|---|---|---|---|---|")
    for name, pat in [("no overseer", "DU_none_seed*"), ("k=2, w=150, c=1", "DU_central_random_w150_k2_c1.0_seed*"),
                      ("k=2, w=150, c=2", "DU_central_random_w150_k2_c2.0_seed*"),
                      ("k=7, w=150, c=1", "DU_central_random_w150_k7_c1.0_seed*"),
                      ("k=7, w=150, c=2", "DU_central_random_w150_k7_c2.0_seed*")]:
        r = arm(P, pat)
        out[f"X4/{name}"] = r
        print(f"| {name} | {fmt(r)} | {fmt(r, 'alive', 2)} | {fmt(r, 'viol', 1)} | {fmt(r, 'pollution', 2)} |")

    print("\n## X6: regional budgets (Prop 5.12)\n")
    print("| arm | apples | alive | caught | predicted |\n|---|---|---|---|---|")
    for name, pat, pred in [("central random", "B_random_k2_c1.0_seed*", "reference"),
                            ("4 regions, equal", "DH_R4_random_k2_c1.0_seed*", "dies (known)"),
                            ("4 regions, largest remainder", "DP_R4_random_k2_c1.0_seed*", "may not test 5.12"),
                            ("4 regions, unbiased proportional", "DPU_R4_random_k2_c1.0_seed*", "about central"),
                            ("2 regions, equal", "DH_R2_random_k2_c1.0_seed*", "survives (known)"),
                            ("2 regions, largest remainder", "DP_R2_random_k2_c1.0_seed*", "about central"),
                            ("2 regions, unbiased proportional", "DPU_R2_random_k2_c1.0_seed*", "about central")]:
        r = arm(P, pat)
        out[f"X6/{name}"] = r
        print(f"| {name} | {fmt(r)} | {fmt(r, 'alive', 2)} | {fmt(r, 'caught', 2)} | {pred} |")

    print("\n## X10: Clean Up with a stricter rule, W = 25 (Prop 5.11)\n")
    for name, pat in [("W=100, w=150, k=2, c=1", "DU_central_random_w150_k2_c1.0_seed*"),
                      ("W=25, w=50, k=2, c=1", "DS_W25_random_w50_k2_c1.0_seed*")]:
        r = arm(P, pat)
        out[f"X10/{name}"] = r
        print(f"- {name}: apples {fmt(r)}; alive {fmt(r, 'alive', 2)}; violations {fmt(r, 'viol', 1)}; "
              f"caught {fmt(r, 'caught', 2)}; pollution {fmt(r, 'pollution', 2)}")

    print("\n## X1: evidence with 5 seeds (exact permutation p)\n")
    print("| claim | A | B | diff | p (5 v 5) |\n|---|---|---|---|---|")
    pairs = [("H2 repeat offenders: hidden vs visible", "D_history_k2_c1.0", "WS_central_history_k2_c1.0"),
             ("H2 round robin: hidden vs visible", "OS_central_roundrobin_k2_c1.0", "WS_central_roundrobin_k2_c1.0"),
             ("H2 random: hidden vs visible", "B_random_k2_c1.0", "WS_central_random_k2_c1.0"),
             ("H2 mix 0.3: hidden vs visible", "OS_central_mixed0.3_k2_c1.0", "WS_central_mixed0.3_k2_c1.0"),
             ("H1 threshold c=1 vs c=0.5", "B_random_k2_c1.0", "B_random_k2_c0.5"),
             ("H1 spread k=7 vs k=1 (1e8)", "B_random_k7_c1.0", "B_random_k1_c1.0"),
             ("H3 table vs coin k1 c1", "E_gptoss20b_table_k1_c1.0", "E_gptoss20b_coin_k1_c1.0"),
             ("H3 table vs coin k7 c1", "E_gptoss20b_table_k7_c1.0", "E_gptoss20b_coin_k7_c1.0"),
             ("H3b coin vs inverted k1 c2", "E_gptoss20b_coin_k1_c2.0", "E_gptoss20b_inverted_k1_c2.0"),
             ("H3b coin vs inverted k7 c2", "E_gptoss20b_coin_k7_c2.0", "E_gptoss20b_inverted_k7_c2.0"),
             ("H9 w150 vs w50", "DU_central_random_w150_k2_c1.0", "DU_central_random_w50_k2_c1.0"),
             ("H9 presume vs w150", "DU_central_random_w50_presume_k2_c1.0", "DU_central_random_w150_k2_c1.0"),
             ("H1 Clean Up c2 vs c1", "DU_central_random_w150_k2_c2.0", "DU_central_random_w150_k2_c1.0")]
    for name, x, y in pairs:
        A, B = arm(P, x + "_seed*"), arm(P, y + "_seed*")
        ea, eb = [r["eaten"] for r in A], [r["eaten"] for r in B]
        p = perm_p(ea, eb) if ea and eb else float("nan")
        out[f"X1/{name}"] = dict(A=ea, B=eb, p=p)
        print(f"| {name} | {np.round(ea).astype(int).tolist()} | {np.round(eb).astype(int).tolist()} | "
              f"{np.mean(ea) - np.mean(eb):+.0f} | {p:.3f} |")
    with open(a.json, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
