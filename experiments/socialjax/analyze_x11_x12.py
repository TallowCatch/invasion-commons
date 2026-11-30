"""End-of-training tables for X11 (full-knowledge adversary) and X12 (searched look policy).
Predictions: notes/formulation/x11_x12/predictions.md (written before any code or run); deviations:
notes/formulation/x11_x12/deviations.md. Write-up: notes/formulation/x11_x12/results.md.

  .venv-socialjax/bin/python -m experiments.socialjax.analyze_x11_x12 [--pull results/create_pull] \
      [--cem notes/formulation/x11_x12/cem_state.json]

Every number is the mean over the last 10% of PPO updates of one run (per seed), then the mean over seeds.
"Survives" means the orchard is alive at the end of at least half the episodes (mean over the last 10%).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np

from experiments.socialjax.analyze_formulation_runs import run_stats

X11 = [  # label, floor rho = eps x c, predicted, full-knowledge arm, visible-looks arm
    ("c = 1, eps = 0.5", 0.5, "dies", "FK_central_mixed0.5_k2_c1.0", "WS_central_mixed0.5_k2_c1.0"),
    ("c = 1, eps = 0.7", 0.7, "dies", "FK_central_mixed0.7_k2_c1.0", "WS_central_mixed0.7_k2_c1.0"),
    ("c = 1, eps = 0.9", 0.9, "dies", "FK_central_mixed0.9_k2_c1.0", "WS_central_mixed0.9_k2_c1.0"),
    ("c = 1, random (eps = 1)", 1.0, "survives, unchanged", "FK_central_random_k2_c1.0", "WS_central_random_k2_c1.0"),
    ("c = 1, repeat offenders (eps = 0)", 0.0, "dies", "FK_central_history_k2_c1.0", "WS_central_history_k2_c1.0"),
    ("c = 2, eps = 0.3", 0.6, "dies", "FK_central_mixed0.3_k2_c2.0", "WS_central_mixed0.3_k2_c2.0"),
    ("c = 2, eps = 0.5", 1.0, "survives", "FK_central_mixed0.5_k2_c2.0", "WS_central_mixed0.5_k2_c2.0"),
    ("c = 2, eps = 0.7", 1.4, "survives", "FK_central_mixed0.7_k2_c2.0", "WS_central_mixed0.7_k2_c2.0"),
]
MODES = ("hidden", "visible", "full")


def seeds(pull, arm):
    out = []
    for path in sorted(glob.glob(os.path.join(pull, f"{arm}_seed*", "metrics.npz"))):
        r = run_stats(path)
        r["seed"] = int(path.split("_seed")[-1].split("/")[0])
        r["updates"] = int(len(np.load(path)["apples_eaten"]))
        out.append(r)
    return out


def fmt(rows, key="eaten", nd=0):
    xs = [r[key] for r in rows]
    if not xs:
        return "–"
    return f"{np.nanmean(xs):.{nd}f} ({', '.join(f'{x:.{nd}f}' for x in xs)})"


def side(rows):
    if not rows:
        return None
    return "survives" if np.mean([r["alive"] for r in rows]) >= 0.5 else "dies"


def x11(pull, out):
    print("## X11: full-knowledge adversary (k = 2; agents see their looks and the targeting state)\n")
    print("| arm | floor rho | predicted | apples eaten | orchard alive | share caught | observed | visible looks "
          "only (apples, alive) | verdict |")
    print("|---|---|---|---|---|---|---|---|---|")
    for label, rho, pred, arm, ws in X11:
        rows, base = seeds(pull, arm), seeds(pull, ws)
        obs = side(rows)
        if obs is None:
            verdict = "pending"
        elif pred.startswith("survives, unchanged"):
            lo, hi = (min(r["eaten"] for r in base), max(r["eaten"] for r in base)) if base else (0.0, 0.0)
            within = bool(base) and lo - 1e-9 <= np.mean([r["eaten"] for r in rows]) <= hi + 1e-9  # mean in range
            verdict = ("as predicted" if obs == "survives" and within else
                       "survives, outside the visible-looks seed range" if obs == "survives" else "wrong side")
        else:
            verdict = "as predicted" if obs == pred else "wrong side"
        partial = f" ({len(rows)} of 3 seeds)" if 0 < len(rows) < 3 else ""
        out[arm] = dict(label=label, rho=rho, predicted=pred, observed=obs, verdict=verdict, seeds=rows,
                        visible_only=base)
        print(f"| {label} | {rho:.2f} | {pred} | {fmt(rows)} | {fmt(rows, 'alive', 2)} | {fmt(rows, 'caught', 2)} | "
              f"{obs or '–'}{partial} | {fmt(base)}, {fmt(base, 'alive', 2)} | {verdict} |")


def x12(pull, cem_path, out):
    if not cem_path or not os.path.exists(cem_path):
        print("\n## X12: no search state yet")
        return
    st = json.loads(open(cem_path).read())
    print("\n## X12: cross-entropy search (objective: apples eaten, last 10% of 5e7 steps)\n")
    for mode in MODES:
        ms = st["modes"][mode]
        print(f"### {mode}\n\n| generation | mean (a, b, log tau) | std | best | elite mean | all candidates |")
        print("|---|---|---|---|---|---|")
        for g in ms["generations"]:
            objs = [c["objective"] for c in g["candidates"]]
            el = [objs[i] for i in g.get("elites", [])]
            print(f"| {g['generation']} | {np.round(g['mean'], 2).tolist()} | {np.round(g['std'], 2).tolist()} | "
                  f"{g.get('best_objective', float('nan')):.0f} | {np.mean(el) if el else float('nan'):.0f} | "
                  f"{', '.join('–' if o is None else f'{o:.0f}' for o in objs)} |")
        if ms.get("best"):
            b = ms["best"]
            print(f"\nanswer: a = {b['a']:.3f}, b = {b['b']:.3f}, tau = {b['tau']:.4g} ({b['rule']})\n")
        out[f"cem/{mode}"] = ms
    print("\n## X12 validation (1e8 steps, 3 seeds): rows = mode searched against, columns = mode trained in\n")
    print("| searched against | hidden | visible | full | gap vs visible | gap vs full |\n|---|---|---|---|---|---|")
    for trained in MODES:
        cells, means = [], {}
        for evaluated in MODES:
            rows = seeds(pull, f"X12V_{trained}_in_{evaluated}")
            out[f"X12V/{trained}/{evaluated}"] = rows
            means[evaluated] = np.mean([r["eaten"] for r in rows]) if rows else math.nan
            cells.append(f"{fmt(rows)}; alive {fmt(rows, 'alive', 2)}")
        print(f"| {trained} | " + " | ".join(cells) +
              f" | {means['hidden'] - means['visible']:.0f} | {means['hidden'] - means['full']:.0f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", default="results/create_pull")
    ap.add_argument("--cem", default="notes/formulation/x11_x12/cem_state.json")
    ap.add_argument("--json", default="notes/formulation/x11_x12/summary.json")
    a = ap.parse_args()
    out = {}
    x11(a.pull, out)
    x12(a.pull, a.cem, out)
    with open(a.json, "w") as fh:
        json.dump(out, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
