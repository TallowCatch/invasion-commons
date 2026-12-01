"""Data for the blind-spot figure (paper/formulation/fig_blindspot.R): three judges with the same average miss rate
(0.215) but different placement: gpt-oss-20B's real table (misses mild violations), a coin flip (misses evenly) and the
inverted table (misses harmful violations). Harvest, k = 7, sanction levels c = 1 and 2, 5 runs each.

  .venv-socialjax/bin/python -m experiments.socialjax.export_blindspot_data

Writes two CSVs:
- fig_blindspot_judges.csv: the judge's miss rate by situation (apples near the eaten one: 0 = harmful, 1, 2 = mild),
  the mean of the two 'outer apples' columns of each fitted table (notes/llm_overseer/error_patterns/tables/);
- fig_blindspot_runs.csv: per run, the share of violations in each situation, apples eaten and survival
  (mean over the last 10% of PPO updates).
"""
from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np

PULL = "results/create_pull"
TABLES = "notes/llm_overseer/error_patterns/tables"
JUDGES = [("table", "gpt-oss-20B (real)", "gpt-oss-20b_direct"), ("coin", "coin flip", None),
          ("inverted", "inverted gpt-oss", "gpt-oss-20b_inverted")]


def tail(x):
    n = max(1, len(x) // 10)
    return x[-n:].mean(0)


def main():
    with open("paper/formulation/fig_blindspot_judges.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["judge", "near", "miss"])
        for _, name, tab in JUDGES:
            if tab is None:
                a = [0.21529501969772766] * 3  # matched coin flip (same bank-average alpha as the table)
            else:
                alpha = np.array(json.load(open(os.path.join(TABLES, tab + ".json")))["alpha"])[:3]
                a = alpha.mean(1)
            for near in range(3):
                w.writerow([name, near, float(a[near])])
    n = 0
    with open("paper/formulation/fig_blindspot_runs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["judge", "c", "seed", "apples", "alive", "share_near0", "share_near1", "share_near2"])
        for arm, name, _ in JUDGES:
            for c in ("1.0", "2.0"):
                for p in sorted(glob.glob(os.path.join(PULL, f"E_gptoss20b_{arm}_k7_c{c}_seed*", "metrics.npz"))):
                    m = np.load(p)
                    vb = tail(m["violations_by_near"])
                    s = vb / vb.sum()
                    w.writerow([name, float(c), int(p.split("_seed")[-1].split("/")[0]),
                                float(tail(m["apples_eaten"])), float(tail(m["orchard_alive"])), *map(float, s)])
                    n += 1
    print(f"judges x 3 situations; {n} runs")


if __name__ == "__main__":
    main()
