"""Tidy per-seed data for the adversaries figure (X11 full knowledge, X7 public catches), for plotting in R.

  .venv-socialjax/bin/python -m experiments.socialjax.export_adversaries_data
  Rscript paper/formulation/fig_adversaries.R

One row per run: panel, arm, mode, F, eps, policy, seed, apples (last 10% of training), alive, caught (share of
violations sanctioned), rho_eff = F x caught / (2/7) (the sanction violators actually met; post hoc).
"""
from __future__ import annotations

import csv
import glob
import os

import numpy as np

PULL = "results/create_pull"
OUT = "paper/formulation/fig_adversaries_data.csv"


def tail(x):
    n = max(1, len(x) // 10)
    return float(x[-n:].mean())


def rows(arm, **tags):
    out = []
    for p in sorted(glob.glob(os.path.join(PULL, arm + "_seed*", "metrics.npz"))):
        m = np.load(p)
        viol, det = tail(m["violations"]), tail(m["detected"])
        caught = det / viol if viol else float("nan")
        out.append(dict(arm=arm, seed=int(p.split("_seed")[-1].split("/")[0]), apples=tail(m["apples_eaten"]),
                        alive=tail(m["orchard_alive"]), caught=caught,
                        rho_eff=tags.get("F", 1) * caught / (2 / 7), **tags))
    return out


def main():
    data = []
    for F, modes in ((1, {"hidden": ("D_history", "OS_central_mixed{e}", "B_random"),
                          "visible": ("WS_central_history", "WS_central_mixed{e}", "WS_central_random"),
                          "full": ("FK_central_history", "FK_central_mixed{e}", "FK_central_random")}),
                     (2, {"visible": ("WS_central_history", "WS_central_mixed{e}", None),
                          "full": (None, "FK_central_mixed{e}", None)})):
        for mode, (hist, mix, rnd) in modes.items():
            for eps in (0, 0.3, 0.5, 0.7, 0.9, 1.0):
                if eps == 0:
                    base = hist
                elif eps == 1.0:
                    base = rnd
                else:
                    base = mix.format(e=eps) if mix else None
                if base is None:
                    continue
                data += rows(f"{base}_k2_c{float(F)}", panel="eps", mode=mode, F=F, eps=eps, policy="")
    for pol, hid, pub in (("repeat offenders first", "D_history", "PC_central_history"),
                          ("random", "B_random", "PC_central_random")):
        data += rows(f"{hid}_k2_c1.0", panel="catches", mode="catches private", F=1, eps="", policy=pol)
        data += rows(f"{pub}_k2_c1.0", panel="catches", mode="catches public", F=1, eps="", policy=pol)
    keys = ["panel", "arm", "mode", "F", "eps", "policy", "seed", "apples", "alive", "caught", "rho_eff"]
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows({k: r[k] for k in keys} for r in data)
    print(f"{len(data)} runs -> {OUT}")


if __name__ == "__main__":
    main()
