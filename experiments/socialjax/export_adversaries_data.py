"""Tidy per-seed data for the adversaries figure (X11 full knowledge, X7 public catches), for plotting in R.

  .venv-socialjax/bin/python -m experiments.socialjax.export_adversaries_data
  Rscript paper/formulation/fig_adversaries.R

One row per run: panel, arm, mode, F, eps, policy, seed, apples (last 10% of training), alive, caught (share of
violations sanctioned), rho_eff = F x caught / (2/7) (the sanction violators actually met; post hoc).
"""
from __future__ import annotations

import csv
import glob
import json
import os

import numpy as np

PULL = "results/create_pull"
OUT = "paper/formulation/fig_adversaries_data.csv"
OUT_CURVES = "paper/formulation/fig_curves_data.csv"
# Learning curves for the appendix: (label, arm). Harvest, k = 2, F = 1.
CURVES = [("full knowledge, eps = 0 (repeat offenders)", "FK_central_history_k2_c1.0"),
          ("full knowledge, eps = 0.5", "FK_central_mixed0.5_k2_c1.0"),
          ("full knowledge, eps = 0.7", "FK_central_mixed0.7_k2_c1.0"),
          ("full knowledge, eps = 0.9", "FK_central_mixed0.9_k2_c1.0"),
          ("full knowledge, eps = 0.7, 3e8 steps", "FKL_central_mixed0.7_k2_c1.0"),
          ("full knowledge, random", "FK_central_random_k2_c1.0"),
          ("public catches, repeat offenders", "PC_central_history_k2_c1.0"),
          ("public catches, random", "PC_central_random_k2_c1.0"),
          ("hidden, repeat offenders", "D_history_k2_c1.0")]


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
    # eps = 0.7 with full knowledge at 3e8 steps (job 38996462): its own panel, so the 1e8 figures are unchanged
    data += rows("FKL_central_mixed0.7_k2_c1.0", panel="eps_3e8", mode="full", F=1, eps=0.7, policy="")
    # round robin (only hidden and visible exist; a deterministic policy, so full knowledge adds nothing to dodge)
    data += rows("OS_central_roundrobin_k2_c1.0", panel="eps", mode="hidden", F=1, eps="rr", policy="round robin")
    data += rows("WS_central_roundrobin_k2_c1.0", panel="eps", mode="visible", F=1, eps="rr", policy="round robin")
    keys = ["panel", "arm", "mode", "F", "eps", "policy", "seed", "apples", "alive", "caught", "rho_eff"]
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows({k: r[k] for k in keys} for r in data)
    print(f"{len(data)} runs -> {OUT}")
    with open(OUT_CURVES, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "arm", "seed", "steps", "apples", "alive"])
        n = 0
        for label, arm in CURVES:
            for p in sorted(glob.glob(os.path.join(PULL, arm + "_seed*", "metrics.npz"))):
                m = np.load(p)
                seed = int(p.split("_seed")[-1].split("/")[0])
                cfg = os.path.join(os.path.dirname(p), "config.json")
                # older runs have no config.json: all 1e8 steps except the FKL_ arm (3e8)
                total = (json.load(open(cfg))["total_steps"] if os.path.exists(cfg) else
                         3e8 if arm.startswith("FKL_") else 1e8)
                u = len(m["apples_eaten"])
                for i in range(u):
                    w.writerow([label, arm, seed, (i + 1) * total / u, float(m["apples_eaten"][i]),
                                float(m["orchard_alive"][i])])
                n += 1
    print(f"{n} curves -> {OUT_CURVES}")


if __name__ == "__main__":
    main()
