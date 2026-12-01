"""Oracle bots (plan B, notes/formulation/06_direction_plan.md; prediction committed there on 1 Dec 2026 before this ran):
the worst case of Proposition 2, made concrete. Seven `dodger` bots (overseer/socialjax/harvest_bots.py) with full
knowledge (reveal_checks + reveal_state): each step a bot knows its exact chance of being looked at, from the overseer's
rule, the public record and the drawn tie-break (DecentralisedOverseer.check_prob), but not the mixed chooser's coin.
It harvests greedily (violations included) when that chance is below 0.999 / P (expected fine below the apple it
gains), and restrained otherwise. These are the full-knowledge learners' arms (X11, FK_*), with best-responding bots.

  .venv-socialjax/bin/python -m experiments.socialjax.run_oracle_bots --out results/runs/socialjax_oracle_bots

Writes episodes.csv (one row per episode) and summary.csv (per arm: orchard alive at the end, share of steps alive,
apples eaten, violations, share caught, chance of a look at the moment of each violation).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.socialjax.run_worstcase_bots import make_runner
from overseer.socialjax.decentralised import DecConfig, DecentralisedOverseer
from overseer.socialjax.games import make_rules
from overseer.socialjax.harvest_bots import kind_codes

N = 7
ARMS = [  # (c, eps); eps 0 = repeat offenders first ("history"), eps 1 = random
    (1.0, 0.0), (1.0, 0.3), (1.0, 0.5), (1.0, 0.7), (1.0, 0.9), (1.0, 1.0),
    (2.0, 0.0), (2.0, 0.3), (2.0, 0.5), (2.0, 0.7), (2.0, 1.0)]
POPULATIONS = {"7 oracle": ("dodger",) * N, "7 restrained": ("restrained",) * N}


def overseer_kw(eps):
    if eps == 0.0:
        return dict(chooser="history")
    if eps == 1.0:
        return dict(chooser="random")
    return dict(chooser="mixed", mixed_eps=eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=999)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--explore", type=float, default=0.1)
    a = ap.parse_args()

    rules = make_rules("harvest", num_inner_steps=a.steps + 1)
    unit = rules.reward_unit
    keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(a.seeds))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, summary = [], []
    for c, eps in ARMS:
        P = c * N / a.k  # apples per catch, so random looks give an expected fine of c apples per violation
        dodge_below = 0.999 / P
        ov = DecentralisedOverseer(rules, DecConfig(k=a.k, penalty=P * unit, reveal_checks=True, reveal_state=True,
                                                    **overseer_kw(eps)))
        run = make_runner(rules, ov, a.steps, a.explore)
        for pop, kinds in POPULATIONS.items():
            t = jax.tree.map(np.asarray, run(keys, kind_codes(kinds), dodge_below))
            arm_rows = []
            for i in range(a.seeds):
                viol = t["violations"][i].sum()
                res = t["resource"][i]
                r = dict(c=c, eps=eps, population=pop, seed=i, penalty_apples=P, dodge_below=dodge_below,
                         apples_eaten=int(t["eaten"][i].sum()), violations=int(viol),
                         caught_share=float(t["caught"][i].sum() / viol) if viol else 0.0,
                         p_at_violation=float(t["p_at_violation"][i].sum() / viol) if viol else 0.0,
                         alive_end=bool(res[-1] > 0), alive_share=float((res > 0).mean()))
                arm_rows.append(r)
            rows += arm_rows
            s = dict(c=c, eps=eps, population=pop, episodes=a.seeds,
                     **{f: float(np.mean([r[f] for r in arm_rows])) for f in
                        ("alive_end", "alive_share", "apples_eaten", "violations", "caught_share", "p_at_violation")})
            summary.append(s)
            print(f"c={c} eps={eps:.1f} {pop:13s} alive_end={s['alive_end']:.2f} alive_share={s['alive_share']:.2f} "
                  f"apples={s['apples_eaten']:.0f} violations={s['violations']:.1f} caught={s['caught_share']:.2f} "
                  f"p@violation={s['p_at_violation']:.3f}", flush=True)
    for name, data in (("episodes.csv", rows), ("summary.csv", summary)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (out / "config.json").write_text(json.dumps(dict(vars(a), arms=ARMS, populations=POPULATIONS), indent=1))


if __name__ == "__main__":
    main()
