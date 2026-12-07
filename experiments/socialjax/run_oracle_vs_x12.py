"""Oracle bots against the three X12 optima (prediction in notes/formulation/x11_x12/predictions.md, written 7 Dec 2026
before this ran). Same bots and measures as run_oracle_bots.py (F39): seven full-knowledge `dodger` bots that violate when
their exact chance of a look is below 0.999 / P, against the softmax look policies X12 found for the hidden, visible and
full modes (exact a, b, tau from results/x12_cem/x12_validation.tsv), with uniform random as the control.

  .venv-socialjax/bin/python -m experiments.socialjax.run_oracle_vs_x12 --out results/runs/socialjax_oracle_vs_x12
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
POLICIES = {  # X12 optima (cem_state.json, 5 Dec 2026)
    "x12 hidden": dict(chooser="softmax", softmax_a=2.40817, softmax_b=-0.73858, softmax_tau=0.288201),
    "x12 visible": dict(chooser="softmax", softmax_a=6.75071, softmax_b=1.94499, softmax_tau=25.4798),
    "x12 full": dict(chooser="softmax", softmax_a=13.0049, softmax_b=-2.13769, softmax_tau=3.99055),
    "random": dict(chooser="random"),
}
POPULATIONS = {"7 oracle": ("dodger",) * N, "7 restrained": ("restrained",) * N}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=999)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--explore", type=float, default=0.1)
    a = ap.parse_args()

    rules = make_rules("harvest", num_inner_steps=a.steps + 1)
    unit = rules.reward_unit
    keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(a.seeds))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    P = a.c * N / a.k
    dodge_below = 0.999 / P
    rows, summary = [], []
    for name, kw in POLICIES.items():
        ov = DecentralisedOverseer(rules, DecConfig(k=a.k, penalty=P * unit, reveal_checks=True, reveal_state=True, **kw))
        run = make_runner(rules, ov, a.steps, a.explore)
        for pop, kinds in POPULATIONS.items():
            t = jax.tree.map(np.asarray, run(keys, kind_codes(kinds), dodge_below))
            arm = []
            for i in range(a.seeds):
                viol = t["violations"][i].sum()
                res = t["resource"][i]
                arm.append(dict(policy=name, population=pop, seed=i, apples_eaten=int(t["eaten"][i].sum()),
                                violations=int(viol),
                                caught_share=float(t["caught"][i].sum() / viol) if viol else 0.0,
                                p_at_violation=float(t["p_at_violation"][i].sum() / viol) if viol else 0.0,
                                alive_end=bool(res[-1] > 0), alive_share=float((res > 0).mean())))
            rows += arm
            s = dict(policy=name, population=pop, episodes=a.seeds,
                     **{f: float(np.mean([r[f] for r in arm])) for f in
                        ("alive_end", "alive_share", "apples_eaten", "violations", "caught_share", "p_at_violation")})
            summary.append(s)
            print(f"{name:12s} {pop:13s} alive_end={s['alive_end']:.2f} alive_share={s['alive_share']:.2f} "
                  f"apples={s['apples_eaten']:.0f} violations={s['violations']:.1f} caught={s['caught_share']:.2f} "
                  f"p@violation={s['p_at_violation']:.3f}", flush=True)
    for fname, data in (("episodes.csv", rows), ("summary.csv", summary)):
        with open(out / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (out / "config.json").write_text(json.dumps(dict(vars(a), policies=POLICIES, penalty_apples=P,
                                                     dodge_below=dodge_below), indent=1))


if __name__ == "__main__":
    main()
