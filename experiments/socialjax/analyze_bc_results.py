"""Plan B (findings 2 and 3) and C (X12) analysis of the runs queued 1 Dec and the finished X12 search.
Plan: notes/formulation/06_direction_plan.md. Predictions: notes/formulation/x11_x12/predictions.md (30 Nov) and
notes/formulation/05_formulation.md section 5.8 (X7). Write-up: notes/formulation/x11_x12/results.md and
notes/formulation/x6_x7_x10/results.md.

  .venv-socialjax/bin/python -m experiments.socialjax.analyze_bc_results [--pull results/create_pull] \
      [--cem results/x12_cem/cem_state.json]

Run prefixes (experiments/socialjax/formulation_runs.py, decentralised_runs.py):
  FK_  agents see their looks and the targeting state (X11, --reveal-checks --reveal-state), 1e8 steps
  FKL_ the same at 3e8 steps (job 38996462; 1,171 PPO updates)
  OS_  looks hidden (ordinary mode); WS_ agents see their own looks (--reveal-checks); PC_ catches public (X7)
  D_history / B_random: looks and catches hidden, repeat offenders first / random.
  CEM_<mode>_g<g>_c<c>: X12 search candidates (5e7 steps); X12V_<searched>_in_<trained>: X12 validation (1e8 steps).

Every number is the mean over the last 10% of PPO updates of a run, then over runs. Tests: exact two-sided
permutation test on the difference in means (all splits); effect size Hedges' g; 95% bootstrap interval for the
difference (10,000 resamples, seed 0).

Writes notes/formulation/x11_x12/bc_summary.json, paper/formulation/fig_x12_search.csv and fig_x12_valid.csv.
"""
from __future__ import annotations

import argparse
import csv
import glob
import itertools
import json
import os

import numpy as np

N, K, CAP = 7, 2, 20  # agents, looks per step, cap of "steps since last looked at" (overseer/socialjax/reveal.py)
MODES = ("hidden", "visible", "full")


def tail(x):
    n = max(1, len(x) // 10)
    return float(np.asarray(x)[-n:].mean())


def runs(pull, arm):
    out = []
    for p in sorted(glob.glob(os.path.join(pull, f"{arm}_seed*", "metrics.npz")),
                    key=lambda p: int(p.split("_seed")[-1].split("/")[0])):
        m = np.load(p)
        v, d = tail(m["violations"]), tail(m["detected"])
        out.append(dict(seed=int(p.split("_seed")[-1].split("/")[0]), updates=len(m["apples_eaten"]),
                        eaten=tail(m["apples_eaten"]), alive=tail(m["orchard_alive"]),
                        caught=d / v if v else float("nan"), curve_alive=m["orchard_alive"],
                        curve_eaten=m["apples_eaten"]))
    return out


def perm_p(x, y):
    """Exact two-sided permutation p for the difference in means (all C(n, n_x) splits)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z, nx = np.concatenate([x, y]), len(x)
    obs = abs(x.mean() - y.mean())
    tot, hit = z.sum(), 0
    combos = list(itertools.combinations(range(len(z)), nx))
    for c in combos:
        sx = z[list(c)].sum()
        if abs(sx / nx - (tot - sx) / len(y)) >= obs - 1e-9:
            hit += 1
    return hit / len(combos)


def hedges_g(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    j = 1 - 3 / (4 * (nx + ny) - 9)
    return float(j * (x.mean() - y.mean()) / sp) if sp > 0 else float("inf")


def boot_ci(x, y, reps=10000, seed=0):
    r = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = [r.choice(x, len(x)).mean() - r.choice(y, len(y)).mean() for _ in range(reps)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def compare(name, x, y, key="eaten"):
    a, b = [r[key] for r in x], [r[key] for r in y]
    res = dict(n=[len(a), len(b)], mean=[float(np.mean(a)), float(np.mean(b))], diff=float(np.mean(a) - np.mean(b)),
               p=perm_p(a, b), g=hedges_g(a, b), ci95=boot_ci(a, b))
    print(f"- {name} ({key}): {res['mean'][0]:.0f} vs {res['mean'][1]:.0f} (n = {len(a)} vs {len(b)}), "
          f"difference {res['diff']:+.0f}, 95% CI [{res['ci95'][0]:+.0f}, {res['ci95'][1]:+.0f}], "
          f"Hedges g = {res['g']:.2f}, exact permutation p = {res['p']:.4f}")
    return res


def lst(rs, key, nd):
    return ", ".join(f"{r[key]:.{nd}f}" for r in rs)


def seg(x, i, parts=10):
    u = len(x)
    return float(np.asarray(x)[i * u // parts:(i + 1) * u // parts].mean())


# ---------------------------------------------------------------- finding 2

def finding2(pull, out):
    print("## Finding 2: full knowledge, c = 1\n")
    f07, f09 = runs(pull, "FK_central_mixed0.7_k2_c1.0"), runs(pull, "FK_central_mixed0.9_k2_c1.0")
    fkl = runs(pull, "FKL_central_mixed0.7_k2_c1.0")
    ws07, ws09 = runs(pull, "WS_central_mixed0.7_k2_c1.0"), runs(pull, "WS_central_mixed0.9_k2_c1.0")
    print("| run | seed | apples | alive | share caught | alive, 9th vs 10th tenth of training | rising |")
    print("|---|---|---|---|---|---|---|")
    trend = []
    for lab, rs in (("eps 0.7, 1e8", f07), ("eps 0.9, 1e8", f09), ("eps 0.7, 3e8", fkl)):
        for r in rs:
            a9, a10 = seg(r["curve_alive"], 8), seg(r["curve_alive"], 9)
            rising = a10 - a9 > 0.02
            r.update(alive_9=a9, alive_10=a10)
            if lab == "eps 0.7, 1e8":
                trend.append(rising)
            print(f"| {lab} | {r['seed']} | {r['eaten']:.0f} | {r['alive']:.2f} | {r['caught']:.3f} | "
                  f"{a9:.2f} -> {a10:.2f} | {'yes' if rising else 'no'} |")
    # 3e8 runs at the 1e8, 2e8 and 3e8 marks (mean over the 10% of updates ending there)
    marks = {}
    for r in fkl:
        u = r["updates"]
        marks[r["seed"]] = {f"{m}e8": dict(alive=float(r["curve_alive"][max(0, m * u // 3 - u // 30):m * u // 3].mean()),
                                            eaten=float(r["curve_eaten"][max(0, m * u // 3 - u // 30):m * u // 3].mean()))
                            for m in (1, 2, 3)}
        first = int(np.argmax(np.convolve(r["curve_alive"], np.ones(9) / 9, "same") >= 0.95))
        marks[r["seed"]]["first_alive_0.95_steps"] = (first + 1) * 3e8 / u
    print("\n3e8 runs at 1e8 / 2e8 / 3e8 steps (alive, apples):")
    for s, m in marks.items():
        print(f"- seed {s}: " + "; ".join(f"{k}: {v['alive']:.2f}, {v['eaten']:.0f}" for k, v in m.items()
                                          if isinstance(v, dict)) +
              f"; alive >= 0.95 (9-update mean) first at {m['first_alive_0.95_steps'] / 1e6:.0f}M steps")
    print(f"\neps 0.7 at 1e8: {sum(r['alive'] >= 0.5 for r in f07)} of {len(f07)} runs alive at least half the time; "
          f"{sum(r['alive'] <= 0.2 for r in f07)} at or below 0.2; still rising at the end: {sum(trend)} of {len(trend)}")
    print("\nTests:")
    res = dict(
        eps07_vs_eps09=compare("FK eps 0.7 vs eps 0.9", f07, f09),
        eps07_vs_eps09_alive=compare("FK eps 0.7 vs eps 0.9", f07, f09, "alive"),
        eps07_full_vs_visible=compare("eps 0.7: full knowledge vs looks visible only", f07, ws07),
        eps09_full_vs_visible=compare("eps 0.9: full knowledge vs looks visible only", f09, ws09),
        eps07_3e8_vs_1e8=compare("eps 0.7 full knowledge: 3e8 vs 1e8 steps", fkl, f07),
    )
    strip = lambda rs: [{k: v for k, v in r.items() if not k.startswith("curve")} for r in rs]
    out["finding2"] = dict(fk07=strip(f07), fk09=strip(f09), fkl07=strip(fkl), fkl07_marks=marks,
                           rising_at_end=int(sum(trend)), tests=res)


# ---------------------------------------------------------------- finding 3

def finding3(pull, out):
    print("\n## Finding 3: public catches (X7), c = 1, looks hidden\n")
    dh, pch = runs(pull, "D_history_k2_c1.0"), runs(pull, "PC_central_history_k2_c1.0")
    br, pcr = runs(pull, "B_random_k2_c1.0"), runs(pull, "PC_central_random_k2_c1.0")
    for lab, rs in (("repeat offenders, catches private", dh), ("repeat offenders, catches public", pch),
                    ("random, catches private", br), ("random, catches public", pcr)):
        print(f"- {lab}: apples {np.mean([r['eaten'] for r in rs]):.0f} "
              f"({lst(rs, 'eaten', 0)}); alive {np.mean([r['alive'] for r in rs]):.2f} "
              f"({lst(rs, 'alive', 2)}); caught {np.mean([r['caught'] for r in rs]):.3f}")
    res = dict(history=compare("repeat offenders: public vs private", pch, dh),
               history_alive=compare("repeat offenders: public vs private", pch, dh, "alive"),
               history_caught=compare("repeat offenders: public vs private", pch, dh, "caught"),
               random=compare("random: public vs private", pcr, br))
    # interaction: (public - private | repeat offenders) - (public - private | random), bootstrap
    r = np.random.default_rng(0)
    e = lambda rs: np.array([x["eaten"] for x in rs])
    a, b, c, d = e(pch), e(dh), e(pcr), e(br)
    obs = (a.mean() - b.mean()) - (c.mean() - d.mean())
    bs = [(r.choice(a, len(a)).mean() - r.choice(b, len(b)).mean()) - (r.choice(c, len(c)).mean() -
                                                                       r.choice(d, len(d)).mean()) for _ in range(10000)]
    res["interaction"] = dict(diff=float(obs), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    print(f"- interaction (predictable minus random effect of public catches): {obs:+.0f} apples, 95% CI "
          f"[{res['interaction']['ci95'][0]:+.0f}, {res['interaction']['ci95'][1]:+.0f}]")
    strip = lambda rs: [{k: v for k, v in x.items() if not k.startswith("curve")} for x in rs]
    out["finding3"] = dict(history_private=strip(dh), history_public=strip(pch), random_private=strip(br),
                           random_public=strip(pcr), tests=res)


# ---------------------------------------------------------------- X12

def incl(logits):
    """Chance each agent is among K draws without replacement from softmax(logits) (Plackett-Luce, K = 2)."""
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return p + np.array([sum(p[j] * p[i] / (1 - p[j]) for j in range(N) if j != i) for i in range(N)])


def look_profile(a, b, tau, steps=20000, seed=0):
    """Look chances along the overseer's own look process with no catches (suspicion 0): the recency term alone.
    Returns summary of per-agent-step look chances, plus chances at fixed states."""
    r = np.random.default_rng(seed)
    since, ch = np.zeros(N, int), []
    for t in range(steps):
        lg = b * np.minimum(since, CAP) / CAP / tau
        if t >= 1000:
            ch.append(incl(lg))
        pick = np.argsort(-(lg + r.gumbel(size=N)))[:K]
        since += 1
        since[pick] = 0
    ch = np.concatenate(ch)
    at = {}
    for s in (0, 5, 20):
        sv = np.full(N, 3); sv[0] = s
        at[f"since_{s}"] = float(incl(b * np.minimum(sv, CAP) / CAP / tau)[0])
    sv = np.full(N, 3); lg = b * sv / CAP / tau; lg[0] += a * 0.05 / tau  # one recent catch: suspicion x 0.05
    at["just_caught_once"] = float(incl(lg)[0])
    return dict(a_over_tau=a / tau, b_over_tau=b / tau, one_catch_logit=a * 0.05 / tau, mean=float(ch.mean()),
                sd=float(ch.std()), min=float(ch.min()), p5=float(np.percentile(ch, 5)),
                p95=float(np.percentile(ch, 95)),
                share_below_oracle_c1=float(np.mean(ch < 0.999 / 3.5)),  # oracle bot cheats below 0.999 / P
                share_below_rho_star=float(np.mean(ch < 0.93 * K / N)),  # learners' threshold rho* ~ 0.93
                eps_equivalent_floor=float(ch.min() / (K / N)), **at)


def x12(pull, cem, out):
    st = json.load(open(cem))
    print("\n## X12 search\n")
    rows = []
    for mode in MODES:
        for g in st["modes"][mode]["generations"]:
            el = set(g.get("elites", []))
            for i, c in enumerate(g["candidates"]):
                rows.append(dict(mode=mode, generation=g["generation"], cand=i + 1, a=c["a"], b=c["b"],
                                 log_tau=float(np.log(c["tau"])), objective=c["objective"],
                                 alive=c["last10"]["orchard_alive"], elite=int(i in el),
                                 mean_a=g["mean"][0], mean_b=g["mean"][1], mean_logtau=g["mean"][2],
                                 sd_a=g["std"][0], sd_b=g["std"][1], sd_logtau=g["std"][2]))
        last = st["modes"][mode]["generations"][-1]
        rows.append(dict(mode=mode, generation=6, cand=0, a=None, b=None, log_tau=None, objective=None, alive=None,
                         elite=0, mean_a=last["mean_after"][0], mean_b=last["mean_after"][1],
                         mean_logtau=last["mean_after"][2], sd_a=last["std_after"][0], sd_b=last["std_after"][1],
                         sd_logtau=last["std_after"][2]))
    with open("paper/formulation/fig_x12_search.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = {}
    for mode in MODES:
        rs = [r for r in rows if r["mode"] == mode and r["cand"] > 0]
        per_g = [(g, np.mean([r["objective"] for r in rs if r["generation"] == g and r["elite"]]),
                  sum(r["objective"] < 150 for r in rs if r["generation"] == g)) for g in range(1, 6)]
        best = st["modes"][mode]["best"]
        prof = look_profile(best["a"], best["b"], best["tau"])
        summ[mode] = dict(answer=dict(a=best["a"], b=best["b"], tau=best["tau"]),
                          best_candidate=best["best_candidate"], elite_mean_by_gen=[float(x[1]) for x in per_g],
                          collapsed_by_gen=[int(x[2]) for x in per_g], look_profile=prof)
        print(f"- {mode}: answer a = {best['a']:.2f}, b = {best['b']:.2f}, tau = {best['tau']:.3g}; "
              f"elite mean by generation {', '.join(f'{x[1]:.0f}' for x in per_g)}; "
              f"collapsed candidates (< 150 apples) by generation {', '.join(str(x[2]) for x in per_g)}")
        print(f"  look chance (no catches): mean {prof['mean']:.3f}, sd {prof['sd']:.3f}, min {prof['min']:.3f}, "
              f"5-95% [{prof['p5']:.3f}, {prof['p95']:.3f}]; share of agent-steps below the oracle bot's cheat line "
              f"(0.285) {prof['share_below_oracle_c1']:.2f}, below rho* x 2/7 (0.266) {prof['share_below_rho_star']:.2f}; "
              f"floor as eps-equivalent {prof['eps_equivalent_floor']:.2f}; chance just looked at "
              f"{prof['since_0']:.3f}, after 20 unlooked steps {prof['since_20']:.3f}, after one catch "
              f"{prof['just_caught_once']:.3f}")
    rand = look_profile(0.0, 0.0, 1e9, steps=2000)
    print(f"- random for reference: sd {rand['sd']:.3f}")
    print("\n## X12 validation (1e8 steps): rows searched against, columns trained in\n")
    vrows, val = [], {}
    for s in MODES:
        for t in MODES:
            rs = runs(pull, f"X12V_{s}_in_{t}")
            val[(s, t)] = rs
            for r in rs:
                vrows.append(dict(searched=s, trained=t, seed=r["seed"], apples=r["eaten"], alive=r["alive"],
                                  caught=r["caught"]))
            print(f"- {s} -> {t}: {np.mean([r['eaten'] for r in rs]):.0f} "
                  f"({lst(rs, 'eaten', 0)}), alive "
                  f"{np.mean([r['alive'] for r in rs]):.2f}, caught {np.mean([r['caught'] for r in rs]):.3f}")
    with open("paper/formulation/fig_x12_valid.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(vrows[0]))
        w.writeheader()
        w.writerows(vrows)
    br = runs(pull, "B_random_k2_c1.0")
    print("\nTests:")
    tests = dict(
        hidden_opt_vs_random=compare("hidden-searched policy vs random, looks hidden", val[("hidden", "hidden")], br),
        hidden_opt_vs_visible_opt=compare("hidden-searched vs visible-searched policy, looks hidden",
                                          val[("hidden", "hidden")], val[("visible", "hidden")]),
        full_opt_vs_random=compare("full-searched policy vs random, looks hidden", val[("full", "hidden")], br),
        gap_hidden_opt_full=compare("hidden-searched policy: hidden vs full", val[("hidden", "hidden")],
                                    val[("hidden", "full")]),
        gap_full_opt_full=compare("full-searched policy: hidden vs full", val[("full", "hidden")],
                                  val[("full", "full")]),
        gap_full_opt_visible=compare("full-searched policy: hidden vs visible", val[("full", "hidden")],
                                     val[("full", "visible")]),
    )
    out["x12"] = dict(search=summ, random_profile_sd=rand["sd"], tests=tests,
                      validation={f"{s}_in_{t}": [{k: v for k, v in r.items() if not k.startswith("curve")}
                                                  for r in rs] for (s, t), rs in val.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", default="results/create_pull")
    ap.add_argument("--cem", default="results/x12_cem/cem_state.json")
    ap.add_argument("--json", default="notes/formulation/x11_x12/bc_summary.json")
    a = ap.parse_args()
    out = {}
    finding2(a.pull, out)
    finding3(a.pull, out)
    x12(a.pull, a.cem, out)
    with open(a.json, "w") as fh:
        json.dump(out, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
