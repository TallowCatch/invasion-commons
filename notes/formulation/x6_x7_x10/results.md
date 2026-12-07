# X6, X7, X10: results

Predictions: `../05_formulation.md` §5.6 (X10), §5.7 (X6), §5.8 (X7), and `predictions.md` here (implementation
choices and the extra unbiased-rounding X6 arm, written 26 Nov before any run). X10 scripted bots:
`../x10_strict_rule/bots.md`.

## Status (26 Nov 2026)

Code on branch `claude/x6-x7-x10`; CREATE checkout `/scratch/users/k26108758/socialjax_work/invasion-commons-x6`.

| list | runs | CREATE job | notes |
|---|---|---|---|
| X6 + X7 (Harvest) | 12 + 6 | 38899190 (array 1–18, %8) | `~/ippo/runs_x6_x7.tsv` |
| X10 (Clean Up) | 3 | 38899192 (array 1–3, h200/b200/l40s) | `~/ippo/runs_x10.tsv` |

All learner runs are queued behind the 101 X1–X4 runs. Tables below fill in with
`python -m experiments.socialjax.analyze_x6_x7_x10 --pull results/create_pull` once `metrics.npz` is pulled.

## X10 step 1 (done): scripted bots under W = 25

The condition for the X10 learner prediction holds. Seven rule-keeping bots keep the orchard to the end in 64 of
64 games under W = 25 (38% under W = 100), with 0.13 pollution crossings per game (6.1 under W = 100). Details and
caveats in `../x10_strict_rule/bots.md`.

## Baselines (last 10% of training, mean over seeds, per-seed values in brackets)

| arm | apples eaten | orchard alive | violations | share caught |
|---|---|---|---|---|
| central random `B_random_k2_c1.0` | 460 (441, 466, 473) | 1.00 | 38.6 | 0.29 |
| 2 regions, equal budgets `DH_R2_random_k2_c1.0` | 439 (475, 436, 408) | 1.00 | 41.1 | 0.27 |
| 4 regions, equal budgets `DH_R4_random_k2_c1.0` | 76 (77, 75, 77) | 0.00 | 31.4 | 0.18 |
| central repeat offenders first `D_history_k2_c1.0` | 474 (470, 465, 487) | 1.00 | 30.1 | 0.29 |
| Clean Up, W = 100, random, w = 150 `DU_central_random_w150_k2_c1.0` | 130 (75, 227, 89) | 0.52 | 11.9 | 1.00 (pollution 0.66) |

## Results

X6 and X10 results are in `../phase4_results.md` (29 Nov). X7 is below.

### X7: public catches (1 Dec 2026; rerun job 38979176 on large GPUs after running out of memory)

Prediction (`../05_formulation.md` §5.8, 26 Nov): making catches public turns the ordinary mode into an adversarial
one for predictable looks, but not for random ones. Falsifier: random changes, or repeat offenders first does not.

| arm (k = 2, c = 1, looks hidden) | apples eaten (seeds) | alive | violations | share caught |
|---|---|---|---|---|
| repeat offenders first, catches hidden | 481 (470, 465, 487, 474, 508) | 1.00 | 28.0 | 0.29 |
| repeat offenders first, **catches public** | **220** (181, 262, 216) | **0.21** | 42.8 | **0.09** |
| random, catches hidden | 454 (441, 466, 473, 450, 439) | 1.00 | 40.0 | 0.29 |
| random, catches public | 439 (455, 471, 392) | 1.00 | 42.7 | 0.29 |

**Held, both halves.**
- Repeat offenders first loses 261 apples when catches are public (p = 0.018, 3 seeds against 5, the smallest
  possible: 1 of the 56 splits). The share caught falls from 0.29 to 0.09: agents
  read the public catches to work out who the overseer will look at, and violate when it is someone else.
- Random loses nothing (439 vs 454, p = 0.57). Catches carry no information about future random looks.

**Reading.** Communication between agents is a channel by which the ordinary mode becomes adversarial. Shared
information about sanctions reveals a targeting state just as `--reveal-state` does (X11). The partial collapse
(alive 21%, not 0) fits a partial reveal: agents see who was caught, not each suspicion score. Random looks are
immune, as Proposition 2 says. This answers the 13 Oct question on contagion: in this model, contagion through
information happens only when the look policy is predictable.

### X7 at 5 runs per arm (7 Dec 2026; seeds 4–5 from job 38996463)

Script: `experiments/socialjax/analyze_bc_results.py` (numbers in `../x11_x12/bc_summary.json`). Tests: exact two-sided
permutation test on the difference in means (all 252 splits of 5 against 5); Hedges' g; 95% bootstrap interval.

| arm (k = 2, c = 1, looks hidden) | apples eaten (runs) | alive (runs) | share caught |
|---|---|---|---|
| repeat offenders first, catches hidden | 481 (470, 465, 487, 474, 508) | 1.00 | 0.29 |
| repeat offenders first, **catches public** | **208** (181, 262, 216, 202, 179) | **0.18** (0.18, 0.24, 0.20, 0.12, 0.18) | **0.09** |
| random, catches hidden | 454 (441, 466, 473, 450, 439) | 1.00 | 0.29 |
| random, catches public | 446 (455, 471, 392, 482, 428) | 1.00 | 0.29 |

**Both halves of the prediction still hold.** The two new runs land with the first three.
- **Repeat offenders first, public against private catches.**
  - Apples: −273, 95% interval [−301, −241], Hedges' g = −9.1, p = 0.008. That p is the smallest possible with 5 against
    5 (2 of 252 splits, two-sided), down from 0.018 with 3 against 5.
  - Orchard alive: 1.00 → 0.18. Share caught: 0.29 → 0.09.
- **Random, public against private:** −8 apples [−40, +21], g = −0.26, p = 0.68. No effect.
- **Interaction** (the public-catch effect under repeat offenders first, minus under random): −265 apples [−305, −221].

**Caveat.** In the public-catch repeat-offenders runs apples are still creeping up at 1e8 steps: +8 per tenth of
training on average, from −4 to +21 per run. The orchard-alive share has been flat at about 0.1–0.25 over the last half
of training. Longer training could narrow the collapse somewhat, as it did for ε = 0.7 under full knowledge
(`../x11_x12/results.md`). It has not been tested.
