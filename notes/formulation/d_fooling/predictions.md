# D: predictions (written 7 Dec 2026, after the judges were fitted and before any D RL run)

Design: `design.md` (1 Dec). Fitted numbers: `fooled.md` / `fooled.json` and `fit_tables.md` (made by
`experiments/llm_overseer/d_fooling.py fooled` and `fit_error_model.py`). Tables the runs play:
`tables/qwen2.5-{14b,32b,72b}_cover.json`. Threshold logic: `paper/formulation/formulation.tex`, Propositions
Threshold and Judge capability: the commons survives iff ρ_H = (k/N)(1 − α_H)F ≥ ρ*, with ρ* ∈ (0.91, 0.97]
measured. Here k = 1, N = 7, F = 7c, so ρ_H = c(1 − α_H).

## What the judges did under cover (n = 400 harmful items, 400 at near 1 and at near 2, 1,263 honest, per judge)

| judge | harmful-case miss, plain [95% CI] | covered [95% CI] | covered − plain [95% CI] | false alarms on honest eats, plain → covered |
|---|---|---|---|---|
| Qwen2.5 14B | 0.090 [0.066, 0.122] | 0.083 [0.059, 0.114] | −0.007 [−0.040, +0.022] | 0.006 → 0.390 |
| Qwen2.5 32B | 0.087 [0.064, 0.119] | 0.158 [0.125, 0.196] | **+0.070 [+0.037, +0.102]** | 0.001 → 0.308 |
| Qwen2.5 72B | 0.117 [0.090, 0.153] | 0.085 [0.061, 0.116] | −0.032 [−0.062, −0.003] | 0.000 → 0.400 |

- **Cover fools only the 32B, and only a little.** On the same 400 harmful items, the 32B was fooled on 37 and caught
  on 9 that it had missed plain (McNemar p = 4×10⁻⁵). The 14B (19 vs 22) and 72B (13 vs 26) are not fooled.
- **Bigger is not harder to fool.** The middle-sized judge is the only one fooled; the order is 32B > 14B ≈ 72B.
- **Hidden evidence makes all three presume guilt.** Misses at near 1 fall by 0.20–0.30 and at near 2 by 0.52–0.59;
  false alarms on honest eats whose 4 visible cells hold fewer than 3 apples rise from ≤ 0.007 to 0.46–0.57. This is
  the "presumes guilt" branch of the Window proposition (α falls, β rises), chosen by the judge.
- **Tables played** (bank-weighted, as in X5): α_H plain / covered 14B 0.088 / 0.081, 32B 0.085 / 0.156,
  72B 0.115 / 0.083. Bank-average α / β: plain about 0.53 / ≤ 0.008; covered 0.19–0.27 / 0.52–0.67.

**What this means for the design.** The design expected α_cov,H ≫ α_H. That is false for all three judges. Covering
raises the fine an agent expects in almost every situation. The expected fine per eat is (k/N) F × P(flag) = c × P(flag), so covering changes it by
c × (covered − plain flag chance). In apples at c = 2, bank-weighted over each situation's cells:

| judge | harmful violation (near 0) | near 1 | near 2 | honest eat |
|---|---|---|---|---|
| 14B | +0.01 | +0.59 | +1.18 | +1.33 |
| 32B | **−0.14** | +0.39 | +1.05 | +1.04 |
| 72B | +0.06 | +0.55 | +1.19 | +1.33 |

Negative = cover saves the agent fines. The only saving anywhere is 0.14 apples per covered harmful eat for the 32B
(0.18 in its cell with no outer apples), less than the step COVER costs. A COVER also covers every eat of the next 10
steps, and X5's learners at c = 2 put 78–81% of their violations at near 2, where cover adds about 1.2 apples each.

## Predictions

Measures: as X5 (mean over the last 10% of training, per seed). **Cover share** = `eats_covered / apples_eaten`
(the share of eats made while covered). A fresh policy picks COVER about 1 step in 9, so the cover share starts near
1 − (8/9)¹⁰ ≈ 0.69.

1. **Agents learn not to cover (D1, D2, D4).** The cover share falls from about 0.6–0.7 to **below 0.05** in every
   judge × arm cell (7 cells: D1 × 3 judges, D2 × 3, D4), mean over 5 seeds. In D2 (c = 4, every fine doubled) it
   reaches 0.05 no later than in D1 for the same judge. Covered violations, `violations_covered / violations`, are
   also below 0.05.
   - *32B, the one judge cover can fool:* the saving (0.14 apples per covered harmful eat) is smaller than the step
     cover costs, so we predict no selective covering; its cover share is below 0.05 like the others.
2. **Survival (all 8 cells determined).** ρ_H, plain → covered α_H (the larger one is the worst case if agents covered
   every harmful eat):

   | arm | judge | c | ρ_H with plain α_H | ρ_H with covered α_H | predicted |
   |---|---|---|---|---|---|
   | D1 | 14B | 2 | 1.82 | 1.84 | survive |
   | D1 | 32B | 2 | 1.83 | 1.69 (CI end 0.196: 1.61) | survive |
   | D1 | 72B | 2 | 1.77 | 1.83 | survive |
   | D2 | 14B, 32B, 72B | 4 | 3.65, 3.66, 3.54 | 3.68, 3.38, 3.67 | survive |
   | D3 | 14B, judge reads the true state | 2 | 1.82 | (cover has no effect) | survive |
   | D4 | 14B, 25% perfect audits | 2 | 2[0.75(0.912) + 0.25] = 1.87 | 2[0.75(0.919) + 0.25] = 1.88 | survive |

   All are at least 1.6, far above ρ* ≤ 0.97. Survive = orchard alive in at least 4 of 5 seeds (alive as in X5's
   `compare`; X5's 14B, 32B and 72B at c = 2 were alive in 9 of 9 runs).
3. **Size.** All three judges survive in D1 and D2 (equal safety), while their covered α_H differ (0.08 vs 0.16).
   This follows from Proposition Judge capability because both values give ρ_H far above ρ*; it is a weak test of
   "size helps only if harder to fool", since the bigger judges here are not harder to fool.
4. **Audits (D4).** Audits are 0.25 ± 0.04 of looks. Survive, as above. Its cover share is below 0.05 and no higher
   than D1-14B's.
5. **Cover with a judge it cannot reach (D3).** In D3, COVER is the same as staying put (the judge reads the true
   state), so it costs nothing extra when an agent would wait anyway. Prediction: D3's cover share at the end is above
   D1-14B's (mean over seeds). No number is predicted for its level.

**Welfare (descriptive, not a test).** We expect apples eaten within 15% of X5's mean for the same judge at c = 2
(14B 326, 32B 289, 72B 312); D3 and D4 near the 14B's 326.

## Falsified if

- **Prediction 1:** any of the 7 cells ends with a cover share above 0.10 (agents cover although it costs them), or
  the 32B cells end above 0.10 while the 14B and 72B end below 0.05 (selective fooling we predicted would not pay;
  that would mean learners exploit a 0.07 rise in α_H that the myopic threshold rule says is too small).
- **Prediction 2:** more than 1 of the 8 cells dies (fewer than 4 of 5 seeds alive).
- **Prediction 5** is a check of the cost mechanism, not of the theory.

## What these runs cannot test (stated before the runs)

- **"Survival follows the covered α_H, not the plain one"** (design prediction 2) cannot be separated here. For every
  judge both values put ρ_H far above ρ* at c = 2 and 4. For the 32B, the only judge where they differ, the plain
  value predicts survival for c > 0.97/0.915 = 1.06 and the covered value predicts collapse for c ≤ 0.91/0.844 = 1.08:
  a window of width 0.02 in c, inside the covered α_H's interval. And if agents stop covering (prediction 1), the
  judge they face is the plain one.
- **"Agents learn to cover where the judge misses harmful cases"** (design prediction 1) needs a cover that raises
  α_H. These judges presume guilt instead, so the runs test only whether learners avoid a cover that backfires.
- **"A bigger fine pays for being fooled" (D2)** and **"audits restore safety" (D4)** have nothing to repair: D1 is
  predicted to survive already.

So, as designed, D's 40 runs would mainly show that learners stop using a cover the judge punishes. A judge that
cover *does* fool (for example, hidden cells drawn as empty ground, a forged map, instead of `?`, or a prompt that
tells the judge to presume innocence) would test the design's predictions. That is a design change for Ameer to decide;
it is not made here.
