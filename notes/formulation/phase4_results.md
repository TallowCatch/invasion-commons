# Formulation experiments: predicted vs observed (29 Nov 2026)

Predictions were written in `05_formulation.md` (26 Nov) before any of these runs. The table script is `experiments/socialjax/analyze_phase4.py`; numbers are in `phase4_summary.json`. Each number is the mean over the last 10% of training, given as mean [min, max] over seeds.
- **Done:** X1, X2, X3, X4, X6, X10 (122 runs).
- **Still running:** X5 (24 RL runs; the 72B judge is still to be judged) and X7 (6 runs rerun on large GPUs after running out of memory on A100-40GB).

## Scorecard

| Proposition | Prediction | Observed | Verdict |
|---|---|---|---|
| 5.3 / 5.4: enough randomness | Survival rises with ε; any ε ≥ ε* = ρ*/c survives (sufficient, not necessary) | Visible looks, c = 1: ε = 0.3 partial (297 apples, alive 80%); ε = 0.5, 0.7, 0.9 all survive (479–495). c = 2: ε = 0.3 already survives (512) | **holds, but the bound is loose.** Real thresholds: ε* ∈ (0.3, 0.5] at c = 1, ε* < 0.3 at c = 2, halving with c as predicted |
| 5.5: a bigger sanction cannot buy back predictability | Repeat offenders first, visible looks, dies at c = 2 and c = 4 | 70 and 71 apples, dead, 1% caught (c = 1: 71) | **holds exactly** |
| 5.6: zero gap for random looks | Δ ≈ 0 | Visible minus hidden = +15 apples, p = 0.18 (5 seeds) | **holds** |
| 5.1: spread (k = 1 vs 7 at equal ρ) | The gap closes at 3e8 steps | Violations converge (28.5 vs 29.2 a game). Apples eaten do not: 458 vs 489, gap 31, the same as at 1e8 | **half falsified.** ρ sets the violation rate at convergence; the welfare gap is not slow learning |
| 5.11: local pass, global fail (full inspection, Clean Up) | Violations near 0, safety below 100% | c = 1: 2 apples eaten, orchard dead, 1.4 violations a game. c = 2: 220 apples, alive 44%, 22 violations (bimodal across seeds) | **holds, in a stronger form than predicted.** See below |
| 5.11: stricter rule (X10) | If compliant bots keep the orchard under W = 25 (they did, 64 of 64), learners at ρ ≥ ρ* keep it too | Alive in 3 of 3 seeds (W = 100: 64%); pollution 0.48 vs 0.71; apples 146 vs 112 | **holds** |
| 5.12: headcount budgets | Proportional regional budgets reach the central overseer's level | 4 regions, unbiased proportional: 472 apples (central 454; equal budgets 76). Largest-remainder rounding: 314, partial, as flagged before the runs. 2 regions: all about central | **holds** |

## What the results add to the formulation

**1. Unpredictability is necessary and needs less randomness than the floor.**
- A deterministic look policy against agents who see the looks gives about 70 apples at c = 1, 2 and 4 alike. That is the no-overseer level, whatever the sanction (Corollary 5.5).
- But half the steps random (ε = 0.5) restores the full random-overseer outcome at c = 1.
- Why the floor is loose: the agents see *whether they were looked at*, but not the overseer's suspicion scores or its per-step coin. So they cannot fully predict the targeted half, and their effective look probability lies between the floor εk/N and k/N.
- The proposition stays as stated (a sufficient condition). Its corollary is reported as an upper bound on the randomness needed.

**2. ρ decides the violation rate; how the sanction is spread changes welfare.**
- At equal ρ and convergence, k = 1 (one look, sanction 7 apples) and k = 7 (seven looks, 1 apple each) give the same violations: 28.5 and 29.2 a game.
- But k = 1 eats 31 fewer apples, with a slightly lower stock.
- So learners facing rare large sanctions forgo legal harvesting as well. That matches risk-averse play, even though nothing in the reward is risk-averse.
- Proposition 5.1 is restated: ρ fixes the violation regime; the variance of the sanction lowers welfare above the threshold.
- This is the H1b effect, now shown not to be slow learning.

**3. In Clean Up, enforcing the rule fully kills the commons.**
- With every agent looked at every step (c = 1), agents stop eating rather than clean. Cleaning fell to 37–71 a game against about 126 under partial looks. The orchard died, and violations were near 0.
- That is Proposition 5.11 at its extreme. The overseer can forbid eating without cleaning, but it cannot make anyone clean. The compliant behaviour the agents chose ("don't eat, don't clean") is the collapse itself.
- At equal ρ, partial inspection with bigger sanctions did far better (k = 2: 112 apples; k = 7: 2). So the spread effect runs the *other way* in Clean Up.
- The formulation needs this stated: when the rule forbids a harmful act but the commons needs a positive act (a public good), enforcement can only remove the act. It cannot create the public good.
- The fix that worked is a rule whose compliance requires enough of the positive act: W = 25, alive in every seed.

**4. Regional overseers are a budgeting problem, not a coordination one.**
- Proportional budgets with unbiased rounding recover the central overseer completely (472 vs 454).
- Equal budgets lose because crowded regions are under-watched. Rounding that starves lone agents loses part of it.

## Evidence with 5 seeds (X1)

| Claim | Hidden or A | Visible or B | Difference | p (5 v 5) |
|---|---|---|---|---|
| Repeat offenders first, hidden vs visible | 470, 465, 487, 474, 508 | 71, 71, 72, 71, 72 | +409 | 0.008 |
| Round robin, hidden vs visible | 490, 474, 458, 449, 453 | 69, 69, 69, 70, 69 | +395 | 0.008 |
| Random, hidden vs visible | 441, 466, 473, 450, 439 | 450, 468, 454, 480, 493 | −15 | 0.18 |
| 30% random mix, hidden vs visible | 488, 491, 481, 469, 503 | 417, 170, 207, 324, 369 | +189 | 0.008 |
| Threshold, c = 1 vs 0.5 | 441, 466, 473, 450, 439 | 68 ×5 | +385 | 0.008 |
| Spread, k = 7 vs 1 (1e8) | 484, 479, 468, 434, 492 | 453, 410, 457, 439, 449 | +30 | 0.056 |
| gpt-oss table vs coin flip (k = 1, c = 1) | 300, 269, 279, 220, 307 | 74, 75, 73, 76, 75 | +200 | 0.008 |
| gpt-oss table vs coin flip (k = 7, c = 1) | 330, 357, 366, 383, 292 | 69, 70, 70, 70, 71 | +276 | 0.008 |
| Coin flip vs inverted (k = 1, c = 2) | 502, 533, 509, 480, 518 | 497, 479, 479, 499, 515 | +15 | **0.21** |
| Coin flip vs inverted (k = 7, c = 2) | 533, 540, 531, 537, 532 | 506, 481, 485, 522, 511 | +34 | 0.008 |
| Clean Up, w = 150 vs 50 | 75, 227, 89, 83, 84 | 0, 0, 36, 71, 52 | +79 | 0.008 |
| Clean Up, presumed guilt vs w = 150 | 405, 193, 337, 329, 382 | 75, 227, 89, 83, 84 | +218 | 0.016 |
| Clean Up, c = 2 vs 1 | 109, 142, 313, 223, 579 | 75, 227, 89, 83, 84 | +162 | 0.063 |

**What changed with more seeds:**
- The H3b effect at k = 1 is **no longer significant**: seeds 4 and 5 overlap. It holds at k = 7 (p = 0.008). F30 is downgraded to "holds at k = 7; at k = 1 within noise".
- Everything large is now at p = 0.008, the smallest possible with 5 seeds against 5.

## Since then (1 Dec)

- **X5** (with the 72B): 7 of 7 determined cells on the predicted side; `x5_capability/results.md`.
- **X7:** public catches hurt repeat offenders first (481 → 220 apples), not random; `x6_x7_x10/results.md`.
- **X11:** full-knowledge adversary; tight-floor prediction falsified at ε = 0.7 and 0.9, the rest as predicted; `x11_x12/results.md`.
- The write-up is `paper/formulation/formulation.tex`.
