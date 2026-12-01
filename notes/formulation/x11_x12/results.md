# X11 and X12: results

Predictions: `predictions.md` (30 Nov, before any code or run). Deviations: `deviations.md`. Tables:
`experiments/socialjax/analyze_x11_x12.py`; numbers in `summary.json`. Every number is the mean over the last 10% of
training per run, then over seeds.

## X11: full-knowledge adversary (done, 1 Dec 2026; job 38979569, 24 runs)

Agents see their own looks and the overseer's targeting state: whether they are in the repeat-offenders-first target
set for the next step, and their own suspicion. Only the per-step coin of the mixed chooser stays hidden.

| arm | floor ρ = εc | predicted | apples (seeds) | alive (seeds) | share caught | looks visible only | verdict |
|---|---|---|---|---|---|---|---|
| c = 1, ε = 0.5 | 0.50 | dies | 72 (72, 73, 72) | 0.00 | 0.15 | 495, alive 1.00 | as predicted |
| c = 1, ε = 0.7 | 0.70 | dies | 308 (433, 243, 250) | 0.57 (1.00, 0.52, 0.20) | 0.23 | 479, alive 1.00 | **wrong side** (partial) |
| c = 1, ε = 0.9 | 0.90 | dies (marginal) | 483 (491, 479, 479) | 1.00 | 0.28 | 480, alive 1.00 | **wrong side** |
| c = 1, random | 1.00 | survives, unchanged | 481 (479, 508, 456) | 1.00 | 0.29 | 469, alive 1.00 | as predicted (+12, p = 0.45) |
| c = 1, repeat offenders | 0 | dies | 69 | 0.00 | 0.00 | 71, alive 0 | as predicted |
| c = 2, ε = 0.3 | 0.60 | dies | 75 (74, 76, 74) | 0.00 | 0.09 | 512, alive 1.00 | as predicted |
| c = 2, ε = 0.5 | 1.00 | survives | 527 | 1.00 | 0.22 | 524, alive 1.00 | as predicted |
| c = 2, ε = 0.7 | 1.40 | survives | 518 | 1.00 | 0.27 | 522, alive 1.00 | as predicted |

**Verdict against the rule written before the runs: falsified as stated.** Two of the six determined arms (ε = 0.7 and
ε = 0.9 at c = 1) landed on the wrong side. The rule said two or more wrong arms falsifies.

**What did hold.**
- Knowing the targeting state turns survivors into collapses. ε = 0.5 at c = 1 goes from 495 apples to 72. ε = 0.3 at
  c = 2 goes from 512 to 75. Both are the no-overseer level. (3 seeds against 3, so the smallest possible p is 0.10;
  every seed is on the same side.)
- Random looks lose nothing to full knowledge (481 vs 469, p = 0.45). This is the zero-gap claim of Proposition 2,
  now against the strongest adversary we model.
- The direction and the halving with c are right. At c = 2, ε = 0.3 dies and ε = 0.5 survives, so ε* ∈ (0.3, 0.5],
  against the predicted (0.46, 0.49].

**What failed, and why (a reading made after the runs).**
- The floor εc assumes agents dodge every targeted look. They did not. The share of violations caught is 0.29 under
  random looks. At ε = 0.5 it falls to 0.15, which is the floor. At ε = 0.7 it is 0.23 (floor 0.20). At ε = 0.9 it
  is 0.28, the same as random: the learners did not exploit a 10% targeted share at all.
- So the floor is reached only when the targeted share is large enough to be worth learning to dodge.
- Measured sanction: take ρ_eff = c × (share caught) / (2/7). This sorts every arm. ρ_eff ≤ 0.62 dies (0.52, 0.62).
  0.80 is partial (one seed of three alive throughout). ρ_eff ≥ 1.00 survives (1.00, 1.00, 1.52, 1.92). The
  threshold is therefore in (0.80, 1.00], which contains the X5 band (0.91, 0.97].
- **This reading is post hoc.** Share caught is endogenous: violators choose when to violate. It is consistent with
  Proposition 1's threshold acting on the realised sanction, not a test of it.

**Learning curves (added 1 Dec, `paper/formulation/fig_curves_gg.pdf`).** At ε = 0.7 (c = 1) two of three runs
were still improving at 1e8 steps: orchard alive 0.40 → 0.52 and 0.11 → 0.20 from the second-last to the last 10%
of training (apples 222 → 243, 223 → 250). So its partial survival is not converged and is drifting towards survival,
which strengthens the reading below. ε = 0.9, random and the public-catch arms are flat over the last 20%. Next:
ε = 0.7 at 3e8 steps or more seeds.

**Frontier (`paper/formulation/fig_frontier_gg.pdf`).** Ordinary welfare (looks hidden) differs by less than the seed
range across all policies (454–487). Worst-case welfare over the adversaries tested separates them: ε = 0.9 480,
random 439 (its worst case is public catches), ε = 0.7 308, ε = 0.3 297 (full knowledge not run, so optimistic),
round robin 69, ε = 0.5 72, repeat offenders first 69. Non-dominated: ε = 0.9, ε = 0.7, ε = 0.3; random is within
noise of ε = 0.9.

**Change to the formulation.**
- Proposition 2's floor ρ ≥ ε(k/N)(1 − α)F is the right bound against a full-knowledge best responder. Learned agents
  approach it only when the targeted share is large (here 1 − ε ≥ 0.5).
- The corollary ε* = ρ*/c is an upper bound on the randomness needed, now confirmed against the strongest adversary
  at c = 2. It is not a prediction of where learners collapse at c = 1.
- Practical rule: against an adversary that may know the protocol, use ε ≥ ρ*/c. That held in every arm here.

## Oracle bots: the worst case is real (1 Dec 2026)

- **What:** `experiments/socialjax/run_oracle_bots.py`; figure `paper/formulation/fig_oracle_gg.pdf`.
  - Seven `dodger` bots with full knowledge; 20 episodes per arm.
  - Each bot breaks the rule exactly when its chance of a look makes the expected fine smaller than the apple it gains.
- **Prediction:** committed in `../06_direction_plan.md` before running.
- **Result: all 11 arms as predicted, every episode the same way.**
  - c = 1: the orchard dies at ε = 0, 0.3, 0.5, 0.7, 0.9 and survives with random looks.
  - c = 2: ε = 0 and 0.3 die; ε = 0.5, 0.7 and random survive.
- **The bots dodged exactly as designed.** At c = 1, the chance of a look at the moment of a violation was ε·2/7: 0.086,
  0.143, 0.200, 0.257. So they broke the rule only when they were not on the suspect list.
- **Against the learners (X11):** at c = 1, ε = 0.7 and 0.9, the learners kept the orchard alive (57% and 100%) where
  the oracle bots destroyed it. At c = 2 the two agree.
- **What it means:**
  - Proposition 2's floor is attainable: a perfect best responder reaches it.
  - The X11 gap belongs to learning, not to a loose bound.
  - Learned agents fall short of the worst case that AI-control analysis assumes. That is finding 2 of the plan.

## X12: optimised overseer (running)

- The CEM driver (job 38979616) started on 1 Dec 00:37 UTC. It runs the three modes in parallel, 8 candidates each.
- At 16:00 UTC on 1 Dec, generation 1 had 11 of 24 candidate runs done (array 38983906, 8 at a time).
- 5 generations, then 27 validation runs. Each generation takes about 15 minutes of GPU time per run; the CREATE queue
  sets the pace.
