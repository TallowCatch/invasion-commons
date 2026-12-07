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

## B: the 51 runs queued 1 Dec (finding 2 firmed up; analysed 7 Dec 2026)

- **What ran.**
  - 38996461: full knowledge, ε = 0.7 and 0.9 at c = 1, seeds 4–10 (now 10 runs each).
  - 38996462: ε = 0.7, c = 1, full knowledge at 3e8 steps (`FKL_`, seeds 1–3, 1,171 PPO updates).
  - 38996463: the other arms to 5 runs (`FK_` other arms, `OS_` looks hidden, `WS_` looks visible, `PC_` public catches).
  - Every run finished (390 or 1,171 updates); none failed.
- **Prefixes**, from `formulation_runs.py` and `decentralised_runs.py`:
  - `FK_`: agents see their looks and the targeting state (X11);
  - `FKL_`: the same at 3e8 steps;
  - `OS_`: looks hidden;
  - `WS_`: agents see their own looks;
  - `PC_`: catches public (X7).
- **Script:** `experiments/socialjax/analyze_bc_results.py`; numbers in `bc_summary.json`.
- **Tests:** exact two-sided permutation test on the difference in means; Hedges' g; 95% bootstrap interval for the
  difference.

### X11 at full size

| arm (full knowledge) | predicted | apples, mean (range) | orchard alive, mean (range) | runs | verdict |
|---|---|---|---|---|---|
| c = 1, ε = 0.5 | dies | 73 (72–74) | 0.00 | 5 | as predicted |
| c = 1, ε = 0.7 | dies | 268 (107–433) | 0.53 (0.00–1.00) | 10 | **wrong side** (partial) |
| c = 1, ε = 0.7, **3e8 steps** | dies | **473 (467–483)** | **1.00** | 3 | **wrong side** |
| c = 1, ε = 0.9 | dies (marginal) | 484 (471–502) | 1.00 | 10 | **wrong side** |
| c = 1, random | survives, unchanged | 471 (442–508); looks visible only 469, p = 0.86 | 1.00 | 5 | as predicted |
| c = 1, repeat offenders | dies | 69 | 0.00 | 5 | as predicted |
| c = 2, ε = 0.3 | dies | 75 (74–76) | 0.00 | 5 | as predicted |
| c = 2, ε = 0.5 | survives | 521 (510–531) | 1.00 | 5 | as predicted |
| c = 2, ε = 0.7 | survives | 516 (511–523) | 1.00 | 5 | as predicted |

**Scoring the X11 prediction** (`predictions.md`, 30 Nov). It is still **falsified as stated**: the same two
determined arms (ε = 0.7 and 0.9 at c = 1) are on the wrong side, now with 10 runs each. More training moves
ε = 0.7 further to the wrong side. Every other arm holds at 5 runs, every run on the predicted side.

**Effect sizes.**
- **ε = 0.7 against ε = 0.9** (full knowledge, 10 runs each): 268 against 484 apples.
  - Difference −216, 95% interval [−277, −156], Hedges' g = −2.8, p < 10⁻⁴.
- **ε = 0.7, knowing the targeting against seeing only the looks** (10 against 5 runs): 268 against 478 apples.
  - Difference −209 [−271, −151], p = 0.001.
  - The full-knowledge effect at ε = 0.7 is real at 1e8 steps.
- **ε = 0.9, knowing the targeting against seeing only the looks:** 484 against 477 apples, difference +7 [−11, +26],
  p = 0.42.
  - Against hidden looks: 487, p = 0.77.
  - At ε = 0.9 knowing the targeting changes nothing measurable.
- **Knowledge pays only for large targeted shares; c = 2 and smaller ε at c = 1** (5 against 5 runs each):
  - ε = 0.5 at c = 1: −414 apples (p = 0.008, the smallest possible with 5 against 5).
  - ε = 0.3 at c = 2: −435 apples (p = 0.008).

**Had ε = 0.7 converged at 1e8 steps? No.**
- **Still improving: 7 of 10 runs.** Orchard-alive share rose by 0.04–0.12 from the 9th to the 10th tenth of
  training. 1 run was already alive throughout. 2 sat at the dead state (alive ≤ 0.02, apples still creeping up
  130 → 140 in one).
- **Share of violations caught: 0.21–0.24.** That is between the floor ε·(2/7) = 0.20 and random looks (0.286).
  The learners dodge part of the targeted share, not all of it.
- **The 3e8 runs.** All three keep the orchard in every episode at the end, with 467–483 apples, the random-looks level.
  - They first held it (9-update mean ≥ 0.95) at 109M, 49M and 61M steps.
  - Share caught 0.26–0.27, close to random. With longer training the learners dodge *less*, not more.
- **Caveat on the 3e8 runs.** The learning rate is annealed linearly over the whole run (`ANNEAL_LR = True` in
  `train_ippo_overseer.py`). So a 3e8 run is not a 1e8 run continued: at 1e8 steps its learning rate is still two thirds
  of the start. "Longer training" and "slower annealing" are confounded. Only 3 runs; p = 0.007 against the 10 runs
  at 1e8, difference +204 [+143, +265].

**What finding 2 now says.**
- Oracle bots with the same information destroy the orchard at ε = 0.7 and 0.9 (c = 1) in 20 of 20 episodes each (F39).
- Learners keep it:
  - at ε = 0.9, in 10 of 10 runs;
  - at ε = 0.7, in 6 of 10 runs at 1e8 steps (alive at least half the time) and 3 of 3 at 3e8.
- The gap between the worst case and learned agents is therefore not a transient of short training. In this setting
  it widens with training. Learned agents fall short of the best response that AI-control analysis assumes.
- At c = 2 the two agree. When the targeted share is large (ε ≤ 0.5 at c = 1) learners reach the floor too.
- **Figure:** `paper/formulation/fig_oracle_gg.pdf`:
  - (a, b) ε sweep at F = 1 and 2: oracle bots, learners (1e8 and 3e8), predicted ε* band;
  - (c) the ε = 0.7 learning curves, 1e8 against 3e8.

**Literature for the reading.** The security-games literature already separates a perfectly rational attacker
from real ones:
- Pita et al. 2010 (*Robust solutions to Stackelberg games*, AIJ 174(15)) show human followers deviate from the best
  response, so strategies optimised against a rational follower can be fragile. They build strategies robust to
  near-optimal responses (COBRA).
- Nguyen et al. 2013 (AAAI) fit a behavioural model (SUQR) that predicts human attackers better than perfect
  rationality.

Our point is the AI-specific counterpart: RL learners also fall short of the best response. A defender that relies on
that shortfall is exposed if the agents get better at best-responding (an LLM that reasons about the protocol, plan E).

## X12: optimised overseer (done; analysed 7 Dec 2026)

- **Search:** CEM driver 38979616, 1–5 Dec. 5 rounds × 8 candidates × 3 modes = 120 runs at 5e7 steps, one seed
  per candidate (seed = round number). No candidate failed.
- **Validation:** job 39065449, 27 runs at 1e8 steps, 3 seeds per cell.
- **Data:** `results/x12_cem/` (git-ignored), `paper/formulation/fig_x12_search.csv`, `fig_x12_valid.csv`.
- **Policy family:** score = a × suspicion + b × time since last look, both scaled to [0, 1]; k = 2 looks drawn
  from softmax(score / τ).
  - Only a/τ and b/τ matter (`deviations.md` C3), so the table also gives these "effective weights".
  - Suspicion is scaled by 0.05 per catch, so one recent catch adds only 0.05 × a/τ to an agent's score.

### The search, round by round

| mode searched against | mean of best 3, rounds 1–5 (apples) | collapsed candidates (< 150 apples), rounds 1–5 | final (a, b, τ) | effective a/τ, b/τ |
|---|---|---|---|---|
| agents see nothing (hidden) | 463, 475, 465, 456, 468 | 0, 0, 0, 0, 0 | 2.41, −0.74, 0.29 | 8.4, −2.6 |
| agents see their looks (visible) | 433, 454, 429, 427, 449 | 5, 0, 0, 0, 0 | 6.75, 1.94, 25.5 | 0.26, 0.08 |
| agents know the targeting (full) | 391, 425, 420, 418, 466 | 5, 2, 0, 0, 0 | 13.0, −2.14, 3.99 | 3.3, −0.54 |

**What the search did.**
- Against agents that can see (visible, full), the first round's wide sampling hit many near-deterministic policies,
  and 5 of 8 candidates collapsed to the no-overseer level (about 70 apples). From round 2 on, the search moved to
  high temperatures (log τ ≈ 3.2 visible, ≈ 1.4 full) and almost nothing collapsed again.
- Against hidden agents nothing ever collapsed. Every policy in the family is within noise in hidden mode.
- **The objective did not keep improving after round 2 in any mode.**
  - Within a round, candidates spread over 60–110 apples. One run per candidate has a seed spread of about ±20 apples.
  - So beyond "avoid the collapsing region", rounds 3–5 mostly wandered on a flat plateau. The full mode's round-5
    jump (418 → 466) is within the seed-to-seed change between rounds (each round uses a new seed).
- **Identifiability.** Where the temperature is high, a and b are not identified: the visible-mode a drifts from 0
  to 6.8 with no effect. In full mode a has a large spread (sd 4.6–11.6 after rounds 3–5). Only τ (and in full mode b)
  settled.
- **Figure:** `paper/formulation/fig_x12_search_gg.pdf`: (a, b, log τ) per round, one line per adversary, plus the
  objective.

### What each policy does, in plain words

Look chances were computed along the overseer's own look process with no catches (`look_profile` in the script;
exact Plackett-Luce inclusion; 19,000 steps). Random looks give every agent 2/7 = 0.286 at every step.

- **Tuned against agents that see nothing: "keep watching whoever you just watched, and whoever was just caught".**
  - An agent looked at last step has a 0.38 chance of another look.
  - One left alone for 20 steps has 0.04.
  - One just caught has 0.39.
  - Look chances spread widely (sd 0.14 across agent-steps; 5–95%: 0.04–0.46). 40% of agent-steps are below the
    chance at which an oracle bot cheats (0.285).
  - In plain words, a sticky, targeted policy. It works only because the agents cannot see it.
- **Tuned against agents that see their looks: random.**
  - τ = 25 flattens the score. Look chances stay between 0.28 and 0.29 (sd 0.003).
  - The values of a and b mean nothing at this temperature.
- **Tuned against agents that know the targeting: mostly random, slightly targeted.**
  - Just looked at: 0.30. Just caught: 0.32. Left alone for 20 steps: 0.20.
  - Sd 0.021 (one seventh of the hidden-tuned policy's); 5–95%: 0.24–0.31; minimum 0.19.
  - Its floor is the same as a mixed chooser with ε ≈ 0.66: min chance / (2/7).
  - 15% of agent-steps are below ρ* × 2/7 ≈ 0.266, where a best responder at c = 1 would gain by violating. 39% are
    below the oracle bot's cheat line.

### Cross-validation (3 × 3, 1e8 steps, 3 seeds per cell)

| policy tuned against ↓ / agents trained ... → | see nothing | see their looks | know the targeting | gap, ordinary − worst |
|---|---|---|---|---|
| see nothing | 476 (457–485), alive 1.00 | **88 (87–89), alive 0** | **89 (87–92), alive 0** | **388** |
| see their looks | 472 (454–483), alive 1.00 | 467 (444–487), alive 1.00 | 472 (453–483), alive 1.00 | 6 |
| know the targeting | 475 (467–487), alive 1.00 | 467 (448–487), alive 1.00 | 466 (454–483), alive 1.00 | 10 |

- **Brittle.** The hidden-tuned policy collapses to the no-overseer level as soon as agents see their looks: 6 of 6
  runs dead, 87–92 apples. Share caught falls from 0.29 to 0.11–0.12. The agents learn that a long-unwatched agent is
  almost never looked at, and violate then.
  - Gap 388 apples, 95% interval [368, 397].
  - The permutation p is 0.10 only because 3 against 3 runs cannot go lower; all six runs are separated by more than
    350 apples.
- **Robust.** The visible-tuned and full-tuned policies survive in all three modes (18 of 18 runs, 444–487 apples).
  - Full-tuned gap: +10 apples against full knowledge [−8, +26], +8 against visible looks [−11, +28]; p = 0.4 each.
  - Visible-tuned gap: 0 and +6.
- **No cost in ordinary welfare.** With looks hidden the three policies give 476, 472 and 475 apples.
  - The hidden-tuned targeting buys +3 over the near-random visible-tuned policy [−16, +22], p = 0.5.
- **Frontier:** `paper/formulation/fig_x12_frontier_gg.pdf`.
  - The two robust searched policies sit with ε = 0.9 and random at the top: worst case 466–467 against 477 and 446.
  - The hidden-tuned policy sits with the predictable policies at the bottom.
  - The searched policies were not tested against public catches. Random's worst case (446) comes from public
    catches, so the comparison favours the searched policies slightly.

### Scoring the X12 predictions (`predictions.md`, 30 Nov)

| prediction | result | verdict |
|---|---|---|
| 1. Hidden looks: a targeted optimum (a > 0, finite τ), welfare ≥ best fixed policy (487) within noise | a = 2.4, τ = 0.29: targeted (look-chance sd 0.14). Welfare 476 (457–485), within the fixed policies' range (454–487) | **held on the form; the welfare gain is not shown** (see the falsifier below) |
| 2. Visible looks: substantial randomness; welfare about 480–495; safety 1 | τ = 25.5, effectively random; 467 (444–487); alive 1.00 | **held**, welfare about 13 apples below the predicted band, within the seed range |
| 3. Full knowledge: close to random; welfare about the random level (454–470) | mostly random with mild targeting (sd 0.021 against 0.141 hidden-tuned); 466 | **held** (near random in effect, though a and b look large) |
| 4a. Hidden-tuned policy loses heavily when agents can see (Δ > 200) | Δ = 388 (visible), 387 (full) | **held** |
| 4b. Full-tuned policy Δ ≈ 0, at little or no cost in ordinary welfare | Δ = +8 / +10 (intervals include 0); ordinary 475 vs 476 | **held** |

**Falsifiers.**
- **"The hidden-mode optimum is no better than random": triggered, weakly.**
  - Against the random-looks baseline (`B_random`, 5 runs) the hidden-tuned policy gains +22 apples [+2, +39],
    p = 0.09 (3 against 5).
  - The near-random full-tuned policy gains the same +22 (p = 0.09). So the gain is not from targeting. It is most
    likely the different seeds and run batch.
  - Against the visible-tuned policy, trained with the same seeds, it gains +3 (p = 0.5).
  - Honest reading: in hidden mode targeting buys nothing measurable here. This matches every earlier fixed-policy
    result: ordinary welfare 454–487 across all policies.
- **"The full-knowledge optimum is strongly targeted yet survives": not triggered.** Its weights look large, but in
  effect it is mildly targeted (look chance 0.19–0.32). See the next part: it is still more targeted than
  Proposition 2 can certify.
- **"Full-knowledge optimum Δ > 50 apples": not triggered** (Δ = 10).

### Does Proposition 2 predict a partly targeted optimum that is robust? Not quite: flag

- **What Proposition 2 says** (`formulation.tex`, "Visible looks must be random"): against a best responder the
  sanction is at least the floor, ρ ≥ min chance of a look × (1 − α)F. For a policy whose least-watched agent has
  look chance p_min, that is ρ ≥ (p_min / (2/7)) × c.
- **For the full-tuned policy** p_min ≈ 0.19, so ρ ≥ 0.66 at c = 1. That is below ρ* ∈ (0.91, 0.97].
- **So the proposition does not certify this policy.** A best responder would profit in the 15% of agent-steps with
  look chance below 0.266. The oracle-bot evidence (F39) says such best responders exist: the mixed chooser with
  ε = 0.7 (floor 0.70) is destroyed by them.
- **Why it survives anyway: finding 2 again.** The learners do not exploit small, short dips in the look chance, just
  as they do not exploit ε = 0.9 and, with training, ε = 0.7.
- **Its robustness is robustness against learners, not against the worst case.**
  - The search optimised against learned agents. So it found a policy that is only as safe as the learners are
    weak.
  - This is the gap Pita et al. 2010 warn about, seen from the defender's side.
  - The proposition stays true (it is a sufficient condition). But the claim "the optimum against the strongest
    adversary is random" holds only for the strongest *learned* adversary, and only approximately.
- **Test that would settle it (not run; outside B and C):** the oracle bots (`run_oracle_bots.py`) against the
  full-tuned softmax policy. Prediction from the floor: they collapse it at c = 1.

### Literature behind the reading (verified 7 Dec by web search)

- **Griffin, Thomson, Shlegeris & Abate, *Games for AI Control: Models of Safety Evaluations of AI Deployment
  Protocols*** (arXiv:2409.07985, 2024; IASEAI 2026).
  - They parameterise Trusted Monitoring protocols by audit and defer rates and find Pareto-optimal protocols.
  - The safety–usefulness frontier is traced against a red team that best-responds knowing the protocol.
  - Randomised (mixed) protocols make up most of the frontier in some settings, not all.
  - X12 is the same move in a multi-agent commons: a searched protocol family; ordinary against worst-case welfare.
  - The difference: our adversaries are learners, not best responders, and the search found that this matters.
- **Pita et al. 2008, *Deployed ARMOR Protection*** (AAMAS 2008, industry track).
  - They randomise checkpoints and patrols because attackers observe the schedule over time.
  - The randomisation is weighted, not uniform: their DOBSS schedules beat uniform random ones.
- **Korzhyk, Yin, Kiekintveld, Conitzer & Tambe 2011, *Stackelberg vs. Nash in Security Games*** (JAIR 41).
  - Security games assume a defender that commits to a randomised strategy and an attacker that observes it.
  - Equal coverage of all targets is optimal only when the targets are interchangeable.
  - Our agents are symmetric but their histories are not, so a slightly non-uniform optimum is not surprising. Its
    survival, though, relies on the learners' shortfall, as above.
- **Pita, Jain, Tambe, Ordóñez & Kraus 2010** (AIJ 174(15)) and **Nguyen et al. 2013** (AAAI): bounded-rational
  attackers deviate from the best response (see finding 2 above).

**In Ameer's reading matrix, relevant and still "To read" (7 Dec):**
- Greenblatt et al. 2024, *AI Control*;
- *Multi-Agent AI Control: Distributed Attacks Hamper Per-Instance Monitors* (2026);
- Gans & Holden 2026, *When Does Randomized Oversight Align AI Agents That Can Conceal?*;
- *Blindfold: Keeping the Audit Coin Secret from LLM Agents* (2026);
- *Deep RL for Green Security Games with Real-Time Information* (2019);
- Vinitsky et al. 2023, public sanctions;
- Parisi et al. 2024, *Monitored MDPs*.

Not in the matrix yet:
- Griffin et al. 2024;
- Pita et al. 2008 and 2010;
- Korzhyk et al. 2011;
- Nguyen et al. 2013.

## Oracle bots against the X12 optima (7 Dec 2026; prediction in `predictions.md`, committed first as 930b6e4)

Seven full-knowledge `dodger` bots (as F39), k = 2, c = 1 (P = 3.5 apples per catch, so a bot violates when its exact
look chance is below 0.2854), 20 episodes per arm. Runner `experiments/socialjax/run_oracle_vs_x12.py`; output
`results/runs/socialjax_oracle_vs_x12/`.

| Look policy | Oracle bots: orchard alive at end | apples | violations | look chance at a violation | Restrained bots |
|---|---|---|---|---|---|
| X12 hidden-mode optimum | **0 of 20** (alive 6% of steps) | 69 | 28.1 | 0.158 | alive 20 of 20, 498 |
| X12 visible-mode optimum (τ = 25.5) | **0 of 20** (5%) | 69 | 28.5 | 0.284 | alive 20 of 20, 498 |
| X12 full-mode optimum | **0 of 20** (6%) | 69 | 28.6 | 0.262 | alive 20 of 20, 498 |
| Uniform random (control) | 20 of 20 | 498 | 2.1 | 0.243 | alive 20 of 20, 498 |

**Predictions: 4 of 4 held; the falsifier (full-mode optimum alive in at least half the episodes) did not fire.**
- **Full-mode optimum.** Learners never broke it (466–475 apples in every mode). Best responders break it every
  time: they violate only at steps where their look chance is below the threshold (mean 0.262 at a violation).
- **Visible-mode optimum.** It is random in practice (look chances 0.28–0.29), but not exactly uniform. That is
  enough: at c = 1, uniform random (2/7 = 0.2857) sits a hair above the 0.2854 threshold, so any spread puts some
  agent below it at every step. The bots violate at a look chance of 0.284.
- **Restrained bots and random looks** keep the orchard everywhere, as in F39.

**What it means.**
- An overseer searched against learning agents is only as safe as those agents are weak: every X12 optimum survives
  learners and collapses against the worst case.
- Near the threshold only exact uniform randomisation is safe against a best responder. That is Proposition 2's floor,
  with no slack.
- The search score against learners hides the worst-case gap (finding 2). Plan C's frontier should report each
  policy's floor ε_eff(k/N)c alongside its welfare against learners.

**Code fix made for this run.** `DecentralisedOverseer.check_prob` passed a traced budget to
`plackett_luce_inclusion`, which needs a Python int, so the softmax chooser's exact look chance failed under jit. It now
uses a static copy of the per-region budget (`base_static`). No earlier run used this path: the trainer's reveal_state
uses the static k, and the 9 look-probability tests pass.
