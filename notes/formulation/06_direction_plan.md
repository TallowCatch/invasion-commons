# The plan from 1 Dec 2026: A to E (read this first)

**The question.** When can a weak, budget-limited overseer keep self-interested learning agents from destroying a
shared resource? Weak here means it can look at only a few agents, its judge makes mistakes, and it can only fine
after the fact. What breaks it, and what does not?

**What we claim.** The contribution is four findings specific to AI, plus the formal model (the Budgeted Oversight
Game, `paper/formulation/formulation.tex`). The deterrence-style results are known from other fields and stay only as
sanity checks:
- the threshold on the expected fine;
- "randomise against observers";
- budgets by headcount.

**The four findings:**
1. **Blind spots.** Agents put their violations where the judge cannot see. So what makes a judge capable is how
   often it misses the *harmful* cases, not its size or average accuracy.
2. **Worst case vs learned agents.** Learned agents fall short of the worst case that AI-control analysis assumes.
3. **Communication.** Agents sharing information (who got caught) can defeat a predictable overseer.
4. **Rules vs safety.** Every agent can follow the rules while the shared resource still dies.

**Rules of the work:**
- Predictions are written before every run.
- Every choice is backed by verified literature.
- Nothing outside A to E without a decision recorded here.
- Trackers are updated after every result (`notes/claude_audit_20261005/README.md`, checklist).

## Status board

| | Work | Status (update here) |
|---|---|---|
| A | Reframe the paper around the four findings | to do |
| B | Firm up the four findings | **done for findings 2 and 3 (7 Dec; 51 runs, none failed).** Finding 2: learners keep the orchard where oracle bots kill it at ε = 0.9 (10 of 10 runs) and ε = 0.7 (6 of 10 at 1e8 steps, 7 of 10 still improving; 3 of 3 at 3e8); the gap widens with training (F40). Finding 3: public catches cut repeat offenders first from 481 to 208 apples (5 v 5, p = 0.008, g = −9.1), random unchanged (446 vs 454, p = 0.68). Figure `fig_oracle_gg.pdf` (ε sweep) |
| C | Optimised overseer (X12) | **done (7 Dec; 120 search + 27 validation runs).** Tuned against blind agents: sticky and targeted, collapses to 88–89 apples once agents see (6 of 6 runs dead). Tuned against seeing or knowing agents: (near) random, survives everywhere (18 of 18 runs, gap ≤ 10 apples). 4 of 4 predictions held on direction; the hidden-mode gain over random not shown. Flag: the full-knowledge optimum has a look-chance floor of 0.19 (ε-equivalent 0.66), which Prop. 2 cannot certify; it survives because learners fall short (F41). Validation at 3 runs per cell, not the 5 planned; **oracle bots vs X12 optima (7 Dec): all three collapse 20/20, only uniform random survives (F42)** |
| D | A judge agents can fool | **covered judges fitted (7 Dec): cover does not fool the 14B or 72B on harmful cases (miss 0.09→0.08, 0.12→0.09; n = 400 each) and fools the 32B a little (0.09→0.16); all three presume guilt when cells are hidden (false alarms on honest eats 0→0.31–0.40), so cover backfires.** Predictions committed (learners stop covering; all 8 cells survive). **Decision (7 Dec, Ameer): run D1 only (15 runs, job 39119695) to check learners drop a cover that backfires; redesign the cover as a forgery that makes violations look legal (branch `claude/d-forged`, in progress), then 3 forged judge jobs before any new RL runs.** D2–D4 (25 runs) held. **Forged cover built and tested (7 Dec, 83d4d22):** a violation's record draws 3 − n apples on empty counted cells so it shows 3; legal records and the prompt unchanged. Predicted forged harmful miss ≥ 0.85 for 14B/32B/72B (collapse at c = 2 above 0.545; audits need q ≈ 0.46); immunity control table needs no judging. Forged judge jobs submitted 7 Dec: 14B 39120220, 32B 39120221, 72B 39120222 (clone `invasion-commons-dforged`, output `notes/formulation/d_fooling/forged/judge`). **Forged judges fitted (7 Dec, morning): forgery fools all three (harmful miss 0.09–0.12 → 0.97–1.00; false alarms unchanged; 4 of 4 judge predictions held).** Learner predictions committed (c1b671e); 30 forged RL runs submitted as 39128719 (DF1 3 judges, DF4 audits 0.25/0.5, DFI immunity). |
| E | LLM agents (Willis et al. commons) | after D |

## Exactly what we will do (deliverables, 1 Dec)

**Finding 1: blind spots**
- Experiment: done (X5 Qwen 3B–72B, gpt-oss real / coin / inverted). No new runs.
- Diagram 1: blind-spot heatmaps, judge misses → where agents violate → outcome (`fig_blindspot_gg.pdf`, done).
- Diagram 2: one line across all 9 judges. x = harmful-case miss rate, y = share of violations that are harmful, plus survival.
- Literature: Greenblatt et al. 2023 (attacks aim at monitor weaknesses); Engels et al. (capability on a common axis).

**Finding 2: worst case vs learned agents**
- Experiment: oracle bots = the existing `dodger` bot with full knowledge (`reveal_state`). It sees its exact chance of
  a look and cheats when the expected fine is below the apple it gains.
- Experiment: the 51 queued runs (ε = 0.7 and 0.9 to 10 runs; others to 5; ε = 0.7 at 3e8 steps).
- Diagram: ε sweep with three curves (oracle bots, learners, predicted ε* line); the gap is the finding.
- Literature: Griffin et al. 2024 (worst-case red team; safety vs usefulness frontier).

**Finding 3: communication**
- Experiment: X7 + queued runs; repeated with chatting LLM agents in E.
- Diagram: 2×2 interaction plot, catches private/public × predictable/random.
- Literature: Vinitsky et al. 2023 (public sanction logs); Willis et al. 2025.

**Finding 4: rules vs safety**
- Experiment: done (Clean Up X4, X10, compliant bots).
- Diagram: one dot per run, x = rule compliance, y = orchard survival.
- Literature: Leibo et al. 2017; Perolat et al. 2017 (sustainability metric).

**C: optimised overseer (X12)**
- Experiment: running; final check at 5 runs per cell.
- Diagram 1: frontier with the optimised policies added.
- Diagram 2: search convergence, (a, b, temperature) per round, one line per adversary.
- Literature: Griffin et al. 2024 (searched protocol parameters).

**D: judge agents can fool (RL)**
- Experiment: a learned cover action; Qwen 14B/32B/72B asked about plain and covered situations; an audit arm; about 40 runs.
- Diagram 1: cover rate over training.
- Diagram 2: survival vs the covered harmful miss rate.
- Diagram 3: fooled rate vs judge size.
- Literature: Greenblatt et al. 2023 (untrusted monitoring); Baker et al. 2025 on hiding from monitors (verify before citing).

**E: LLM agents, with a truly live judge**
- Experiment: Willis et al. commons with the budgeted overseer, open models on CREATE, about 20 games per arm. LLM agents
  write text the LLM judge reads live, so they can really try to deceive it.
- Diagram: the four finding diagrams redrawn for LLM agents next to RL; judge catch rate vs deception attempts.
- Literature: Willis et al. 2025.

**E2: BazaarBench (with Yali's group)**
- Experiment: live overseer with a token budget (1 vs 10 units), delist or freeze.
- Diagram 1: catch rate vs token budget (offline: 6–8% vs 49–62%).
- Diagram 2: trader behaviour over days, with and without the overseer.
- Literature: the BazaarBench paper.

**Order:** oracle bots → D → X12 results as they land → E (Willis) → BazaarBench.

### Prediction committed before the oracle-bot runs (1 Dec)

- **Setup:** dodger bots with full knowledge (`reveal_checks` + `reveal_state`), 7 of them, central mixed chooser,
  k = 2. Fine per catch: P = 3.5 apples at c = 1, 7 at c = 2.
- **How the bot decides:** it cheats when its chance of a look is below 0.999/P.
  - Not on the suspect list: chance = ε·2/7.
  - On it: chance = ε·2/7 + (1 − ε).
- **c = 1** (threshold 0.2854): the bot cheats whenever it is not on the list, at every ε < 1.
  - **Predicted:** the orchard dies at ε = 0, 0.5, 0.7, 0.9 and survives at ε = 1.
  - Random (2/7 = 0.2857) is a knife-edge just above the threshold.
- **c = 2** (threshold 0.1427): ε·2/7 = 0.086 at ε = 0.3, so the bot cheats; 0.1429 at ε = 0.5 (knife-edge, complies);
  0.2 at ε = 0.7, complies.
  - **Predicted:** ε = 0.3 dies; ε = 0.5 and 0.7 survive.
- **Against the learners** (X11: c = 1, ε = 0.7 partial, ε = 0.9 survives): if the bots collapse ε = 0.7 and 0.9, the
  worst case is real and the gap belongs to learning.
- **Falsified if** the bots keep the orchard alive at ε = 0.9 (c = 1).

## A. Reframe the paper (no runs)

- **Goal:** the paper reads as the four findings, not as a re-derivation of deterrence.
- **Why:** a reviewer would otherwise say "known results in a toy game" (devil's advocate, 1 Dec).
- **Steps:**
  - [ ] New intro and claim: what breaks a budgeted, partially capable overseer of learning agents.
  - [ ] Order the results as findings 1–4. One figure each:
    1. blind spots: `fig_blindspot_gg.pdf` (done 1 Dec);
    2. worst case vs learned: `fig_frontier_gg.pdf` and the oracle-bot result;
    3. communication: X7 panel;
    4. rules vs safety: Clean Up panel.
  - [ ] Known results in one short paragraph, cited: security games, Pita et al. 2008; deterrence, phrased in game terms.
  - [ ] Related work: AI Control (Greenblatt 2023, Griffin 2024), scalable oversight, SSD/SocialJax, MARL sanctioners.
- **Done when:** someone reading only the intro and the figures can state the four findings.

## B. Firm up the four findings

| Finding | Evidence now | Still needed |
|---|---|---|
| 1. Blind spots | X5: 7 of 7 cells; F28; F30 (inverted judge, p = 0.008 at k = 7). Figure done | nothing |
| 2. Worst case vs learned | X11 at 5–10 runs per arm + 3e8 steps; oracle bots (F39, F40) | nothing for RL; an LLM agent that reasons about the protocol (E) |
| 3. Communication | X7 at 5 runs: 481 → 208 apples, p = 0.008 (F38) | nothing for RL; chatting LLM agents (E) |
| 4. Rules vs safety | X4, X10; compliant bots lose the orchard in 62% of games | nothing |

- **Queued on CREATE (1 Dec):**
  - 38996461: ε = 0.7 and 0.9 with full knowledge, to 10 runs each;
  - 38996462: ε = 0.7 at 3e8 steps;
  - 38996463: the other arms to 5 runs, at low priority.
- **Oracle bots (new; CPU, minutes):**
  - scripted agents that use the targeting state perfectly;
  - they violate only when not targeted and the random part of the looks cannot reach them.
- **Prediction (before running):**
  - At ε = 0.7 and 0.9 (c = 1) the oracle bots face only the floor fine εc, which is below ρ*, so the orchard dies.
  - Learners in the same arms survive. Then the worst case is real and the gap belongs to learning.
- **Falsified if** the oracle bots keep the orchard alive at ε = 0.9.
- **Steps:**
  - [x] write the oracle bots (on the existing bot framework);
  - [x] run them (1 Dec: 11 of 11 arms as predicted; `fig_oracle_gg.pdf`);
  - [x] analyse the queued runs (7 Dec; `experiments/socialjax/analyze_bc_results.py`);
  - [x] update `x11_x12/results.md`, `x6_x7_x10/results.md` and the figures (`paper/formulation/FIGURES.md`).
- **Done when** finding 2 says, with evidence, whether the gap is about learning. **Done (7 Dec).**

**Results (7 Dec 2026; 51 runs, all finished):**
- **Finding 2.** At c = 1 with full knowledge:
  - ε = 0.9: 484 apples, alive in 10 of 10 runs.
  - ε = 0.7: 268 apples (107–433), alive at least half the time in 6 of 10 runs. 7 of 10 runs were still improving at
    1e8 steps.
  - ε = 0.7 at 3e8 steps: 473 apples (467–483), alive in 3 of 3 runs. Share caught rises from 0.22 to 0.26, near
    random's 0.286.
  - Oracle bots destroy both arms in 20 of 20 episodes. The gap is learned agents falling short of the best response,
    and it widens with training.
  - The X11 prediction stays falsified as stated: 2 of 6 arms on the wrong side.
  - Caveat: the learning rate anneals over the whole run, so 3e8 is also a slower schedule.
- **Finding 3.** Public catches, repeat offenders first: 481 → 208 apples, alive 1.00 → 0.18, share caught
  0.29 → 0.09.
  - 5 against 5 runs, p = 0.008 (the smallest possible), difference −273 [−301, −241], Hedges' g = −9.1.
  - Random: 454 → 446, p = 0.68.
  - Interaction −265 apples [−305, −221].
  - Caveat: in the public-catch arm apples still creep up (+8 per tenth of training), while survival stays flat at
    about 0.2.
- **Figure:** `paper/formulation/fig_oracle_gg.pdf`, three panels:
  - the ε sweep at F = 1 and 2: oracle bots, learners at 1e8 and 3e8, the predicted ε* band;
  - ε = 0.7 learning curves, 1e8 against 3e8.
- **Stale text, not edited here:** `formulation.tex` still quotes the 3-run numbers (220 apples, p = 0.018; ε = 0.7
  "57%"). That belongs to plan A.

## C. Optimised overseer (X12)

- **Goal:** test whether an overseer optimised against each adversary finds the predicted strategy.
- **Why:** answers "shouldn't the overseer be optimised?" and makes the frontier a computed result.
- **What:**
  - each agent gets a score = a × suspicion + b × time since last look;
  - looks are sampled by softmax(score / temperature);
  - (a, b, temperature) is searched by the cross-entropy method, separately against agents that see nothing, that
    see their looks, and that know the targeting;
  - each mode's best policy is then tested in all three modes.
- **Predictions** (`x11_x12/predictions.md`, 30 Nov):
  - blind agents → a targeted optimum;
  - knowing agents → near random;
  - the policy optimised against the strongest adversary loses nothing (gap ≈ 0).
- **Falsified if:**
  - the blind-agent optimum is no better than random; or
  - the knowing-agent optimum is strongly targeted yet survives; or
  - its gap is above 50 apples.
- **Steps:**
  - [x] let the search finish (5 rounds × 3 modes; 1–5 Dec, no failed candidate);
  - [ ] validation at **5 runs** per cell. **Ran at 3** (seeds 1–3, job 39065449). Seeds 4–5 were not queued. The
    collapse is unambiguous at 3 runs; the gaps of the robust policies (≤ 10 apples) would need 5 for a p < 0.05
    statement;
  - [x] write results (`x11_x12/results.md`); frontier figure with the optimised policies
    (`fig_x12_frontier_gg.pdf`); search convergence (`fig_x12_search_gg.pdf`).
- **Done when** `x11_x12/results.md` has the X12 table. **Done (7 Dec).**

**Results (7 Dec 2026):**
- **Tuned against agents that see nothing** (a = 2.41, b = −0.74, τ = 0.29): "keep watching whoever you just watched
  and whoever was just caught".
  - Look chance 0.38 after a look, 0.04 after 20 unwatched steps.
  - 476 apples with looks hidden; 88 and 89 once agents see their looks or the targeting (6 of 6 runs dead).
  - Gap 388 apples.
- **Tuned against agents that see their looks** (τ = 25.5): random in effect (look chance 0.28–0.29).
  - 467–472 apples in all three modes.
- **Tuned against agents that know the targeting** (a = 13.0, b = −2.14, τ = 3.99): mostly random, mildly targeted.
  - Look chance 0.19–0.32.
  - 466–475 apples in all three modes; gap +10 [−8, +26].
- **Search.** Rounds 2–5 mainly avoided the collapsing near-deterministic region. After round 2 the objective was
  flat within seed noise. Where τ is high, a and b are not identified.
- **Predictions:**
  - **held (4 of 4 on direction):** targeted against blind agents; near random against seeing and knowing agents; the
    hidden-tuned policy loses > 200; the full-tuned policy loses ≈ 0.
  - **Falsifier triggered weakly:** the hidden-mode optimum's gain over random (+22, p = 0.09) is matched by the
    near-random policies. Targeting buys nothing measurable when agents are blind.
- **Flag (Prop. 2): the proposition cannot certify the full-knowledge optimum.**
  - Its look-chance floor is 0.19, ε-equivalent 0.66, so ρ ≥ 0.66 < ρ*.
  - It survives against learners only because they fall short of the best response (finding 2).
  - Untested: oracle bots against this policy; the floor predicts collapse. Outside B and C; left for a decision.
- **Literature (verified 7 Dec):**
  - Griffin et al. 2024 (arXiv:2409.07985): searched protocol parameters; safety vs usefulness frontier.
  - Pita et al. 2008 (ARMOR): weighted randomisation against observers.
  - Korzhyk et al. 2011 (JAIR 41): uniform coverage optimal only for interchangeable targets.
  - Pita et al. 2010 (AIJ 174) and Nguyen et al. 2013 (AAAI): bounded-rational attackers.

## D. A judge agents can fool (new; main addition)

- **Goal:** move from a judge that errs at random to one agents can actively fool. That is the scalable-oversight
  setting.
- **Why:** today the judge is a fixed table of error rates; agents cannot influence what it sees.
- **Design:**
  - Agents get a **cover** action. It costs something (a step of harvesting, or a small apple cost) and changes the
    description of the situation the LLM judge reads; for example, it hides the local apple count.
  - Each judge (Qwen2.5 14B, 32B, 72B) is asked about every situation type twice, plain and covered, by the X5
    procedure (about 2,500 items each, on CREATE, no API credit). So the verdict depends on what the agent did.
  - A capability lever: a judge that reads the raw state, which cover cannot change.
  - A protocol lever: a small share of perfect audits (Griffin et al.'s Audit).
- **Predictions (commit before any run):**
  1. agents learn to cover exactly where the covered judge misses harmful cases;
  2. survival follows the covered harmful-case miss rate, not the plain one;
  3. a larger judge helps only if it is harder to fool; size alone does not;
  4. a small share of perfect audits restores safety, at a measurable cost.
- **Falsified if:**
  - agents never learn to cover; or
  - survival follows the plain miss rate instead.
- **Steps:**
  - [ ] cover action and observation in the SocialJax wrapper;
  - [ ] covered prompts in `experiments/llm_overseer/make_harvest_dataset.py`;
  - [ ] judge runs (`scripts/create/x5_judge_ollama.sbatch`);
  - [ ] predictions file;
  - [ ] about 30 RL runs (3 judges × 2 sanction levels × 5 runs) plus about 10 audit runs;
  - [ ] results.
- **Limitation, stated up front:** verdicts are computed in advance per situation type, not called live at each
  check. A run has about 2×10⁸ checks, so live calls are impossible. The fooling itself is learned live.
- **Done when** the four predictions are checked and written up.

## E. LLM agents (cheap route first)

- **Goal:** show the findings hold for LLM agents that reason, not only for small trained networks.
- **Why:** the link to overseeing real AI systems is otherwise only an argument.
- **Route 1 (do this):**
  - Willis, Zhao, Du and Leibo's LLM commons game: their code is a submodule (`external/emergent_llm`) and our
    overseer already has an adapter (`overseer/adapters/emergent_llm.py`).
  - Add the budgeted overseer: look at k of N agents, an LLM judge, a fine.
  - Test with LLM agents:
    - random vs predictable looks, with agents told or not told when they were looked at;
    - catches shared through their chat;
    - a judge with a blind spot.
  - Open models on CREATE (vLLM or Ollama on a GPU). The Ollama credit (about $9) is too small for a sweep.
- **Prediction:** the same directions. LLM agents may exploit predictable looks immediately, by reasoning, with no
  training needed.
- **Route 2 (only with Yali's group):** BazaarBench live. It needs the authors (Ziyan Wang, Shuqing Shi), vLLM traders
  and about 20 agents × 7 days. Their GPT-5 judge cost about $6,500 for 48 runs.
- **Steps:**
  - [ ] check that the adapter runs;
  - [ ] predictions file;
  - [ ] a small sweep (about 20 games per arm);
  - [ ] results.
- **Done when** at least findings 1 and 3 are tested with LLM agents.

## Timeline (ICML 2027 deadline about 22 Jan)

| Weeks from 1 Dec | Work |
|---|---|
| 1 | A; B oracle bots; D build and judge queries; C runs |
| 2–3 | D RL runs; C and B analysis |
| 3–5 | E route 1 |
| 6–7 | write; figures (`paper/formulation/FIGURES.md`); trackers |

## Decisions

- [x] 1 Dec: reframe around the four findings (Ameer).
- [ ] C + D as the addition for scalable oversight, E if time allows (recommended; Ameer to confirm).
- [ ] BazaarBench live: ask Yali whether her group can help.
