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
| B | Firm up the four findings | 51 runs queued (38996461/2/3); oracle bots to build |
| C | Optimised overseer (X12) | running (CEM driver 38979616) |
| D | A judge agents can fool | to design and build |
| E | LLM agents (Willis et al. commons) | after D |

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
| 2. Worst case vs learned | X11 (3 runs per arm; ε = 0.7 still learning at 1e8 steps) | queued runs; **oracle bots** |
| 3. Communication | X7, p = 0.018 (3 runs) | 2 more runs per arm, queued |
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
  - [ ] write the oracle bots (on the existing bot framework);
  - [ ] run them;
  - [ ] analyse the queued runs;
  - [ ] update `x11_x12/results.md` and the figures (`paper/formulation/FIGURES.md`).
- **Done when** finding 2 says, with evidence, whether the gap is about learning.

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
  - [ ] let the search finish (5 rounds × 3 modes);
  - [ ] validation at **5 runs** per cell (raised from 3, so p < 0.05 is possible);
  - [ ] write results; one frontier figure with the optimised policies added.
- **Done when** `x11_x12/results.md` has the X12 table. The pace is set by the CREATE queue: several days.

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
