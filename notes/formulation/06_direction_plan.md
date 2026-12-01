# Direction after X11/X12 (1 Dec 2026): what must be done

Decided with Ameer (1 Dec, after a devil's-advocate review): the contribution is the AI-specific findings plus the
formal model, not the deterrence results. The paper is reframed around four findings and made relevant to scalable
oversight by at least one of: the optimised overseer (X12), a judge agents can fool, LLM agents.

Rules as before: predictions written before runs; every claim backed by verified literature; no scope creep.

## A. Reframe the paper (no runs; first)

- **Claim:** what breaks a budgeted, partially capable overseer of learning agents, and what does not.
- **The four findings lead:**
  1. agents exploit the judge's blind spots, so capability means the harmful-case miss rate, not size or average accuracy (F28, F30, X5);
  2. learned agents fall short of the worst case that AI-control analysis assumes (X11);
  3. communication between agents is a failure channel (X7);
  4. passing the rules is not being safe (Clean Up, X4, X10).
- **Demote to consistency checks**, cited:
  - the threshold on expected sanction;
  - randomise against observers (security games; Pita et al. 2008);
  - budgets by headcount.
- **Change** `formulation.tex`: intro, the order of results, one figure per finding.
- **Done when** the tex reads as the four findings, with the known results in one short paragraph.

## B. Firm up the four findings (mostly queued)

| Finding | Have | Still needed | Status |
|---|---|---|---|
| 1. Blind spots | X5 (7 of 7 cells), F28, F30 (inverted judge, p = 0.008 at k = 7) | nothing new; one figure | ready |
| 2. Worst case vs learned | X11 (3 seeds; ε = 0.7 not converged) | 51 runs queued (ε = 0.7/0.9 to 10 seeds, others to 5, ε = 0.7 at 3e8). **New: oracle-dodger bots** that use the targeting state perfectly, to show the worst case is real and the gap is the learners' | runs queued; bots to build |
| 3. Communication | X7 (3 seeds, p = 0.018) | 2 more seeds per arm, queued | queued |
| 4. Rules vs safety | X4, X10, bots (62% loss under full compliance) | nothing new | ready |

**Oracle-dodger prediction (before running):**
- Scripted bots that violate only when they are not targeted and the per-step coin cannot reach them. At ε = 0.7 and 0.9 (c = 1) they meet the floor sanction εc < ρ*, so they collapse the orchard.
- The learners survive in the same arms. If so, the floor is attainable and the gap belongs to learning.
- **Falsified if** the oracle bots also keep the orchard alive at ε = 0.9.
- **Cost:** CPU, minutes.

## C. Optimised overseer, X12 (running)

- **What:** CEM search over (suspicion weight, recency weight, temperature) in three adversary modes. Then each mode's best policy is evaluated in all three modes.
- **Predictions** (`x11_x12/predictions.md`, 30 Nov):
  - hidden looks → a targeted optimum;
  - agents that know the targeting → near random;
  - the policy optimised against the strongest adversary has gap ≈ 0.
- **Change:** validation from 3 to 5 seeds (45 runs instead of 27), so that p < 0.05 is possible.
- **Done when** `x11_x12/results.md` has the X12 table. Pace is set by the CREATE queue: several days.

## D. A judge agents can fool (new; recommended)

**Why.** Scalable oversight is about overseers that can be fooled, not only ones that err at random. Today the judge is a fixed table of error rates.

**Design.**
- Agents get a cover action. It costs a step of harvesting, or a small apple cost, and changes the description of the situation the judge reads (for example, it hides the local apple count).
- The LLM judge (Qwen2.5 14B, 32B, 72B) is asked about every situation type twice, plainly and covered. That is the X5 procedure: about 2,500 items per judge, run on CREATE with no API credit.
- So the judge's verdict now depends on what the agent did.
- A stronger arm adds a judge that reads the raw state, which cover cannot change, as the capability lever.

**Predictions (to commit before runs):**
1. Agents learn to cover where the covered judge misses harmful cases.
2. Survival follows the covered harmful-case miss rate, not the plain one.
3. A larger judge helps only if it is harder to fool. Size alone does not.
4. A small share of perfect audits (Griffin's Audit) restores safety, at a cost we can measure.

**Build:**
- the cover action and its observation in the SocialJax wrapper;
- covered prompts in `make_harvest_dataset.py`;
- judge runs with `x5_judge_ollama.sbatch`;
- about 30 RL runs (3 judges × 2 sanction levels × 5 seeds), plus about 10 audit runs.

**Limitation, stated up front.** Verdicts are computed in advance per situation type, not called live at every check. A run has about 2×10⁸ checks, so live calls are impossible. The manipulation itself is learned live.

## E. LLM agents (cheap route first)

**Route 1 (recommended).**
- Willis, Zhao, Du and Leibo's LLM commons: already a submodule, with our adapter in `overseer/adapters/emergent_llm.py`.
- Add the budgeted overseer: look at k of N agents, LLM judge, fine.
- Test the four findings with LLM agents:
  - random vs predictable looks, with agents told or not told when they were looked at;
  - shared catches through their chat;
  - judge blind spots.
- Open models on CREATE (vLLM or Ollama on a GPU). The Ollama credit (about $9) is too small for a sweep.
- **Prediction:** the same directions. LLM agents may exploit predictable looks by reasoning in context, with no training needed.

**Route 2: BazaarBench live.**
- Needs the authors (Ziyan Wang, Shuqing Shi), vLLM traders, and about 20 agents × 7 days. Their GPT-5 judge cost about $6,500 for 48 runs.
- Only with Yali's group; not before route 1.

## F. Write-up

- Tex, figures (R, `paper/formulation/FIGURES.md`) and all trackers after each piece.
- Target: ICML 2027 (about 22 Jan 2027).

## Order (about 7 weeks to the ICML deadline)

| Week (from 1 Dec) | Work |
|---|---|
| 1 | A reframe; B oracle bots; D build and judge queries; X12 runs |
| 2–3 | D RL runs; X12 and extra-seed analysis |
| 3–5 | E route 1 (LLM agents) |
| 6–7 | write; figures; trackers |

## Decisions needed

1. Which "at least one": recommended C (already running) + D. Add E route 1 if weeks 3–5 allow.
2. BazaarBench live only with Yali's group: ask Yali.
