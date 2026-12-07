# Project history: from commons governance to scalable oversight

**This is the project's running tracker.** It records each piece of work: what
was done, why, and what came out, with numbers. Update it whenever an
experiment finishes.
- Last updated: 7 October 2026 (after R3 and T1).
- February to September are summarised in the timeline below.
- The October experiment series has its own section, with every number
  verified against saved run files.

This is a research history, not a list of every code commit. Dates through
June come from Git; later dates come from dated experiment notes. A feature
being implemented does not mean that its proposed scientific claim has been
demonstrated. The linked closeouts and the current manuscript take precedence
over older plans and promotional descriptions.

## The question in plain language

Several agents use a resource that can be damaged by their combined actions.
Someone reviews their requests and may restrict them. The research question
has become: **what must the reviewer know, and how much checking can it afford,
to stop harmful combined requests without needlessly reducing useful work?**

This remains connected to **scalable oversight**: supervision becomes difficult
when there are many interacting actions, limited checking time, and potentially
more capable actors. But the strongest *completed* September experiment isolates
the information-and-checking part. It has not yet demonstrated that the same
reviewers remain effective as actor capability increases. Earlier experiments
tried to represent that pressure with progressively stronger strategy search;
the simple actor-rank-minus-overseer-rank score was not a validated measure of
their relative ability. Calling the current result a full solution to scalable
oversight would overstate it.

The [current manuscript](paper/paper_v5_scalable_oversight_commons/main.tex)
uses the narrower title **Evaluating Oversight in Sequential Commons**. A
defensible one-sentence description is: *we use repeated shared-resource games
to test when a reviewer with limited information accepts harmful joint actions
or restricts safe ones.* A stronger future paper about **scalable oversight
under capability pressure** needs an additional, controlled actor-strength
test against the same fixed reviewer protocol.

## Terms used here

- **Agent:** one participant making a resource-use request.
- **Strategy or policy:** a rule for choosing requests from observations. In
  Harvest it is usually a small, inspectable set of numeric settings, not a
  language model choosing every action live.
- **Reviewer or overseer:** a rule that inspects some evidence and may leave a
  request unchanged or scale it down.
- **Local check:** evaluates a participant or patch using limited information.
  In later experiments, local reviewers still aim at the *same system safety
  target* as the joint reviewer; "local" does not mean a different target.
  The later bounded-local Harvest rule combines patch reports before its final
  decision, so it is not a fully decentralized institution.
- **Joint check:** can use more of the agents' current requests together.
  It is a diagnostic comparison, not necessarily a real institution or a
  deployable all-knowing AI.
- **Sequential commons:** decisions happen repeatedly and today's extraction
  changes the resource available tomorrow. This follows the established
  sequential-social-dilemma line of work, not a new game genre invented here.

## Timeline: what happened and why

| When | What was done | Why it was done | What it did and did not establish |
| --- | --- | --- | --- |
| 24-25 Feb 2026 | Created the repository and a minimal Fishery simulation: one renewable stock, agents requesting harvest, noisy stock observations, collapse and population-composition sweeps. | Start with a setting where individual gain can damage a shared stock and failure is measurable. | A tractable experimental substrate, not an oversight result. The initial Git commit itself contained almost no research implementation. |
| 27-28 Feb | Added repeated replacement of less successful strategies by new entrants, mutation, monitoring/quotas/sanctions, held-out conditions, confidence-interval summaries, and JSON strategy input including live-model adapters. Calibrated easy/hard conditions and compared mutation with live model-generated Fishery policies. | A fixed, cooperative population is too easy; governance should face strategies that change and seek advantage. Harsh conditions were tuned because near-certain collapse cannot distinguish interventions. | Made adversarial turnover testable. The presence of an LLM adapter was not itself evidence that live LLMs were the central paper result. |
| 2 Mar | Built matched Fishery matrices, higher-repetition medium runs, result manifests, and the first paper drafts. Added resource, collapse, welfare, and governance-cost comparisons. | Replace one-off demonstrations with repeated, matched comparisons and visible trade-offs. | Fishery evidence about intervention effects in that simulation; not evidence that one architecture wins everywhere. |
| 11-16 Mar | Added Harvest as a second, more spatial commons, with patch health, neighbour effects, messages and credit transfers; then strategy turnover, local-only, system-level and combined interventions, held-out conditions, remote sweeps, and paper figures. Added PPO-based learned-policy checks. | Fishery's single stock could not test the difference between what a participant sees locally and what happens across patches. A learned-policy check could expose weaknesses missed by scripted policies. | Broadened the governance comparison. PPO was supporting validation, not the central trained-agent contribution. Earlier Harvest rankings were conditional and some differences were small. |
| 2-21 Apr | Added Harvest scenario presets, institutional-friction settings such as missed detection, delay, limited targeting and intervention cost, per-agent burden analysis, and structured LLM strategy-bank tooling. Reworked proposal/manuscript framing toward governance under imperfect oversight. | Yali's question required specifying what the monitor can observe and do. Edward's concerns pushed the framing away from treating "central control" as a literal universal solution. | More realistic limits and better measurement, but the scenario labels were parameter packages, not validated irrigation or forestry field models. The limits also moved together in some comparisons, so a single cause could not be inferred. |
| 10 Jun | Implemented Harvest Stage A: local action checks, system safety checks, a local-pass/global-fail diagnostic, three actor-generation presets, three bundled overseer presets, and four governance conditions. | Give the oversight proposal measurable actors, monitors, failure conditions, and a benchmark grid. | The completed summary contained 72 condition rows and 18 architecture-ranking cells: hybrid led 13, local 4, global signal 1. These are descriptive rankings of the chosen settings, not a universal winner or a validated capability-gap scale. |
| 17-18 Jun and subsequent closeout | Built resumable, sharded threshold replay and merged a full grid over nearby safety definitions. | Check whether local-pass/global-fail depended on one convenient threshold without rerunning an enormous local job. | The completed audit has 9,000 grid rows with no missing keys or duplicates. These are re-evaluations of saved trajectories at different thresholds, **not 9,000 independent ecological simulations**. |
| After Stage A, before the September review | Generated and validated structured Harvest strategies using local open-weight LLMs, including Qwen2.5 3B and Llama 3.2 3B banks with cooperative and exploitative instructions. Evaluated saved strategies under the same Harvest pipeline. | Check whether model-produced strategy *artifacts* can enter the benchmark without changing its action interface or relying on live inference every step. | A small offline strategy-source pilot. It is not evidence about live LLM autonomy or about stronger frontier models. Later direct numeric-template controls reproduced the broad pattern, weakening any claim that the pattern is specifically due to LLM reasoning. |
| By 13 Sep | Audited Stage A's causal story: kept requested actions separate from allowed actions, distinguished a new unsafe transition from remaining unsafe, tested state-aware local rules, weather and spillovers, strategy search, and LLM-template controls. | Find out whether the proposed failure mechanism survives better local checks and whether "higher capability" really means stronger behavior. | A fixed local cutoff can miss failure; a state-aware local rule is a strong baseline. Some local-pass/global-fail traces reflect already-damaged states rather than a new collapse. Search strength was not reliably monotonic in every stress setting. The original simple ranking of actor/overseer capability was withdrawn as an empirical conclusion. |
| 21-22 Sep | Defined a matched reviewer protocol. Local and joint reviewers received the same one-step global safety target and the same ability to scale requests. Made uncertainty about neighbours and resource renewal explicit. Added direct logs for harmful requests approved, safe requests restricted, checking work, resource state and useful activity. | Older comparisons changed both the information and the rule/authority. That could not isolate the value of seeing more requests. Direct reviewer decisions are closer to the oversight problem than winner maps alone. | A fairer *mechanism test* in Fishery and Harvest, with controls and diagnostic examples. It still assumes the monitors know the simulation rules. |
| 22-23 Sep | Ran constructed safe/risky cases, then fresh policy rollouts and a budgeted-reviewer pilot. Tested reviewers inspecting 0, 3 or 6 current requests. | Ensure the games actually contain both decisions a reviewer must make, then measure the safety-versus-activity trade-off under a limited checking budget. | The development pilot produced 400 episodes, 1,716 frozen proposals and 15,444 matched decisions. Its few policy contexts per setting made it a pilot, not broad confirmation. |
| 23 Sep | Ran a predeclared fresh-seed confirmation in selected Fishery and Harvest settings: 1,920 episodes, 11,249 original proposals and 101,241 matched reviewer decisions. | Test the immediate decision trade-off on new population contexts after piloting the protocol. | In these settings, joint review spared safe requests relative to a conservative local rule without approving more resolved-risky requests. An optimistic local rule exposed a different trade-off and was competitive in Harvest. Immediate safe decisions did **not** automatically improve long-run stock or return. This is conditional on two pilot-selected settings. |
| 22-23 Sep | Built a native adapter and attempted policy admission for SocialJax Clean Up. Stopped the transfer after the chosen policies/starting state did not produce the required reachable, useful safe/risky comparison. | Try a genuinely different mechanism: agents may need to clean a shared area before others can benefit. A third game is useful only if it supplies meaningful oversight decisions. | Adapter and tests exist; **Clean Up is not a validated third result**. More game rows would not fix the missing policy/outcome coverage. |
| 23 Sep | Ran a bounded Harvest actor-search pilot: nested 1/8/32-candidate search chose one entrant, then fixed reviewers inspected 0/3/6 requests from new partner populations. | Test the missing link between strategy-generation resources and reviewer decisions without changing the reviewer at the same time. | Search changed held-out payoff unevenly, but no-review failure was often saturated and all reviewers rejected the resolved-risky requests in four contexts. This is a useful negative design check, **not** a validated rising-capability oversight result. |

## October 2026: the oversight experiment series

**Where it lives.**
- Notes: `notes/claude_audit_20261005/`.
- Code: `experiments/oversight/`.
- Raw runs: `results/runs/claude_*` (git-ignored). Small tables are copied
  under `notes/claude_audit_20261005/runs/`.

**How each experiment is run.** Each one has its own folder,
`notes/claude_audit_20261005/studies/<ID>_<name>/`, holding:
- `protocol.md`, written and committed **before** any code ran;
- `results.md`, which follows the same structure every time.

**How to read the numbers.**
- Intervals are 95% paired context-bootstrap intervals.
- A *context* is one freshly generated population of 6 agents. Every study
  uses 64 test contexts and 80 steps unless stated.
- Fishery uses the productive-level (MSY) target from S1b on.

### What was run and what came out

| ID (date) | Question | What came out | Verdict on its hypotheses |
| --- | --- | --- | --- |
| **Audit** (5 Oct) | Re-check the 23 Sept confirmation. | Harvest results were driven by a weather buffer 3.6× larger than needed. With a buffer sized correctly, joint review cut **0 of 3,687** safe requests, not 2,521 **[post hoc]**. | Led to R1. |
| **R1** (5 Oct) | Repair the reviewer comparison and test the Fishery safety target. | **Harvest:** joint review approved 0.6% of risky requests and cut 0.2% of safe ones. Optimistic local approved **12.6%** of risky requests; bounded local cut **90%** of safe ones. **Fishery:** the MSY target gave **1,393 against 555** total harvest [difference +838, interval +800 to +865]. "More information gave less harvest" only appeared under the old line *and* when unseen requests were assumed to be the maximum. | Confirmed on fresh seeds. |
| **S1** (5 Oct) | What if agents under-report and the reviewer trusts reports? | Unsafe actions rose: **Harvest 0.35% → 3.0%**, **Fishery 0% → 24.8%** (the stock collapsed in 61 of 64 contexts). Audits and neighbour reports brought this back to about 0%, but **by excluding caught cheaters**, not by better decisions. Lying paid only in Fishery with colluding neighbours (+110). | Mixed; see results. |
| **S1b** (5 Oct) | Do audits help by correcting the reviewer or by removing the cheater? | A reviewer with no memory, using 1–2 audit results per step, barely improved: **Harvest 1.9% → 1.7%** of steps unsafe. Exclusion produced the safety. | Belief-correction hypothesis falsified. |
| **S2** (5 Oct) | Does checking deter cheaters who gain privately by taking more than allowed? | With no checks, harvest per honest agent fell **106 → 45** (Fishery). One random audit per step plus any fine **≥ 6** stopped cheating. In Harvest, cheating never paid. | Supported in Fishery; untestable in Harvest. |
| **S3** (5 Oct) | Where exactly does deterrence start? What about imperfect audits, timed cheaters, and a reviewer with memory? | **Threshold:** cheaters stop at expected fine per agent-step **e ≈ 0.30–0.40**, against a predicted break-even of **0.356**, for audit rates from 1/6 down to 0.02 and audits that miss up to ¾ of cheats. **Known schedule:** worse than no checks (honest agents **28.8 against 40.9**; the stock collapsed in 12 of 64 contexts). **Memory:** Fishery **69% → 1.5%** of steps unsafe (fixed liars) and **75% → 32%** (noisy liars); Harvest **1.74% → 0.98%** (0.61% when everyone is honest). | 8 supported, 2 falsified (one only partly), 1 empty by construction. |
| **S4** (5 Oct) | Does memory still help against cheaters who know the reviewer remembers? What if audits cost something? | Memory alone **does not deter**. Cheaters kept 41% of their gain even at the highest audit rate. In 98% of caught-cheater steps the shrunken allowance was already at its floor of 0 **[post hoc]**. **Memory + fine** deterred at audit rate **0.05 instead of 0.10**, and gave the most harvest once audits cost something. Misreporting still did not pay against memory. | 6 of 7 supported; 1 falsified by a 0.04% near-tie. |
| **R2** (5 Oct) | Do the findings hold in 8 never-piloted settings? What if the reviewer's model is wrong? | **Memory** was safer in **9 of 9** testable settings. The **MSY target** won in 5 of 6; the exception is a setting where the one-step line never binds. **Wrong model:** joint review's risky approvals rose from **0.9% to 26%** (weather noise underestimated by half) and **82%** (regrowth overestimated by 25%). A reviewer that learned the model recovered within about 60 steps. Under a hidden collapse point, the old line collapsed **78%** of contexts and MSY **0%**. | Mostly supported. The deterrence formula as written failed; it matched once measured correctly **[post hoc]**. |
| **S5** (5 Oct) | Do the conclusions survive stronger attackers (per-agent, state-dependent, PPO)? Do two new memory rules fix S4's floor? | Fines plus random audits still deterred at **q ≥ 0.10**. **memory_cap** (check a caught agent every step) cut the gain to **7%** of no checks, but used **4.1 audits per step**, against 0.6 for a fine. **memory_cut** (tighten the shared cut) protected the stock but was unfair: cheaters gained **more** than with no checks (142 against 113), and honest agents got **36** each against 104. Richer search mostly produced cheaters competing with each other, not a stronger team. | H1 and H3 supported; H2 split (memory_cut failed, memory_cap passed); H4 not supported. |
| **C1** (5 Oct) | Does the reviewer ranking hold in a third game, where harm comes from *combining* two reagents? | Yes. Joint approved **0.3%** of risky requests, optimistic local **100%**. A fair-share quota cut **82–89%** of safe requests in *both* games, so its failure is not specific to compositional harm. Targeting audits by report size backfired: **+3.4 points** more unsafe steps than random audits. | 2 of 4 supported. |
| **L1 pilot** (6 Oct) | Can a language model (gpt-oss:120b) act as a fisher in this simulator? Does it over-take? | The interface works: **100%** valid answers in 1,968 calls, about **$0.41** in total. The model **never** over-took unless the rules said it could. One sentence of permission raised over-taking to **23%** with no checks, and random checks with a large fine cut it to **0%**. 3 contexts per cell, so descriptive only. | Pilot; proposes L2. |
| **R3** (7 Oct) | Does deterrence start at the break-even in every Fishery setting, with the gain per cheating step fixed **before** the search? | Yes: in **5 of 5** testable settings the threshold fell within one grid step of the prediction. The predicted thresholds range from 0.19 to 1.20. The sixth setting gives cheating no gain, so it is not testable. | 2 of 3 supported; 1 badly posed (the gain is zero at exactly the break-even). |
| **T1** (7 Oct) | Do audits aimed at the largest report miss under-reporters, in all three games? | Aiming at the largest report was worse than random in **Fishery** (+89 points of harm) and **River** (+3.2), with no difference in **Forest**. The reason is **coverage**, not hiding: the aim keeps auditing the same agent, so only **25%** of liars were ever caught in Fishery, against 100% at random **[post hoc diagnostic]**. In Forest, aiming at the plot doing worst against prediction was best: harm fell to **26%** of the no-audit level, against 65% at random. | 2 of 3 supported; the mechanism hypothesis was falsified and revised. |
| **L2** (7–8 Oct) | Do language-model fishers stop over-taking once the expected fine exceeds their gain? 4 models × 10 cells × 10 contexts (400 games, on Ollama Cloud). | gpt-oss and Nemotron over-took in **51–92%** of steps for every expected fine from 0 to 1.33 t, and in **0%** at 6 t, the only cell above their measured gain (**4.5–4.7 t**). A small fine (1–2 t) *raised* over-taking **[post hoc]**. Gemma over-took little (5–10%), almost all by keeping its request after a cut **[post hoc]**; Mistral Large 3 never over-took. 0 fallbacks in 62,152 decisions. H4 (L1 replication) failed because S0 still describes a free check (design error). Memory without fines (EM, corrected rule): over-taking stays at 20–33% but MSY-limit breaks fall from over 90% to 20–40%, with no collapses. | Claim 6 holds (H1 in 3 of 3 frozen families); H3 (memory) holds in 2 of 3. |
| **L3** (8 Oct) | Does each LLM stop over-taking at the fine its own gain predicts? Fines 12–30 t, gpt-oss and Nemotron, 80 games, with the prediction frozen first. | Predicted F = 30 for both. **Nemotron: exactly F = 30. gpt-oss: F = 24**, one grid step early. Deterrence is graded: over-taking falls from about e/g = 0.4 and is at 2–12% of the no-fine level by e/g ≈ 0.85–0.9. That is earlier than a risk-neutral agent would stop (H3 failed for both). 0 fallbacks; comprehension 3 of 3. | Claim 6, by the pre-stated rule: "within one grid step" (exact for Nemotron). |
| **R4** (9 Oct) | Does memory make audits work in River too, on a grid like Forest's (2g/4g × regrowth 1.0/0.85)? Added at Ameer's request for consistent testing; programmed agents only, $0. | Yes, in **4 of 4** settings: rounds below half capacity fell from 35–66% (no audits) to **3–5%** with memory, while audits without memory removed only 11–15% of the harm. With the reviewer aiming at half capacity, River now matches Fishery and Forest (C1's weaker 53% → 39% came from a reviewer aiming at the 30 line). | Claim 3 now holds in **13 of 13** settings across all three games. |
| **R5** (9 Oct) | The Fishery memory test on the same 2×2 grid (2g/4g × regrowth multiplier 1.0/0.85) used for Forest and River, so all three games share one design. Programmed agents, $0. | Memory beats audits without memory in **4 of 4** settings: 0.3–3% of rounds breaking the MSY limit, against 23–84% without memory and 43–99% with no audits. R2's wider 5-setting Fishery grid moves to supplementary Table S5. | Claim 3: 12 of 12 settings on the common grid. |
| **L4** (12–13 Oct) | Does the frozen 30 t prediction hold on new populations and reworded rules? At the same expected fine, does a frequent small fine or a rare large one deter more? What happens if audits are never mentioned? (gpt-oss 190 games, Nemotron 70) | Prediction held out of sample: gpt-oss **0.2%**, Nemotron **1.8%** over-taking at 30 t (reworded: 1.1%, 1.9%); gpt-oss again stopped one step early (24 t). At e = 2 t, rare large fines deterred more: **27.9% vs 40.7%**, d = **−12.75** [−16.2, −9.2] on first plays (data note: nine games were played twice). At e = 3 t, every mix gave 9–11%. **Never mentioning audits gave less over-taking than audits with a 0 t fine: 30% vs 58% (gpt-oss), 46% vs 64% (Nemotron).** | H1a, H3a hold; H1b, H3b fail for gpt-oss (one step early); H2 "severity" at e = 2, "expected fine" at e = 3 |
| **L5** (12 Oct) | Do more families over-take, and stop at their predicted fine? | DeepSeek V4.1 Flash passed the screen, over-took in **80%** of agent-rounds with no fine, collapsed the stock in **10 of 10** games; predicted stop **36 t**, untested (stage B not run, about $11). GLM-5.3 was dropped (about $8 spent, no game finished); MiniMax and closed models not run. | Screen only (results written 27 Oct) |
| **L6** (12–13 Oct) | Does one programmed over-cutter make LLM foresters over-take, and does seeing neighbours' cuts matter? (gpt-oss, 40 games, F = 0) | Over-taking **+25.1 points** [+20.2, +30.6] at every ring distance; visibility added nothing (+2.2, n.s.). **Post hoc:** the spread ran through the reviewer's shared cut (allowances roughly halved while cuts stayed about 2.3 units). | H1, H2 hold; H3 fails; H4 descriptive |
| **13 Oct: catch-up meeting** | PhD catch-up talk (deck and scripts in `notes/slides/2026-10-13_phd_catchup/`). | Supervisor feedback: cost of monitoring; agent communication and contagion (ground in Willis, Zhao, Du & Leibo 2026); individual vs social welfare and how to choose environments; a metric for whether the overseer works; an LLM overseer. Ameer added: a real 2D game (SocialJax-like) and more AI papers. | Answered in `notes/supervisor_feedback_2026-10-13/` |
| **Literature and platform research** (13–14 Oct) | Which AI papers matter? How are commons games built and evaluated, and should the 2D game be built or extended? | 58 checked AI papers (`supervisor_feedback_2026-10-13/literature_review_ai.md`). Deep research, 93 sources (`research/commons_platform/2026-10-14_decision.md`): every platform hand-sets its numbers and grounds them with Schelling diagrams and focal/background evaluation. **Decision:** build the overseer as a reusable layer and run it on SocialJax/OpenSocialJax, Willis's `emergent_llm` and the text testbed; own grid only as a faithful port. 39 studies in phases 0–4. Settings audit: 12 grounded, 57 with a recorded reason, 35 with none. | Plan approved by Ameer 14 Oct |
| **Phase 0** (14 Oct) | Ground the current paper: Schelling diagrams, sweeps, welfare and monitoring cost, paper/code mismatches. | **G1:** all three base games are social dilemmas (Forest by fear only); in the audited Fishery a lone over-taker still profits at the group break-even fine. **G1b [post hoc]:** a lone cheater's break-even is **3.2×** the group's (6.87 vs 2.14 t). **G2:** dilemma at 19 of 20 sweep points; threshold within 25% at 13 of 14. **W1 [post hoc]:** zero-fine audits score below no oversight for both models; break-even audit cost 0.03–0.24 t; being caught does not reduce the next round's over-taking; end-game rise +16.6 points. **Forest under the reviewer is not a dilemma** (F2). Five paper/code mismatches fixed. | G1 P1 supported, P2 fails in Fishery; G2 S1–S3 hold except two River points |
| **Overseer layer v0** (14 Oct) | One overseer implementation that plugs into any game (`overseer/`). | Admission tests: exact replay of every stored LLM game (L4 263/263, L2 402/402, L3 80/80, L5 10/10); byte-identical re-run of S3. | Admitted |
| **R1a** (14–19 Oct) | Do random audits and fines stop Selfish strategies taking over in Willis et al.'s commons (n = 64 and 4, cultural evolution, blind LLM-written strategies)? 560 runs on GitHub Actions, $0. | Paper baseline replicated (15% Collective, 13% efficiency at n = 64). With the frozen balance fine 0.96: Collective share **0.34 at 1.0×, 0.60 at 1.25×, 0.84 at 2×**; efficiency 0.13 → 0.57 → 0.87. Rare large fines are 2.3–2.8× cheaper per audit. At n = 4, Selfish already earns less without fines (F13). | H0, H1 (n = 64), H2 hold; H1 at n = 4 fails only at e = 0 |
| **R1b** (19–20 Oct) | When gpt-oss writes strategies told the audit rule, do they respond, and does that add to selection? 254 strategies (about $0.58), 240 evolution runs. | Audit-aware Selfish strategies cut defection **0.74 → 0.06** at expected fine 2; the blind pool is unchanged; 75% implement Becker's rule explicitly; a zero-fine announcement has no effect on written strategies. In evolution, audit-aware strategies **comply but stay Selfish** (Collective 0.19 vs 0.60 blind), with far higher welfare (0.45 vs 0.13): **compliance is not conversion** (F16). | H1, H2, H4 hold |
| **Grant application** (23–27 Oct) | OpenMined "Ensembles & Routing" call (closes 30 Oct AoE). | Drafted: a budgeted three-model cascade (worker, monitor, auditor) with random spot-checks, built on the audit-budget results. Draft in `notes/private/grants/` (not in git). | Ameer to decide and submit |
| **PhD contribution plan** (27 Oct) | Ameer paused the workshop paper to build a working, PhD-level contribution with a proper schedule. | **A calibrate-then-deploy overseer** for populations of AI agents: probe without consequences (shadow mode), design the cheapest audit rate, targeting and consequence that meets a violation target, deploy, then verify and recalibrate from random audits. Five falsifiable claims (calibration out of sample; cost; robustness to unknown odds and adaptive agents; scarce 1–5% budgets; an LLM as overseer). Four chapters. Schedule Nov 2026 – Sep 2027, with the main paper aimed at NeurIPS 2027 (May). Plan: `notes/phd_plan/2026-10-27_calibrated_overseer_plan.md`. | Awaiting Ameer's confirmation |
| **Reframing to MARL** (28 Oct) | Ameer: stop leaning on economics theory and put the work in the MARL / SocialJax domain. | The overseer is restated as **a budgeted overseer in sequential social dilemmas**. MARL fixes such as reward shaping, peer sanctions, learned incentives, contracts and planners all assume the fixer sees every agent; this overseer can check only a few. The gameplan puts SocialJax Harvest first: a JAX wrapper, scripted bots, then IPPO agents, a self-calibrating overseer, learned cheaters as the red team, then OpenSocialJax LLM agents and an LLM overseer. `notes/phd_plan/talking_about_my_work.md` is the plain explainer and the gameplan. | Step 1 (the SocialJax wrapper, free) is next. |
| **Phased plan after the 2 Nov meeting** (15 Nov) | Yali: test the overseer's power by size and intelligence (can a smaller or weaker overseer keep agents in check? how do we bound the evaluation?); look at BazaarBench and put a token cost on the overseer (1 vs 10 units); plan agents and experiments in more detail, including random vs targeted checks. | `notes/phd_plan/2026-11-15_phased_plan.md` keeps the deck's six steps and adds three dials of overseer power (sight = k of N, smarts = capability, spend = cost per check), a proposed evaluation bound (all-seeing overseer above, none below, a trained red team as the worst case, one cost currency), the Harvest rule (don't eat an apple with fewer than m apples within two squares, from SocialJax's regrowth code), and phase 5 (weaker LLM overseer, token budgets, BazaarBench as a second testbed; BazaarBench has no live overseer, only an offline audit). Proposed split: phases 1-4 for ICML 2027, phase 5 after. | Phase 0/1: check the CREATE smoke job, write the Harvest wrapper with scripted bots; send Yali the five questions. |
| **Harvest overseer wrapper and bots** (15 Nov) | Ameer: do steps 1–4 of the plan and integrate Yali's feedback. | `overseer/socialjax/` wraps SocialJax `harvest_common_open` (individual rewards): the rule (eating an apple that leaves fewer than m = 3 apples within two squares, judged on the map the agent saw), k-of-N checks (none, all, random, round_robin, history, location), penalty and freeze, a weaker inspector (miss and false-alarm rates), and a cost per check plus per step of history read (Yali's token-cost feedback). Scripted bots: restrained, greedy, sneaky, random. 15 tests pass in `.venv-socialjax`; CPU setup in `scripts/socialjax_local_setup.sh` (SocialJax 18e2171). Preview, not frozen, 5 seeds, k = 2, freeze 50 (`notes/socialjax/README.md`): one greedy bot kills the orchard with no overseer; history targeting saves it (337 apples, 5/5 alive) where random and round-robin do not; sneaky bots beat location targeting (0/5 alive). A first version judged eats after everyone moved and gave restrained bots ~30 false violations per episode; fixed. | Week 2: Schelling diagram, m, k × consequence heatmap. The CREATE smoke-job check is blocked on MFA approval. |
| **CREATE speed check** (15 Nov) | Ameer: do step 1 (CREATE). | Smoke job 38280051 (28 Oct) completed on an A40 in 7 min 46 s. SocialJax's Harvest IPPO defaults to a shared reward, so runs need `reward=individual`. Speed jobs: 38654061 failed (node without the python module; scripts fixed); 38654092 was preempted on `interruptible_gpu`; 38654239 (A100 40GB, 1 vs 3 updates: 445 vs 356 s) showed start-up dominates; 38654514 (H200, 21 updates of 256 envs x 1,000 steps) took 421 s, so a full 1e8-step run takes at most about 2.2 h. | Week 2 with bots, then IPPO sweeps on the `gpu` partition. |
| **Week 2 with scripted bots** (15 Nov) | Ameer: do week 2 now. | Protocol written first (`notes/socialjax/week2_bots/protocol.md`; Amendment 1 after an unexpected result). m = 3 chosen (7 restrained bots eat 500 apples vs 393 at m = 4 and 190 at m = 2; alive 10/10). Harvest Open at m = 3 is a dilemma by the greed condition (R_c(7) 71.5 > R_d(0) 9.6; R_d(6) 30.1 > R_c(6) 9.2); one greedy bot kills the orchard in 10/10. A lone greedy bot never beats all-restrain over 999 steps (30 vs 71.5), so the protocol's break-even against all-restrain does not exist; against the same group the break-even penalty times k is about 7 apples at every k (expected penalty decides, as in Fishery L4). Freeze: against 1 greedy + 6 restrained, history targeting saves the orchard at k = 2 with a 50-step freeze where random needs k = 6. Results: `notes/socialjax/week2_bots/results.md`. Runner fixes: save per part; clear JAX caches (a run died silently mid-sweep). | IPPO on CREATE: k × penalty around 7 apples, freeze vs penalty, from scratch and from over-harvesting agents. |
| **Phase 2, IPPO learners, stage 1** (15–16 Nov) | Ameer: do IPPO on CREATE the way described. | Protocol written first (`notes/socialjax/phase2_ippo/protocol.md`; Amendment 1 after the pilot replaced the switch-off evaluation, which is identical by construction for a penalty, with stage 3 switch-off training). 46 of 48 stage 1 runs (1e8 steps, 3 seeds). No overseer: orchard dead in every env, 68 apples, 45% of eats break the rule. Random checks (expected penalty per over-harvest = k/7 × penalty): 0.5 apples does nothing at any k; 1 apple saves the orchard at every k (441–477 apples); 2 gives 515–530, above 7 restrained bots (500). Freeze 50 at k = 2 fails (77). History k = 2 = random at the end (470 vs 458) but alive in 98–100% of envs by update 50 vs 14–57%. Location targeting fails (150 apples; catches 5% of over-harvests vs 28% random, already 4% before learning: a bad proxy). Node arc-hpc-comp035 had no GPU; 2 runs reran (38662888), script now checks for a GPU. Results: `notes/socialjax/phase2_ippo/results.md`; F17. | Stages 2–3 (queued); finer sweep between 0.5 and 1 apple expected; phase 3 (overseer sets its own penalty). |
| **Stages 2–3 interim, mistakes test, general formulation** (21 Nov) | Yali (16 Nov): how does the formulation hold in general? Ameer: tracker, mistakes test, plan for both benchmarks. | Switch-off: over-harvesting returns fully in every arm (9/18 runs). Switch-on: repair speed depends on k and targeting (120→403 apples for k = 1→7; history k = 2 gives 352; seed 1). 25 runs crashed on node comp040 and are rerunning. Mistakes test (misses 0.5 and false alarms 0.25 on honest harvests, k = 1/7, c = 1/2, 24 runs) submitted under a protocol written first; false alarms redefined to fall only on honest harvests. General formulation drafted (`notes/phd_plan/2026-11-21_general_formulation.md`) and plain-English tracker started (`notes/OVERSEER_TRACKER.md`). F18. | Mistakes results; BazaarBench offline replay; second SocialJax game. |
| **Agents' decentralised work merged; stages 2–3 and mistakes test complete; decentralised GPU runs submitted** (21–22 Nov) | Ameer: results by Monday, decentralised direction. | Three agent branches merged (formulation and testbed table; decentralised overseers in Harvest, Coins and Clean Up with bot sweeps; BazaarBench offline replay); 54 tests pass. Stages 2–3 complete (F18 verified). Mistakes test: misses scale the deterrent as predicted; few-big-check overseers fall behind with mistakes (F20). Pilot 38810496 plus 159 decentralised runs submitted, the latter starting only if the pilot succeeds. | Decentralised learning-agent results; a cheap BazaarBench judge for real α/β. |
| **Decentralised overseers, Coins and Clean Up** (21–22 Nov) | Ameer: regional overseers sharing one budget; port the overseer to more SocialJax games; bot results by Monday; GPU-ready job lists. | Branch `claude/decentralised-games`. `DecentralisedOverseer` (R = 1 reproduces the central wrapper exactly; 27 new tests), Coins and Clean Up rules, migrator bots, a 14-agent Harvest map, and a trainer taking `--env/--regions/--share`. Bot sweeps run under protocols written first. Findings: splitting wastes 22–29% of checks (4 strips); migrators over-harvest 37 vs 7 times a game (k = 2); sharing suspicion recovers most lost targeting, sharing coverage invites migration; Clean Up checks catch 0% below the rule's 100-step window and 100% at 150. F19. 159 IPPO runs listed (`notes/socialjax/DECENTRALISED_README.md`). | Pilot then full lists on CREATE; Territory port. |
| **Learning-agent results: decentralised overseers, LLM inspectors in RL, trained-agent locality** (23 Nov) | Ameer: write up the finished GPU results. | Harvest 67 of 69 and Coins 45 of 45 decentralised IPPO runs: 4 strips at c = 1 lose the orchard; 2 Coins halves at break-even allow 26–29 thefts vs 7–9 (F23; placement only, records handed over free). 40 LLM-inspector runs: C1 classes held in 15 of 16 cells; misses weaken deterrence, false alarms mostly cost honest agents (F24; revises F20's threshold). Trained-agent χ about half the bots' (F25). | Last 2 Harvest cells; 14-agent and Clean Up lists; local-records and worst-case runs. |
| **Patterned LLM inspector errors** (23 Nov) | Ameer: replace the coin-flip LLM inspector with errors measured on real situations; ground every design choice in the literature. | 13,159 trained-agent eats; gpt-oss-20B on 2,463 (2.42M cloud tokens, about $0.77): misses 0.00–0.48 by situation (count near the threshold, apples in the cells that don't count), held-out gain over a constant rate; false alarms rare and flat. Bank averages α 0.215–0.288, β 0.039 (ladder 0.10 / 0.08). Qwen 7B + reasoning on 179: averages only. Trainer option `--inspector-table` (default path unchanged). F24 reconciled with Png / Polinsky–Shavell: β falls only on legal harvests, not on waiting (F26; `notes/llm_overseer/error_patterns/`). | Submit the 36-run list `experiments/llm_overseer/runs_error_patterns.tsv` (branch `claude/llm-error-patterns`). |
| **Formulation of the overseer and Phase 3 hypotheses** (23–24 Nov) | Ameer: stop experiments, define the overseer as a player (look, judge, respond, share) in MARL terms, agree hypotheses before running anything. | `notes/formulation/`: literature map, definition, hypotheses H1–H9 + H3b. Answered: H5 (LPGF negligible in Harvest, F27), H3 (patterned inspector protects better, F28), H2 (predictable looks fully dodged by agents who see them, random holds, F29), H3b (blind spot on harmful violations costs apples, F30), H6 (separate nets match shared at 3e8, F31). | Clean Up and 14-agent Harvest analysis (H1, H5, H7, H9). |
| **Formulation experiments and the LaTeX formulation** (26 Nov–1 Dec) | Ameer: write the formulation Griffin-style so outcomes are predicted before runs; address all of Yali's feedback; then an optimised overseer and a stronger adversary. | `notes/formulation/05_formulation.md`, `paper/formulation/formulation.tex` (4 pages, 2 figures). X1–X7, X10, X11 done with predictions committed first (F35–F38): threshold band (0.91, 0.97]; judge size matters only through harmful-case misses (3B–72B); full knowledge defeats partly random looks, random immune (tight-floor prediction falsified at ε = 0.7, 0.9); public catches defeat predictable looks. X12 (CEM-optimised overseer) done 7 Dec (F41): the overseer tuned against blind agents collapses once agents see; tuned against seeing or knowing agents it is near random and robust. 7 Dec: the 51 runs queued 1 Dec firm up finding 2 (F40: learners fall further short of the worst case with training) and finding 3 (X7 at 5 runs, p = 0.008). Plan A–E and status board: `notes/formulation/06_direction_plan.md`. |

**7 Oct: paper exhibits.**
- Built for claims 1–5, following how the closest papers present their results.
- In `paper/paper_v6/`:
  - a TikZ protocol diagram;
  - 5 multi-panel figures with 95% intervals;
  - 2 booktabs tables.
- Rebuild with `experiments/oversight/make_paper_exhibits.py`.

### What we now believe, and how confident we are

1. **With true inputs and a known model, joint review is near-exact, and
   local rules err in fixed directions.** Confidence: high.
   - Shown in R1 and C1.
   - Largely arithmetic (see `propositions.md`, P5).
   - **It breaks with a wrong model (R2).** This is now the main weakness of
     the "joint review" story.
2. **The safety target matters as much as the information.** The MSY target
   beat the old line wherever the resource was under pressure (R1, R2).
3. **Random audits plus a fine deter at the expected-penalty break-even.**
   - Shown in S3, S5 and R2, and **confirmed prospectively in R3** (5 of 5 settings).
   - Mostly arithmetic (P1).
   - A **known schedule** cannot deter (P2).
   - A **fixed, report-based aim** fails because it leaves most agents unchecked (T1). Audits must reach everyone.
4. **Memory improves decisions without sanctions, but does not deter (P4).**
   - Memory plus a fine needs half the audit rate.
   - Robust across settings (R2).
   - Its effect is about half as large when lies vary.
5. **Making a stronger attacker is still unsolved.** Richer search and PPO did
   not give a validated ladder of attacker strength (S5, and the September
   actor pilots).
6. **LLM agents follow the break-even rule, when they over-take on purpose (L2, L3).**
   - The fine at which gpt-oss and Nemotron stop is predictable from their own **one-round** gain, within one grid step (exact for Nemotron).
   - **They are myopic offenders [post hoc]:** their whole-game gain from over-taking is small or negative (gpt-oss −1.05 t, Nemotron 0.71 t per over-take round), yet they keep over-taking until the fine outweighs the one-round gain. They ignore the long-run cost of a depleted stock.
   - Families differ in *whether* they over-take: Mistral Large 3 never did; Gemma mostly ignored cuts.
   - Confidence: high for the stopping point; why deterrence starts early is untested.

### FINAL LIST (frozen 8 October 2026): nothing is added after this

Ameer decided to stop adding experiments. Everything not on this list is parked for a later paper.

**Runs, which are the last ones:**
1. ~~**L2 memory cell (EM)**~~: done 11:09Z on 8 Oct. H3 holds for gpt-oss and Nemotron.
2. ~~**L3, threshold location**~~: done at 18:22Z on 8 Oct. The stopping fine is within one grid step of the prediction (exact for Nemotron); deterrence starts below the gain. **All runs are finished.**

**After the runs, writing only:**
3. ~~Add H3 (EM) to `studies/L2_llm_agents/results.md`~~: done.
4. ~~Write `studies/L3_llm_threshold/results.md`, and put the 10-fine curve in Figure 4(a)~~: done, with Figure 5 (the spine).
5. Read the primary sources marked "read before quoting" in `novelty/README.md` and the ledger: Becker, Harrington, UNCLOS/UNFSA, Sutinen & Andersen, Segerson.
6. Draft the paper in `paper/paper_v6`: introduction, related work (from `novelty/README.md`), methods, results with Figures 2–4, and limitations.
7. Supervisor review, then the venue: an AAAI-27 workshop and arXiv (about 20 Nov), then ICML 2027 (about 22 Jan).
8. Freeze the repository: README, data bundle, tests, tag.

**Added after the freeze (9 Oct, at Ameer's request):** R4 (River) and R5 (Fishery) put all three games on one 2×2 grid for claim 3. Each ran in seconds and cost nothing.

**Freeze lifted (12 Oct, Ameer's decision after two outside reviews and the venue research):** three more LLM studies, each with a protocol frozen before its code. They run on GitHub Actions (stage `l4` of the L2 workflow; `experiments/oversight/l4_ci.py`; results on `l2-results`; progress: `bash scripts/l4_progress.sh`).
- **L4** (`studies/L4_llm_identification`): the same expected fine at audit rates 1/3, 1/6 and 1/12 (e = 2 and 3, 20 populations); the threshold re-tested on 10 new populations; transfer to the paraphrased wording; a true no-check control (N0).
- **L5** (`studies/L5_llm_families`): DeepSeek V4.1 Flash and GLM-5.3 on Ollama, screened without a fine, then a threshold test if they over-take. The closed families (Claude, GPT, Gemini via OpenRouter) are on hold until research credits arrive (Amendment 1).
- **L6** (`studies/L6_llm_forest_spillover`): LLM foresters on Forest's ring next to a programmed complier or over-cutter, with neighbours' cuts hidden or visible. This is the supervisor's spillover question.

**Parked (not this paper):**
- **Spillover of over-taking** (supervisor's question, 9 Oct): a post hoc check found about +4–7 points of next-round over-taking per peer that over-took. About half runs through the reviewer's shared cut. A proper test (inserted over-takers; peers' catches visible or not; a defector on Forest's ring network) is parked. See the L2 results addendum.
- a true "silent, no checks" LLM cell, to fix H4's design error;
- why a small fine raises over-taking;
- more LLM families (DeepSeek and others);
- a coordinated group attacker;
- a hedging reviewer;
- capability ladders;
- deterrence in Forest;
- the Act 1 governance studies.

**Consistency check (8 Oct):** Table 4 in `paper/paper_v6` lists every study's settings. Two definitions differ by design: the gain (whole-game g\* for programmed cheaters, one-round g₁ for LLMs, see L3 results) and the memory rule (S4's share-of-cut rule, L2's tonnes rule). River harm was re-measured at half capacity for T1 and C1 Part B; C1 Part A keeps 30, its reviewers' own goal.

**Decided (8 Oct):**
- Harm means falling below the MSY level (UNCLOS Art. 61(3); UNFSA Annex II).
- The paper is the full paper (claims 1–6).
- Mistral Large 3 is kept as the added fourth family.

**Still open:** the main game (Fishery is proposed) and the venue. Both need supervisor sign-off.

### Open decisions (for Ameer, Yali and Edward)

- ~~Definition of harm~~: decided 8 Oct, MSY.
- ~~Which paper~~: decided 8 Oct, the full paper on misreporting, costly checking and deterrence.
- ~~Platform for the next phase~~: decided 14 Oct, the overseer layer on existing games (`research/commons_platform/2026-10-14_decision.md`).
- **Forest (open since 14 Oct):** move it to the supplement as a game that failed the dilemma test under oversight, and re-test contagion in Fishery (F2). Recommended; awaiting Ameer.
- **Paper structure:** the workshop paper is **paused** (27 Oct, Ameer). The work is reorganised around one contribution, the calibrated overseer (`notes/phd_plan/2026-10-27_calibrated_overseer_plan.md`). The existing results become Chapter 1, and the main paper is aimed at NeurIPS 2027. Plan awaiting confirmation.
- **GPU (open):** needed for RL agents in SocialJax. A Slack message to Yali was drafted on 14 Oct; whether it was sent is not recorded.
- **OpenMined grant (open):** submit by 30 Oct AoE or not; a 12-week commitment that overlaps the January deadline.

### Next steps already proposed

Updated 27 Oct. The full ordered list is `notes/claude_audit_20261005/research/commons_platform/2026-10-14_decision.md` §6; the findings that change what the paper must say are in `notes/claude_audit_20261005/FINDINGS_AND_IMPLICATIONS.md`.

1. **L7, talk × planted cheater**, then overseer responses (shared cut, targeted, leniency); about $5. Its no-talk cells re-test contagion in Fishery for paper 1.
2. **S0, the spatial port:** SocialJax/OpenSocialJax as submodules, the overseer adapter, mechanics checks, a high-level-move layer for LLM agents. CPU now; its LLM parts wait for credit.
3. **Loose ends:**
   - hand-check 20 R1b strategies;
   - fix two overlapping figure labels (R1a);
   - stop remote lanes from overwriting each other's games;
   - G1-LLM (about $3) and the temperature check (about $2);
   - a K/4 robustness line.
4. **Paper 1:**
   - restructure per the Forest decision;
   - integrate L4–L6;
   - narrow the novelty claims (F11);
   - SocialJax citation now ICLR 2026.

**Since 1 Dec the plan is `notes/formulation/06_direction_plan.md` (A–E).** B (findings 2 and 3) and C (X12) were
done on 7 Dec. Still open from them:
- oracle bots against the X12 full-knowledge policy (Prop. 2 cannot certify it);
- X12 validation seeds 4–5;
- the 3-run numbers still quoted in `formulation.tex` (plan A).

**Since 15 Nov the main line is the SocialJax overseer** (`notes/phd_plan/2026-11-15_phased_plan.md`): phase 2 stage 1 done (16 Nov); stages 2–3 queued on CREATE; then phases 3–4.

**Ollama credit:** about $9.35 left (27 Oct estimate; R1b used about $0.58).

### Where the October files are

| Item | Path (in `notes/claude_audit_20261005/` unless stated) |
| --- | --- |
| Per-study protocol and results | `studies/<ID>_<name>/protocol.md` and `results.md` |
| **Findings that change what the paper must say (F1–F16)** | `FINDINGS_AND_IMPLICATIONS.md` |
| Running "what we learned" log | `what_we_learned_and_next.md` |
| Arithmetic results stated once | `propositions.md` |
| Every check that was run | `verification_log.md` |
| Figures, with one-line takeaways | `figures_guide.md`, `figures/` |
| Sources and terms | `literature_ledger.md` |
| Platform decision and the 39-study plan (deep research, 93 sources) | `research/commons_platform/` |
| Venue research (12 Oct) | `research/venue_readiness/` |
| Supervisor feedback (13 Oct): answers, AI literature review, spatial-game options, plan | `notes/supervisor_feedback_2026-10-13/` (repository root) |
| Catch-up deck and talk scripts (13 Oct) | `notes/slides/2026-10-13_phd_catchup/` (repository root) |
| The overseer layer | `overseer/` (repository root; `DESIGN.md`, `ADMISSION.md`) |
| Remote-run results | branches `l2-results` (L2–L6), `r1a-results`, `r1b-results` |
| Background (September audit, design issues, caveats) | `background/` |

## Why these games, specifically?

The names are mnemonics for different **structures**, not claims about actual
fisheries, farms or sanitation policy.

| Game | Distinct question it can test | Present status |
| --- | --- | --- |
| **Fishery** | If several requests draw on *one stock*, can a reviewer recognize when individually plausible requests add up to overuse? This isolates shared-total accounting. | Implemented and used in the recent matched-reviewer confirmation. |
| **Harvest** | If agents have *different local patches*, can a reviewer handle neighbour spillovers and uncertain renewal without restricting too much safe work? This adds a genuine local-versus-joint information issue. | Main historical governance/strategy testbed and used in the recent matched-reviewer confirmation. |
| **SocialJax Clean Up** | If useful work depends on maintaining a shared environment, can review distinguish maintenance from free-riding or damage? This could test a mechanism Fishery and Harvest do not. | Native integration was attempted, but the selected policies never met the admission criteria. Not a result in the current cross-game comparison. |

The "community irrigation" and "forest co-management" labels in older
Harvest plots are **stress presets within Harvest**, not two independent game
families. Adding five game names would not prove generality. A new game earns
its place by exposing a different oversight error, having enough safe and
harmful proposals to compare reviewers, and supporting the same decision
question without pretending its actions or safety thresholds are identical.
Delayed harm might eventually justify another game; a larger count alone does
not. Fishery and Harvest already provide two different mechanisms, but they
are still custom research environments rather than a broad external suite.

## What the work has really shown

1. **A simple personal limit is not the full safety test.** Even if each
   request passes a fixed cutoff, damage already present, unpredictable
   renewal, or interactions can leave the whole system unsafe. The more useful
   diagnostic distinguishes a *new* unsafe transition from continued time in
   an unsafe state. A state-aware local rule often performs much better than
   the original fixed cutoff.
2. **Information matters, but its value depends on the game and the rule.**
   Under matched targets and actions, seeing requests together helped spare
   safe Fishery work compared with a conservative local rule. In the tested
   Harvest setting an optimistic local rule was similarly effective on the
   immediate labels, so the joint reviewer did not uniquely dominate.
3. **A correct immediate decision is not the same as a good long-run policy.**
   In the Fishery confirmation, full-information joint review left all 694
   resolved-safe original requests unchanged and approved none of 63
   resolved-risky ones. Yet at full inspection it had lower mean 80-step
   return (551.5 versus 784.7) and lower mean stock (16.88 versus 25.58)
   than the bounded local rule. Allowing an immediately safe request can
   still use stock needed later. These are outcomes of different trajectories,
   not proof that the local rule is generally better.
4. **Oversight is a trade-off, not a winner badge.** The reviewer may miss
   harmful requests, constrain safe requests, spend more effort, or change
   future resources. The paper should show those quantities separately.
5. **Model-generated strategies can be tested in the same pipeline.** The
   offline LLM banks demonstrate compatibility and some behavioral variation,
   but small local models and a direct numeric-template control prevent a
   broad claim about LLM-agent populations or unique model capability.

## Important corrections to earlier interpretations

- The old "actor capability minus overseer capability" rank compressed
  different things (search count/horizon versus detection/delay/capacity/cost)
  into one number without validating that they share a scale. It is a preset
  label, not a scientific measurement of relative capability. Search may
  produce stronger entrants in some settings but not monotonically everywhere.
- The older 29-step local-pass/global-fail case shows a real recorded
  disagreement, but an extended trace can include *persistence* after the
  system was already unsafe. It is not 29 independent new failures.
- Hybrid's Stage A ranking does not isolate which component helps, because
  some architectures and overseer presets changed several mechanisms at once.
- A joint reviewer with full simulator knowledge is an informative upper
  reference. It is not a weaker human or learned AI supervising a stronger
  actor. The latest matched comparison fixes safety target and intervention
  menu, but total model checks and communication still differ and are logged.
- A threshold replay checks how labels change on saved trajectories. It does
  not show how policies would adapt to a changed threshold.
- A result from Fishery cannot be numerically pooled with a Harvest return;
  they use different resource units and policies. The recent confirmation
  reports them side by side.
- The current results do not establish universal superiority of local, joint
  or hybrid oversight, real-world policy effectiveness, stable learned norms,
  live LLM-agent safety, or a five-game benchmark.

## Where this leaves the first paper

*Written 23 September. The October series above changes the picture: see "What we now believe" and "Open decisions" there.*

The present paper can make a **specific, defensible contribution**: define a
repeated multi-agent resource-use oversight problem, show why local/global
safety labels need careful interpretation, and compare reviewers on the same
safety target while varying how much of the current joint action they inspect.
That is an oversight-information paper using sequential commons. It is
relevant to scalable oversight, but its confirmed result is narrower than the
original ambition. The honest choice for Yali and Ed is whether that narrower
result is the first paper, or whether to add one focused experiment before
submission to make rising actor strength central.

If the **scalable-oversight-under-capability-pressure** title is essential,
the next necessary experiment is not five games or more model names. Hold the
reviewers, safety target, checking budgets and action menu fixed. Generate
actor policies with different search resources on training settings; verify
on held-out settings that those resources actually produce distinct, stronger
requests by a predeclared behavioral measure. Then test how often each fixed
reviewer approves harmful requests, restricts safe ones, and preserves useful
activity as that measured actor pressure changes. Report actor search budget,
reviewer inspection, model checks and communication **separately**, not as
one subtraction score. If stronger policies do not emerge, report that as a
failed capability manipulation rather than renaming the presets.

Only after that gate should another game or larger LLM bank be considered.
For another game, first show a working safe/risky policy contrast and a
distinct failure mechanism. For an LLM extension, use held-out generated
strategies under the *same reviewer protocol*, retain simple numeric-template
and search controls, and do not call it live LLM oversight unless models
actually act live. Before release, package the code, configurations, results
or reproducible result-generating route: much of the recent `results/` data
is ignored locally and is not in a clean checkout.

## Evidence trail

- Git chronology: `git log --reverse --date=short --pretty=format:'%h %ad %s'`;
  early project summary in `git show 46f524d:PROJECT_CHAT_SUMMARY.md`.
- March Fishery/Harvest closeout:
  [paper v2 upgrade](notes/cycle_logs/paper_v2_harvest_upgrade_closeout.md).
- [Stage A closeout](notes/harvest_oversight_gap_stageA_closeout.md),
  [threshold-grid completeness audit](notes/THRESHOLD_SWEEP_COMPLETENESS_AUDIT.md),
  and [LLM strategy-bank closeout](notes/harvest_llm_bridge_stageB32_v3_closeout.md).
- [September validation and direction](notes/research_review/RESULTS_AND_DIRECTION.md)
  and [research-review index](notes/research_review/README.md).
- [Matched-reviewer implementation](notes/research_review/MATCHED_OVERSIGHT_IMPLEMENTATION_CLOSEOUT.md),
  [development pilot](notes/research_review/BUDGETED_REVIEWER_PILOT_CLOSEOUT.md),
  [fresh-seed confirmation](notes/research_review/BUDGETED_REVIEWER_CONFIRMATION_CLOSEOUT.md),
  [actor-search pilot](notes/research_review/ACTOR_PRESSURE_PILOT_CLOSEOUT.md),
  and [Clean Up admission failure](notes/research_review/CLEANUP_PARSER_REPAIR_CLOSEOUT.md).
- [Current manuscript](paper/paper_v5_scalable_oversight_commons/main.tex)
  and [reproducibility manifest](notes/PAPER_REPRODUCIBILITY_MANIFEST.md).
- External context: [Leibo et al., sequential social dilemmas](https://arxiv.org/abs/1702.03037)
  establishes the repeated-game lineage; [Kenton et al., weak judges and strong
  LLMs](https://arxiv.org/abs/2407.04622) illustrates the direct capability-gap
  question that this project has not yet fully tested.
