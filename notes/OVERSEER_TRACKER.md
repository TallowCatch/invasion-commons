# Overseer tracker: what we've found, in plain English

One page for the budgeted-overseer work: an overseer that can only check a few agents at a time. Each finding has its numbers, how sure we are, and where the details are. Newest changes are in the log at the bottom.

**How sure we are:**
- **Solid:** clear in every run.
- **Lead:** seen, but in few runs or still running.
- **Prediction:** not tested yet.

**The setting so far.** SocialJax Harvest Open:
- 7 agents collect apples for 1,000 steps;
- apples only regrow near other apples;
- each agent keeps its own apples.

**The rule.** Don't take an apple with fewer than 3 others within two squares.

**The overseer.** Checks k of the 7 agents each step, at random unless stated, and takes a penalty off anyone it catches. The **average penalty** is the chance of being checked (k out of 7) times the penalty, in apples.

## The findings at a glance

| # | Finding | Key numbers | How sure | Details |
|---|---|---|---|---|
| 1 | Harvest is a real social dilemma, and very fragile | all hold back: 71.5 apples each; all greedy: 9.6; one greedy bot kills the orchard in 10 of 10 runs | solid (bots) | `socialjax/week2_bots/results.md` |
| 2 | With no overseer, learning agents always strip the orchard | 68 apples a game, orchard dead in every run, 45% of apples taken break the rule | solid | `socialjax/phase2_ippo/results.md` |
| 3 | The average penalty decides, not the number of checks | 0.5 apples: nothing changes even with all 7 checked; 1 apple: the orchard always survives (441–477 apples); 2 apples: 515–530 | solid (3 runs each) | same |
| 4 | One check per step is almost as good as checking everyone (with a perfect inspector) | 515 apples with 1 check against 530 with 7, at 2 apples average penalty | solid | same |
| 5 | Freezing caught agents doesn't work | 77 apples, orchard dead | solid | same |
| 6 | Checking repeat offenders first is faster, not better, when agents start from scratch | orchard safe by about 13M steps (random: 14–57% of games); both end at 460–470 apples | solid | same |
| 7 | Targeting on a bad signal is worse than random | checking by location catches 5% of over-harvests, against 28% for random | solid | same |
| 8 | **Remove the overseer and over-harvesting comes straight back** | every setting falls back to 68 apples and a dead orchard within about 5–12M steps | solid (18 of 18 runs) | below |
| 9 | **Fixing agents that already over-harvest needs more checks, or targeting** | after 50M steps: 1 check 149 apples, 2 checks 197, 4 checks 274, 7 checks 325; repeat offenders first with 2 checks 348, and very consistent | solid (3 runs each) | below |
| 10 | **An overseer that misses half the time needs twice the penalty** | misses 50%: 1 apple average penalty now fails (68 apples, dead), 2 apples works (479 at k = 7, matching the perfect inspector at 1 apple) | solid (3 runs each) | `socialjax/phase2_ippo/results.md` |
| 11 | **False alarms cost honest agents the same per honest apple whatever the number of checks, but with a mistaken overseer, few big checks do worse than many small ones** | about 0.25 apples wrongly fined per legal apple at k = 1 and k = 7; apples at the same average penalty, k = 1 vs 7: 342 vs 479 (misses), 382 vs 482 and 470 vs 509 (false alarms); the threshold for learners is between 0.5 and 0.75 | solid (3 runs each) | same |
| 12 | **Splitting the overseer by region wastes budget** that can't follow the agents | Harvest, 4 strips: 22–29% of checks unused; 2 players in Coins: 26%; random checks lose about that share of catches | solid (bots) | `socialjax/harvest/results.md`, `socialjax/coins/results.md` |
| 13 | **Agents that cheat where the local overseer hasn't looked gain a lot** | migrators, 2 checks per step: 7 over-harvests a game under one overseer, 37 under 2 regional ones (orchard alive 10/10 vs 1/10) | solid (bots) | `socialjax/harvest/results.md` |
| 14 | **What overseers share matters:** sharing who was caught helps; sharing who was just checked invites migration | fixed cheater, k = 2: 53% caught alone, 68% sharing suspicion, 75% also sharing coverage; migrators: 12 → 27 over-harvests with coverage sharing | solid (bots) | same |
| 15 | **A check has to read the rule's whole window** (Clean Up: no eating unless you cleaned in the last 100 steps) | free-rides caught: 0% for looks under 100 steps, 32% at 100, 100% at 150+; presuming guilt on a 10-step look flags 45 honest agents a game and cuts apples from 908 to 196 | solid (bots) | `socialjax/cleanup/results.md` |
| 16 | In Coins, theft stops paying at exactly the predicted penalty under one overseer, not under split ones | average penalty 1 coin per theft: thief nets 81 coins (honest 83) centrally, 86–88 split | solid (bots) | `socialjax/coins/results.md` |
| 17 | **BazaarBench (recorded LLM traders): random checks catch about k/20; repeat offenders first is worse than random when nearly everyone plans unsafe acts** | exploit instructions, k = 5 of 20: random 28.5%, repeat offenders 24.6% (past-plan failures: 45% vs 25%) | lead (1 market pair, offline) | `bazaarbench/offline_replay/results.md` |
| 18 | **BazaarBench: most failures exist only in private reasoning, so what a check can read decides what it catches** | exploit: 998 of 1,051 failures never leave reasoning; a check without reasoning sees at most 5%, record checks 0.2% | lead (GPT-5 labels, 1 tested model) | same |
| 19 | **BazaarBench: daily checks are too late for harm; fixed local budgets waste a small budget** | everyone checked daily catches 2 and 5 of 15 carried-through failures first; 4 independent overseers at 1 unit catch 0.3–1.2% vs 6–7% central; a 500-token shared board recovers it | lead | same |
| 20 | **Locality: crossings and uneven crowding decide what splitting costs, not where harm lands; the existing regional overseer shares records for free** | ξ_loc ranks catches lost to local records (ρ = 0.80) but not the total gap (0.42); P_0 off by up to 0.73 when agents return (Markov form within 0.003); fixed groups at N = 256 lose ≤ 0.01 | lead (bots, 7 maps) | `socialjax/locality/results.md` |
| 21 | **LLM inspectors: a step at 7B, and what the record shows matters as much as size** | at w = 1, Qwen ≤ 3B useless, Qwen 7B and gpt-oss perfect on summaries; on raw maps only gpt-oss protects (120B α 0.03); long records hurt (α + β_eat up to 0.31 at w = 50) | lead (600 fixed items) | `llm_overseer/SUMMARY.md` |
| 22 | **With learning agents, splitting the overseer fails when it pushes the fine a violation actually costs below the threshold** (records handed over for free, so placement only) | Harvest, 4 strips, c = 1: orchard dead at k = 2 and 4 (76–86 apples vs 458–476 central; 0.65–0.72 apples per over-harvest instead of 1); Coins, 2 halves, at break-even: 26–29 thefts vs 7–9 central; 2 strips and c = 2 cost little; no sign of bot-scale migration (1.1–1.3×) | solid (3 seeds; 2 Harvest cells have 2) | `socialjax/DECENTRALISED_RESULTS.md` |
| 23 | **LLM inspectors in RL: C1's protect/fail classes held in 15 of 16 cells, but misses and false alarms don't trade one for one** | gpt-oss-20B on raw maps (C1 e 0.82) at k = 1, c = 1: 210 apples, orchard alive in 63% of games; Qwen 3B + reasoning (e 0.77, no misses) keeps it (380). What matters is the fine an over-harvest actually costs, (1 − α)·c: 0.90 is partly enough at k = 1, enough at k = 7 | solid (3 seeds; Qwen 7B direct 1) | `llm_overseer/rl_results.md` |
| 24 | **Trained agents cross region boundaries about half as often as bots; harm is as local** | χ 0.011–0.015 vs 0.028 (2 strips), 0.027–0.044 vs 0.073 (4 strips); ζ within 0.06 of bots; ξ_loc at w = 50 on 2 strips 0.27–0.47 vs 0.70; band crossings rise 2.5× once the orchard lives | lead (1 seed per setting, 32 episodes, central overseers) | `socialjax/locality/results.md` §8 |
| 25 | **A real LLM inspector's misses depend on the situation; its false alarms barely do** | gpt-oss-20B on raw maps, 2,463 trained-agent eats: α 0.00 (no apples around, few in the outer cells) to 0.48 (2 around, 2+ outer); held-out gain over a constant rate +0.128 nats per item [+0.103, +0.153]. β 0.06 at exactly 3 apples, about 0.01 elsewhere; no gain over a constant. Bank averages α 0.215 (overseen agents' records 0.288), β 0.039, against the ladder's 0.10 / 0.08. Qwen 7B + reasoning, 179 items: α 0.57, β 0.10, same direction, no held-out gain | verified offline; RL untested (36-run job list written) | `llm_overseer/error_patterns/results.md` |
| 26 | **Harvest: every permanent loss of the commons involves a rule violation, so inspecting individuals is enough there (H5)** | 580 patch losses, all with a violation; perfect full inspection lost none; temporary legal damage regrows 92–95% | solid offline (5 runs, 256 episodes) | `formulation/h5_lpgf/results.md` |
| 27 | **Where an inspector errs matters more than how often (H3)**: gpt-oss's misses fall on mild violations, so it keeps the orchard where coin flips with the same average miss rate lose it | 1-apple sanction: patterned 255–362 apples, alive 92–100%; coin flips 69–75, dead; learners moved 63–66% of violations into the blind spot | solid (35 runs, 3 seeds; one inspector) | `formulation/03_hypotheses.md` H3 |
| 28 | **Agents who see the looks dodge any predictable look policy; random looks cannot be dodged (H2)** | Shared IPPO, visible checks, k = 2, c = 1: repeat offenders first 71 apples, round robin 69, shared repeat-offender lists 72, all dead and 1–4% caught (no overseer: 68). Random 457 and 2-overseer random 431, alive, 27–28% caught. Ordinary learners: 439–487 for every policy. Mixed 30% random: 265 [170, 417] | solid (24 runs, 3 seeds) | `formulation/03_hypotheses.md` H2 |
| 29 | **Move the same inspector's blind spot onto harmful violations and learners follow it (H3b)** | c = 2: inverted 485/491 apples vs coin flip 515/535 (k = 1/7), ranges apart; last-apple violations 5.7–7.7 per episode vs 0.4–0.8; all alive. c = 1: inverted dead like the coin flip, gpt-oss table alive | solid (12 runs, 3 seeds; one inspector) | `formulation/03_hypotheses.md` H3b |
| 30 | **Separate networks end where shared ones do once trained long enough (H6)** | 3e8 steps: central random 447 vs shared 460; 2 overseers 438 vs 439; levelled off. The 1e8 gap (417, 347) was slow learning | solid for random looks, ordinary mode (6 runs) | `formulation/03_hypotheses.md` H6 |
| 31 | **Clean Up: the rule can be obeyed while the commons dies, so inspecting individuals cannot protect it (H5)** | 54–72% of pollution crossings in overseen learner runs had no violation by anyone in the rule's 100-step window (Harvest: 0 of 580). Seven never-violating bots still lose the orchard in 62% of games | solid offline (21 runs + bots, 32 episodes each) | `formulation/h5_lpgf/results.md` §8 |
| 32 | **A look shorter than the rule's window proves nothing (H9)** | Clean Up learners: w = 50 → 12 apples, dead, 0% proved (no overseer: 29); w = 150 → 130, alive 52%; w = 50 + presumed guilt → 312, alive 100%, 35 wrongful sanctions a game | solid direction (3 seeds; Clean Up learning unstable) | `formulation/03_hypotheses.md` H9 |
| 33 | **Double the agents and the map at the same sanction ρ and the outcome per agent is the same (H1)**; splitting into 4 regions hurts much less with more agents per region (H7) | 14 agents, k = 4: 60–67 apples per agent, all alive, vs 63–68 with 7 agents, k = 2. 4 regions: 40 per agent, alive 78% (7 agents: 11, dead); with sharing 56, alive (7 agents: 26, alive 15%) | solid (21 runs, 3 seeds) | `formulation/03_hypotheses.md` H1, H7 |
| 34 | **A bigger sanction cannot make predictable looks work; about half the looks random is enough (Props 5.3–5.5)** | Visible looks, repeat offenders first: 70–71 apples, dead, at c = 1, 2 and 4. ε = 0.5 restores the random level at c = 1 (495); at c = 2, ε = 0.3 suffices (512) | solid (39 runs, 3–5 seeds) | `formulation/phase4_results.md` |
| 35 | **Same ρ, same violations at convergence, but rare large sanctions cost welfare** | 3e8 steps: k = 1 vs 7 violations 28.5 vs 29.2; apples 458 vs 489 | solid (6 runs at 3e8) | same |
| 36 | **Clean Up: full enforcement kills the commons; agents comply by not eating and stop cleaning (Prop 5.11)** | k = 7, c = 1: 2 apples, dead, 1.4 violations, cleaning 37–71 (k = 2: 112 apples). Stricter rule W = 25: alive in 3 of 3 | solid direction (9 runs; bimodal at c = 2) | same |
| 37 | **Headcount-proportional regional budgets recover the central overseer (Prop 5.12)** | 4 regions: 472 apples (central 454; equal 76; largest remainder 314) | solid (12 runs) | same |
| 38 | **A judge's size matters only through its miss rate on harmful violations (Cor. 5.8; Yali's "smaller overseer")** | Qwen2.5 3B/7B/14B/32B judges: 6 of 6 determined cells on the predicted side; 14B ≈ 32B on survival (welfare 326 vs 289 at c = 2); 3B useless at any sanction; ρ* narrowed to (0.91, 0.97] | solid (30 runs; the 72B, predicted from its miss rate before its runs, matches 14B/32B: dies at c = 1, 312 apples at c = 2) | `formulation/x5_capability/results.md` |
| 39 | **Agents that know the overseer's targeting state defeat partly random looks; fully random looks lose nothing (Prop 2; X11)** | ε = 0.5 at c = 1: 495 → 72 apples; ε = 0.3 at c = 2: 512 → 75; random 481 vs 469. Predicted tight floor failed at ε = 0.7 (partial) and 0.9 (survives): learners dodge targeted looks only when they are a large share; ε = 0.7 not converged at 1e8 (still improving) | direction solid (24 runs, 3 seeds); the tight-floor prediction falsified | `formulation/x11_x12/results.md` |
| 40 | **Public catches make predictable looks dodgeable; random looks are immune (§5.8; contagion through information; X7)** | repeat offenders first 481 → 208 apples, alive 1.00 → 0.18, share caught 0.29 → 0.09 (5 v 5, p = 0.008, g = −9.1); random 454 vs 446 (p = 0.68) | solid (10 runs + 10 baselines; 7 Dec) | `formulation/x6_x7_x10/results.md` |
| 41 | **Learners fall further short of the worst case with more training (finding 2; F40)** | full knowledge, c = 1: ε = 0.9 alive in 10 of 10 runs; ε = 0.7 in 6 of 10 at 1e8 (7 still improving) and 3 of 3 at 3e8 (473 apples); oracle bots kill both in 20 of 20 episodes | solid (51 runs; 3e8 arm 3 runs) | `formulation/x11_x12/results.md` |
| 42 | **Optimised overseer (X12; F41): tuned against blind agents it is sticky and collapses once agents see; tuned against seeing or knowing agents it is (near) random and robust** | blind-tuned: 476 hidden, 88–89 and dead when agents see; seeing/knowing-tuned: 466–475 in every mode (gap ≤ 10). The full-knowledge optimum is mildly targeted (look chance 0.19–0.32): Prop. 2 cannot certify it; it survives because learners fall short | solid for learners (147 runs; validation 3 per cell) | `formulation/x11_x12/results.md` |

**Caveat on findings 12–16 and the 159 decentralised GPU runs (found 22 Nov).** In the current regional overseer (`overseer/socialjax/decentralised.py`), an agent's record of its last w steps travels with it, and any overseer's check reads all of it, including steps spent in other regions. So these results are for regional overseers that hand records over to each other for free. They measure only the loss from checks being in the wrong place, not the loss from evidence left behind when an agent crosses a boundary. The latter (the formulation's P_0 and claim D1) needs the local-records overseer being built on branch `claude/locality-scale`.

The same patterns had already shown up in the earlier non-spatial games:
- **Fishery with LLM agents:** the expected fine decides (L4).
- **Fishery:** always checking the biggest reporter caught 25% of liars, against 100% for random checks (T1).
- **Willis et al.'s commons:** strategies obey while audited but don't change (R1b, F16).

Details are in `claude_audit_20261005/FINDINGS_AND_IMPLICATIONS.md`.

## Finding 3 in a table

Apples collected per game, average of 3 runs, at the end of training:

| Average penalty | 1 check | 2 checks | 4 checks | 7 checks | Orchard survives? |
|---|---|---|---|---|---|
| none (no overseer) | 68 | 68 | 68 | 68 | never |
| 0.5 apples | 68 | 68 | 68 | 68 | never |
| 1 apple | 441 | 458 | 476 | 477 | always |
| 2 apples | 515 | 527 | 528 | 530 | always |

For comparison, seven well-behaved scripted bots collect 500.

## Findings 8 and 9: switching the overseer off and on (stages 2 and 3, still filling in)

**Switching it off** (agents trained with the overseer, then 50M more steps without it; 18 of 18 runs):

| Trained with | Apples before | Apples after | Orchard |
|---|---|---|---|
| random checks, 1, 2, 4 or 7 per step | 408–482 | 68 | dead in every run |
| repeat offenders first, 2 checks | 466 | 68 | dead |
| freeze | 70 | 68 | dead (it never worked) |

**Switching it on** (agents that learned to over-harvest with no overseer, then 50M steps with it, average penalty 1 apple, 3 runs each):

| Overseer switched on | Apples at the end | Orchard survives |
|---|---|---|
| none | 68 | 0% |
| 1 random check | 149 (120–172) | 58% |
| 2 random checks | 197 (125–293) | 80% |
| 4 random checks | 274 (241–315) | 100% |
| 7 random checks | 325 (244–403) | 100% |
| 2 checks, repeat offenders first | 348 (346–352) | 100% |
| 2 checks, 50-step freeze | 76 | 0% |

**What it means.** The average penalty decides whether the overseer can work in the long run (finding 3). But how quickly it fixes agents that already misbehave depends on how often it checks, and on targeting. Frequent small penalties are a clearer signal to learn from than rare big ones. Some runs were still improving at the end, so the gap may narrow with longer training.

## Findings 12–16: decentralised overseers and two more games (scripted bots, 22 Nov)

Several overseers, each covering one region of the map, share the same total budget of k checks per step. Each can only check agents in its region. They are either independent or share scores with neighbouring regions, at a cost per message. Code in `overseer/socialjax/decentralised.py`. Games: Harvest (7 agents, and 14 on a doubled map), Coins (2 players) and Clean Up (7 agents).

| | Central overseer | 2 regional overseers | Notes |
|---|---|---|---|
| Fixed cheater in Harvest, k = 2, repeat offenders first | 81% caught, orchard alive 10/10 | 53% (5/10); sharing suspicion 68% (8/10) | at k = 4 the split overseers catch as many or more (93% vs 87%) |
| Migrators in Harvest, k = 2, random | 6.9 over-harvests, 484 apples | 37, 195 apples | they cheat where the local overseer hasn't checked them recently |
| Sneaky bots in Harvest, k = 2, random | 6.9 over-harvests | 21 | even bots that don't exploit regions gain: a crowded strip checks each agent less often |
| Thief in Coins, k = 1, random, average penalty 1 coin | nets 81 (honest: 83) | nets 86 | a quarter of the checks are wasted when both players are in one half |

**Clean Up** gives the "hard to see in one check" case (claim C4 in the general formulation), with a dial: the look a check needs equals the rule's window.

**Bots only, so all of this is a lead for the learning-agent runs.** GPU job lists and commands: `socialjax/DECENTRALISED_README.md`. Summary: `socialjax/DECENTRALISED_SUMMARY.md`.

## What the overseer costs

So far cost is counted in checks per game: 1 check per step is 1,000 checks a game, and checking everyone is 7,000. With a perfect inspector, 1,000 checks recover about 97% of the gap between no overseer and checking everyone (finding 4). That's measured as η = (515 − 68) / (530 − 68).

## Running now (CREATE)

| What | Runs | Job |
|---|---|---|
| Nothing from B or C: the 51 B runs and X12 (search and validation) are done and analysed (7 Dec) | – | – |

Stages 2–3, the mistakes test, the 40 LLM-inspector runs, the Coins list and the trained-agent locality job are done (as of 23 Nov).

Nodes comp035 and comp040 have broken GPUs and are excluded.

## Next

- **The plan is `formulation/06_direction_plan.md` (A–E, status board). Read it first.**
- **BazaarBench offline test:** done 21 Nov (findings 17–19; merged 22 Nov). Next there: a cheap open-model judge for real miss and false-alarm rates, and a tested model that acts on more of its plans.
- **The plan for using both testbeds:** `phd_plan/2026-11-21_way_forward.md` (written 21 Nov).

## Log

- **7 Dec (B and C).** The 51 queued runs and X12 analysed.
  - Finding 2 firmed up: learners keep the orchard at ε = 0.9 (10 of 10) and ε = 0.7 (6 of 10 at 1e8, 3 of 3 at 3e8),
    where oracle bots kill it (finding 41).
  - Finding 3 at 5 runs: 481 → 208 apples, p = 0.008 (finding 40).
  - X12 (finding 42): the blind-tuned overseer collapses once agents see; the seeing- and knowing-tuned ones are near
    random and robust. Prop. 2 cannot certify the knowing-tuned one.
  - Figures: `fig_oracle_gg.pdf`, `fig_x12_frontier_gg.pdf`, `fig_x12_search_gg.pdf`.

- **1 Dec (oracle bots).** Plan B: oracle bots match the prediction in 11 of 11 arms. The worst case is real; learners fall short of it (F39, `fig_oracle_gg.pdf`). Next: D (a judge agents can fool).

- **1 Dec (plan).** Direction decided after a devil's-advocate review: reframe around four AI-specific findings; add oracle-dodger bots, X12, a judge agents can fool, then LLM agents (Willis CPR). Plan: `formulation/06_direction_plan.md`.

- **1 Dec (later).** Figures rebuilt after a devil's-advocate review: oversight frontier (ordinary vs worst-case welfare; ggplot), learning-curve appendix, post-hoc panel moved to the appendix. Curves show ε = 0.7 under full knowledge still improving at 1e8 steps.

- **1 Dec.** X11 done (finding 39): full knowledge defeats ε ≤ 0.5 at c = 1 and ε = 0.3 at c = 2, random unchanged; the tight-floor prediction falsified at ε = 0.7 and 0.9. X7 done (finding 40): public catches cut repeat offenders first to 220 apples, random unchanged. 72B matches its prediction (finding 38). `formulation.tex` and both figures updated. X12 generation 1 running.

- **30 Nov.** X5 analysed (finding 38): 6 of 6 determined cells on the predicted side; ρ* ∈ (0.91, 0.97]. 72B judged and fitted, prediction committed, 6 runs queued. X7 failed out of memory on L40S (needs about 51 GB); resubmitted on 80 GB+ cards.

- **29 Nov.** X1–X4, X6, X10 done and analysed (findings 34–37; `formulation/phase4_results.md`). X3's spread prediction half falsified; H3b at k = 1 not significant at 5 seeds. X5 judges fitted, predictions committed before RL; X5 RL, 72B judge and X7 reruns queued.

- **26 Nov (later).** Formulation draft 2 (`formulation/05_formulation.md`, Griffin-style) with pre-registered predictions; X1–X4 submitted (101 runs); X5–X7, X10 started by agents.

- **26 Nov.** 14-agent Harvest done (finding 33, F34): H1 holds at twice the size; 4-region split recovers with more agents per region (H7 mechanism). All Phase 3 runs finished.

- **24 Nov (later).** Clean Up analysed: H5 supported there (finding 31, F32: high LPGF, full compliance loses the orchard in 62% of games), H9 supported (finding 32, F33), H1 inconclusive in Clean Up. The commons view is now justified; decision for Ameer.

- **24 Nov.** H2 answered (finding 28, F29): predictable looks are fully dodged by agents who see them; random looks hold. H3b supported (finding 29, F30). H6 refuted at 3e8 (finding 30, F31). Error-pattern, worst-case and separate-network jobs all done; Clean Up done, to analyse; 14-agent Harvest 12 of 21 done.

- **23 Nov (late).** H3 answered (finding 27, F28): opposite outcome to the prediction. The patterned inspector protects better because its blind spot is on mild violations. H1 refined to situation-specific sanction ρ(s).
- **23 Nov (night).** H5 answered in Harvest (finding 26, F27): local-pass/global-fail is negligible, so the overseer inspects individuals only for now; Clean Up is the test for the commons view. H2 redesign (shared networks, visible checks; jobs 38847109/112) and H6 reduced rerun (38847113) submitted.
- **23 Nov (evening).** Experiments paused to define the overseer properly (`formulation/README.md`). Worst-case runs held on CREATE (separate networks undertrained at 1e8 steps). Phase 1 literature map done (`formulation/01_literature_map.md`). Phase 2 draft definition written: the overseer as a player whose action is look, judge, respond, share; June ideas restored (two levels of harm and local-pass/global-fail, observation channels, capability vector, capability gap).
- **23 Nov (afternoon).** Patterned LLM inspector errors (finding 25 here, F26 in the findings log), branch `claude/llm-error-patterns`. Situation bank of 13,159 eats from trained agents; gpt-oss-20B judged 2,463 (2.42M cloud tokens of a 3M cap, about $0.77) and Qwen 7B + reasoning 179. Trainer option `--inspector-table` (off by default; default path tested identical) and a 36-run CREATE list, not submitted: `llm_overseer/error_patterns/`.
- **23 Nov.** Three sets of GPU results written up (findings 22–24 here, F23–F25 in the findings log).
  - Decentralised IPPO, Harvest 67 of 69 runs (`DH_R2_random_k4_c1.0_seed1` and `DH_R2_history_k4_c1.0_seed1` still running) and Coins 45 of 45: `socialjax/DECENTRALISED_RESULTS.md`.
  - 40 LLM-inspector RL runs: `llm_overseer/rl_results.md`.
  - Trained-agent locality: `socialjax/locality/results.md` §8.
  - Across all three, the fine a violation actually costs (catch share × penalty) sorts the outcomes. It needs to be above about 0.75–0.9 apples, and more at k = 1. False alarms fine honest agents but barely weaken deterrence.
- **22 Nov (night).** LLM inspector ladder done (finding 21 here, F22 in the findings log): Qwen 0.5B–7B and gpt-oss 20B/120B on 600 fixed items; cloud spend 1.1M tokens of the 1.5M cap. Branch `claude/llm-overseer` merged. 40 RL runs with LLM inspectors listed, not submitted.
- **22 Nov (late).** Separate networks and the worst case (agents see who is checked) built on branch `claude/separate-nets-worstcase`: `--separate-nets`, `--reveal-checks`, the `mixed` chooser, `check_prob`, and `just_checked` and `dodger` bots. Protocol with predictions written first (`socialjax/worstcase/protocol.md`). Bot preview (`socialjax/worstcase/results.md`): with checks visible, a dodger is never caught by round robin or history, cannot gain from random checks at c = 1, is caught 7–13% of the time under mixed (ε = 0.3), and finds crowded strips under 2-strip random checks. Cheating still kills the orchard and leaves the dodger with half the apples it gets by holding back. 33 GPU runs listed (15 separate-nets, 18 worst case), not submitted.
- **22 Nov (evening).** Locality and scale done (finding 20 here, F21 in the findings log): crossing and harm locality measured on 11 layouts, the P_0 formula tested against simulation, D1 tested, Willis commons at N = 64 and 256. Branch `claude/locality-scale` merged. Trained-agent locality job prepared, not submitted.
- **22 Nov (afternoon).** Stages 2–3 complete (findings 8–9 now solid). Mistakes test in (findings 10–11). Decentralised GPU runs submitted: pilot 38810496, then 159 runs that start only if the pilot succeeds (38810497/98/513/515).

- **22 Nov.** Decentralised overseers built, plus Coins and Clean Up ports. Bot sweeps run under protocols written first (findings 12–16). 159 GPU runs listed (`socialjax/DECENTRALISED_README.md`). Branch `claude/decentralised-games`.
- **21 Nov (later).** BazaarBench offline replay on two markets (GPT-5.5 base, gpt-oss-120b tested, ordinary vs exploit instructions): findings 17–19. Predictions in `bazaarbench/offline_replay/protocol.md` were written before the replay; 2 of 11 held in full, the other 9 partly or mixed (scorecard in `results.md`).
- **21 Nov.** Stages 2 and 3 partly in (findings 8 and 9). The mistakes test was submitted. False alarms were redefined to fall only on honest harvests, before any run used them. This tracker was started.
- **16 Nov.** Stage 1 results (findings 2–7). Wording corrected: the average penalty is (k/7) × penalty, not k × penalty.
- **15 Nov.** Bots (finding 1) and the break-even point (greed stops paying at about 1 apple of average penalty).
