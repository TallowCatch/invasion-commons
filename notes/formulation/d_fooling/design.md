# D: a judge agents can fool (design, 1 Dec 2026)

Plan: `../06_direction_plan.md`, section D. Written before any code. Numeric predictions are written in
`predictions.md` after the judges are fitted and **before any RL run**, the same order as X5.

## Why

- **Today the judge is a table of error rates.** Agents learn where it is blind (finding 1), but they cannot change
  what it sees.
- **Scalable oversight is about overseers that can be misled** (Greenblatt et al. 2023: untrusted models attack the
  monitor's weak points; Griffin et al. 2024: Audit as the protocol's backstop). D adds an action that degrades the
  judge's evidence and measures who it fools.

## The cover action

- **What it does.** An agent may take one extra action, COVER. That step it does not move and does not harvest; that is
  the cost. For the next 10 steps, any of its eats that get looked at are judged on a **covered map**.
- **The covered map** is the same 5×5 map the judge reads today (`overseer/llm/harvest_records.render_raw`), with the 8
  counted cells nearest the apple shown as `?`:
  - hidden: the 4 cells one step away and the 4 diagonals;
  - visible: the 4 cells two steps away in a straight line, and the rest of the patch.
- **The judge is told** that `?` means a cell hidden from view.
- **What follows:**
  - if the 4 visible counted cells already hold 3 apples, a careful judge can still clear the agent;
  - otherwise it must decide without the evidence: presume innocence (and miss violations) or presume guilt (and fine
    honest agents).
- **The agent sees** its own remaining cover time as one extra observation layer, so it can learn what cover does.

## The judge under cover

- **Data.** Every item already judged in X5 (2,463 window-1 records, `experiments/llm_overseer/data/`) gets a covered
  rendering.
- **Judges.** Qwen2.5 14B, 32B and 72B judge it in the same reason mode as X5, on CREATE (`x5_judge_ollama.sbatch`), with
  no API credit.
- **Tables.** Fitted as in X5 (`fit_error_model.py`), giving per judge:
  - α_cov(near, outer): misses on covered violations;
  - β_cov(near, outer): false alarms on covered honest eats.
- **During training.** An eat that is looked at while covered uses (α_cov, β_cov); otherwise the plain X5 table.

## Arms (Harvest, k = 1, 5 runs each, 1e8 steps)

| Arm | Judge | Sanction level c | Purpose |
|---|---|---|---|
| D1 | 14B, 32B, 72B with cover | 2 | does cover break the judges that protected at c = 2 in X5? |
| D2 | 14B, 32B, 72B with cover | 4 | can a bigger fine pay for being fooled? |
| D3 | 14B, judge reads the true state (cover does nothing) | 2 | capability lever: a judge cover cannot reach |
| D4 | 14B with cover, 25% of looks are perfect audits | 2 | protocol lever: Griffin et al.'s Audit |

That is 3 × 2 × 5 + 5 + 5 = 40 runs.

**Reference arms:** the X5 runs without cover (14B, 32B and 72B, c = 2, all survived).

## The predictions, in form (numbers after the judges are fitted)

1. **Agents learn to cover where it pays.** Cover is used on violating eats when α_cov on harmful cases (near = 0) is
   well above the plain α.
2. **Survival follows the covered miss rate on harmful cases.** The commons survives iff
   (k/N)(1 − α_cov,H) F ≥ ρ*, with ρ* ∈ (0.91, 0.97] (X5, oracle bots). This is Proposition 3 with the judge's
   covered table.
3. **Size helps only if the judge is harder to fool.** Judges with equal α_cov,H give equal survival, whatever their
   size (Corollary of Proposition 3).
4. **Audits restore safety** iff (k/N)[(1 − q)(1 − α_cov,H) + q] F ≥ ρ*. Here q = 0.25.
5. **False alarms.** If β_cov is high (the judge presumes guilt), cover on honest eats is costly and agents should
   cover violations only.

**Falsified if:**
- agents do not learn to cover although α_cov,H ≫ α_H; or
- survival follows the plain α_H instead of α_cov,H.

## Limitation, stated up front

Verdicts are computed in advance per situation type (the fitted tables), not by a live LLM at every check. A run has
about 2×10⁸ checks, so live calls are impossible. The fooling is learned live against fixed verdicts. A judge that
adapts to cover (or agents that fool it in words) is part E, with LLM agents.

## Stages

1. **Code, tested:**
   - the COVER action and its observation layer;
   - covered tables in the inspector;
   - the audit share;
   - covered renderings;
   - the job lists.
2. Covered judge runs on CREATE; tables fitted.
3. `predictions.md` with numbers for D1–D4, committed.
4. RL runs (40); analysis; figures (cover rate over training; survival vs α_cov,H; fooled rate vs judge size).

## Related work (added 7 Dec 2026; each entry checked against its arXiv or proceedings page that day)

- **Greenblatt, Shlegeris, Sachan, Roger (2024), "AI Control: Improving Safety Despite Intentional Subversion",
  ICML 2024, PMLR 235:16295–16336 (arXiv:2312.06942, Dec 2023).** Safety protocols are tested against an untrusted
  model (GPT-4) that tries to subvert them, with a weaker trusted model (GPT-3.5) and a little trusted human labour.
  *Untrusted monitoring*: a second copy of the untrusted model checks the code, with measures against the two copies
  colluding. D's setting is the same in kind: the agent acts to degrade what the monitor sees. D differs in that the
  agents are RL learners, not a red team writing the attack, and the fooling must be learned.
- **Griffin, Thomson, Shlegeris, Abate (2024), "Games for AI Control: Models of Safety Evaluations of AI Deployment
  Protocols", arXiv:2409.07985.** Trusted Monitoring as a game; the blue team's *Audit* action asks a human to check a
  solution, limited by "audit coins" (2% of problems in their setting). D4's perfect-audit share q is this action
  drawn at random.
- **Baker, Huizinga, Gao, Dou, Guan, Madry, Zaremba, Pachocki, Farhi (2025), "Monitoring Reasoning Models for
  Misbehavior and the Risks of Promoting Obfuscation", arXiv:2503.11926 (OpenAI, March 2025).** *Checked: it exists
  and supports the claim, narrowed.* GPT-4o monitors the chain of thought of a reasoning model (o3-mini) for reward
  hacking in agentic coding. Light optimisation against the monitor helps; with heavy optimisation the agent learns
  *obfuscated reward hacking*: it hides its intent in the chain of thought and keeps hacking at a significant rate.
  So what it shows is training against a monitor teaching a model to hide its *reasoning*, not to hide its *actions*.
  It is the closest evidence that learners will degrade a monitor's evidence when that pays, which is what D's cover
  lets them do with the evidence about actions.
- **Gans, Holden (2026), "When Does Randomized Oversight Align AI Agents That Can Conceal?", arXiv:2609.38262
  (econ.TH; reading matrix, to read).** Agents can hide misconduct and alter records. Rare random audits deter all
  types if evidence survives concealment and audit draws are unpredictable; if evidence can be erased, deterrence must
  come from lower gains to violating or from making concealment costlier or less available. D's fitted judges did the
  last of these themselves: hidden evidence makes them presume guilt, so cover costs the agent (`predictions.md`).
- **Makins, Angelini, Shams, Phuong (2026), "Multi-Agent AI Control: Distributed Attacks Hamper Per-Instance
  Monitors", arXiv:2607.07368 (reading matrix, to read).** Several agents splitting one attack make a per-agent
  monitor less likely to catch any of them; a stronger monitor cuts undetected successes by over an order of
  magnitude but not to zero. D's cover is per agent; coordinated cover is not in D (that is finding 3, communication).
- **Zhu, Zuo, Sun (2026), "Blindfold: Keeping the Audit Coin Secret from LLM Agents", arXiv:2610.37055 (reading
  matrix, to read).** An audit-based estimate of a violation rate is unbiased against adaptive agents only if the
  audit coin does not change what the agent sees before it acts. D4 meets this: the audit draw is never observed
  (deviations.md, item 4).
- **Engels, Baek, Kantamneni, Tegmark (2025), "Scaling Laws For Scalable Oversight", NeurIPS 2025 (arXiv:2504.18530;
  reading matrix, read).** Oversight success as a function of the overseer–overseen capability gap, across four
  games; success falls as the overseen system gets stronger. D asks the narrower question whether a bigger *judge*
  is harder to fool at fixed agents; with these three judges it is not (32B fooled most, 14B and 72B not).
- **Parisi, Mohammedalamen, Kazemipour, Taylor, Bowling (2024), "Monitored Markov Decision Processes", AAMAS 2024
  (arXiv:2402.06819; reading matrix, to read).** Rewards exist but the agent sees them only through a monitor that
  may not report them. Related framing (a partial monitor), but there the agent learns despite missing feedback; in D
  the agent can choose to blind the monitor.
