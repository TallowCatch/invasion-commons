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
