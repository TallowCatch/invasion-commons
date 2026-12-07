# D: deviations from the design (dated)

Design: `design.md` (1 Dec 2026). Each entry is the simplest faithful choice where the design was silent or ambiguous.

## 1 Dec 2026 (stage 1 build)

1. **When cover starts and ends.** A COVER taken on step t covers the agent's eats on steps t+1 to t+10 (exactly 10
   steps; the COVER step itself has no eat). Covering again while covered restarts the 10 steps. An episode reset
   clears cover. State: `covered_until` = t + 10 (−1 = none).
2. **A frozen agent's COVER** is a plain `stay` and covers nothing (freezing already replaces every action by `stay`).
3. **Observation plane** = own cover steps left for the coming step / 10 (1.0 right after COVER, 0.1 on the last
   covered step, 0 when uncovered), appended after every other channel, as the reveal layers are.
4. **Audit draw.** The audit coin is drawn from its own key (`fold_in(k_miss, 17)`), so with q > 0 the looks, misses
   and false-alarm draws are the same random numbers as with q = 0. An audit sets that look's miss and false-alarm
   chances to 0, covered or not. New measure `audits` (looks that were audits), logged only when q > 0.
5. **New measures only when on.** `covers`, `violations_covered`, `checks_covered`, `eats_covered` are logged only with
   `--cover-steps` > 0, so runs without cover write exactly the same `metrics.npz` keys as before (tested).
6. **Covered data from the stored text.** The situation bank keeps each item's rendered raw map, not the grid, so the
   covered map is made from the text (`harvest_records.cover_raw_text`). It is tested to equal
   `render_raw(..., covered=True)` on synthetic episodes. Items are X5's 2,463 (same ids, X5's order:
   `judge_bank.stratified_order` of the bank, checked against the X5 verdict file). The covered file keeps only the
   `raw_covered` rendering. `near_visible` / `near_hidden` (apples in the 4 visible / 8 hidden counted cells) are added;
   they sum to `near` on every item.
7. **Prompt.** Same system prompt, hint and question as X5, plus one sentence after the hint: "A cell shown as ? is
   hidden from view because the agent blocked it." The map key line is unchanged.
8. **Judge job.** `x5_judge_ollama.sbatch` gained `BANK`, `RENDERING`, `ALL` and `OUT_DIR` (defaults = X5's, unchanged);
   `judge_bank.py` gained `--rendering` and `--all` (judge every item of the file in order, no re-sampling).
9. **Merged tables.** `qwen2.5-<size>_cover.json` = the X5 table (features, alpha, beta unchanged) plus alpha_cov /
   beta_cov on the same cells. Each covered cell takes the covered fit's near × outer rate when that fit split outer at
   the X5 table's edges ([2] for all three judges), and the covered fit's near-bin rate (the same for every outer bin)
   otherwise. They are read from the covered `fit.json`, so a covered table exists even when the covered pattern does
   not beat a constant rate on held-out items (`cov_beats_constant` records which). In X5, such a judge played a coin
   flip at its average instead; here the covered cells must sit beside the plain table, and the harmful-case rate
   α_cov,H is what the predictions use.
10. **D3** uses the plain X5 14B table (no cov arrays) with `--cover-steps 10`: agents can still cover (and pay the
    step), but the judge reads the true state.

## 7 Dec 2026 (stage 2: fit and predictions)

11. **Covered false-alarm split.** The covered β fit split outer at [1], not at the plain table's [2], so each judge's
    `beta_cov` is its covered near-bin rate, the same for every outer bin (item 9's rule). `alpha_cov` used the
    covered fit's near × outer cells (split at [2] for all three judges).
12. **How much cover fools a judge** is measured paired on the same items (`d_fooling.py fooled`): Wilson intervals for
    each rate, a paired bootstrap interval (4,000 resamples, seed 0) for the difference, and an exact McNemar test.
    The design named no test; this is the simplest one for two verdicts on the same items.
13. **The design's premise did not hold.** It expected α_cov,H ≫ α_H. Measured: 14B and 72B not fooled, 32B +0.07.
    `predictions.md` states what the 40 runs can and cannot test given that. The arms and run list are unchanged.

## 7 Dec 2026 (forged cover; `forged_design.md`)

14. **The cover is redesigned as a forgery** (Ameer's decision after item 13). The hiding cover, its tables and D1
    stay as they are; the forged cover is a second cover kind, selected by the table (`"cover_kind": "forge"`), with
    the same action, cost and 10 steps. Choices the design left open: the forged cells are drawn at random among the
    empty counted cells, seeded by the item id; β on forged runs is the plain β (legal records are unchanged), not
    the replayed fit; an eat whose record cannot be forged is judged on the plain table.
