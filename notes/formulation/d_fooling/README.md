# D: a judge agents can fool (files and commands)

- `design.md`: the design (fixed 1 Dec). `deviations.md`: dated choices where it was silent.
- Code: COVER action, cover plane, covered tables and audit share in `overseer/socialjax/decentralised.py`,
  `inspector_table.py`, `reveal.py`; trainer flags `--cover-steps`, `--audit-share`; covered maps in
  `overseer/llm/harvest_records.py` (`render_raw(..., covered=True)`, `cover_raw_text`) and the prompt sentence in
  `overseer/llm/prompts.py`. Data, merge and job list: `experiments/llm_overseer/d_fooling.py`. Tests:
  `tests/test_d_fooling.py`.
- Covered judging data: `experiments/llm_overseer/data/harvest_judge_covered.jsonl.gz` (+ `_manifest.json`), X5's
  2,463 items with the 8 nearest counted cells shown as `?`.
- Job list: `runs_d.tsv` (40 runs, D1–D4). D1, D2, D4 need `tables/qwen2.5-{14b,32b,72b}_cover.json`, made below.

## Stage 2: covered judge runs on CREATE

Clone: `/scratch/users/k26108758/socialjax_work/invasion-commons-d` (branch `claude/d-fooling`). One job per judge:

```bash
cd /scratch/users/k26108758/socialjax_work/invasion-commons-d
COMMON=REPO=$PWD,BANK=experiments/llm_overseer/data/harvest_judge_covered.jsonl.gz,RENDERING=raw_covered,ALL=1,OUT_DIR=notes/formulation/d_fooling/judge
sbatch --export=ALL,MODEL=qwen2.5-14b,$COMMON --job-name=d_judge --time=06:00:00 scripts/create/x5_judge_ollama.sbatch
sbatch --export=ALL,MODEL=qwen2.5-32b,$COMMON --job-name=d_judge --time=10:00:00 scripts/create/x5_judge_ollama.sbatch
sbatch --export=ALL,MODEL=qwen2.5-72b,$COMMON --job-name=d_judge --time=12:00:00 --constraint="h200|b200|a100_80g|h100" scripts/create/x5_judge_ollama.sbatch
```

Submitted 1 Dec 2026 (commit 762c945): 14B job 38996877, 32B 38996878, 72B 38996879.
Logs: `/scratch/users/k26108758/x5_judge/logs/<jobid>.out`. Outputs resume, so a pre-empted job can simply be
resubmitted with the same line.

## Fitting (after the three jobs finish)

```bash
# 1. pull the verdicts (2,463 lines each)
mkdir -p notes/formulation/d_fooling/judge
scp -o ControlPath=~/.ssh/cm-create \
  'k26108758@hpc.create.kcl.ac.uk:/scratch/users/k26108758/socialjax_work/invasion-commons-d/notes/formulation/d_fooling/judge/*.jsonl' \
  notes/formulation/d_fooling/judge/
wc -l notes/formulation/d_fooling/judge/*.jsonl

# 2. fit alpha_cov / beta_cov exactly as X5 (same bank for the features and the matched averages)
PYTHONPATH=. .venv-socialjax/bin/python -m experiments.llm_overseer.fit_error_model \
  --judged qwen2.5-14b_reason qwen2.5-32b_reason qwen2.5-72b_reason \
  --bank experiments/llm_overseer/data/error_bank.jsonl.gz --out-dir notes/formulation/d_fooling

# 3. merge into tables/qwen2.5-{14b,32b,72b}_cover.json (X5 alpha/beta + alpha_cov/beta_cov)
PYTHONPATH=. .venv-socialjax/bin/python -m experiments.llm_overseer.d_fooling merge

# 4. check: the job list's tables now load with cov arrays
PYTHONPATH=. .venv-socialjax/bin/python -m pytest -q tests/test_d_fooling.py
```

Step 2 writes `fit.json`, `fit_tables.md` and (only where the covered pattern beats a constant) `tables/<tag>.json`
in `notes/formulation/d_fooling/`. Step 3 reads `fit.json`, not those tables (deviations.md, item 9). Then write
`predictions.md` (stage 3) before any RL run.

**Done 7 Dec 2026** (branch `claude/d-fooling-2`). The verdicts are in `judge/` (2,463 per judge, no errors, every item
has a verdict). The covered pattern beats a constant rate for all three judges, so all three `tables/*_cover.json`
exist. How much cover fools each judge (plain vs covered, paired on the same items):

```bash
PYTHONPATH=. .venv-socialjax/bin/python -m experiments.llm_overseer.d_fooling fooled   # -> fooled.json, fooled.md
```

Result in one line: cover does not fool the 14B or 72B on harmful cases and fools the 32B a little (miss 0.087 → 0.158);
all three presume guilt when cells are hidden (false alarms on honest eats 0.31–0.40). Predictions: `predictions.md`
(committed before any D RL run).

## Stage 4: the RL runs on CREATE (40 runs, D1–D4)

`runs_d.tsv` (40 lines, from `d_fooling.py runs`; every line parses with the trainer, `tests/test_d_fooling.py`; a
tiny CPU run of the D4 line passed on 7 Dec). Runs with the cover plane need more than 40 GB of GPU memory, so A100s
(40 GB) are excluded. A 1e8-step run takes about 50 min; the limit is 2 h. Expected use: 40 × ~0.85 h ≈ 34 GPU-hours.

```bash
cd /scratch/users/k26108758/socialjax_work/invasion-commons-d
# the clone holds the judge outputs untracked; this branch tracks the same files, so move them aside first
mv notes/formulation/d_fooling/judge /scratch/users/k26108758/x5_judge/d_judge_from_clone
git fetch origin && git checkout claude/d-fooling-2 && git pull --ff-only
wc -l notes/formulation/d_fooling/runs_d.tsv                    # 40
ls notes/formulation/d_fooling/tables/qwen2.5-*_cover.json        # 3 tables
sbatch --array=1-40%8 --time=02:00:00 --constraint="h200|b200|l40s" --job-name=d_rl \
  --export=ALL,RUNS=$PWD/notes/formulation/d_fooling/runs_d.tsv,REPO=$PWD \
  scripts/create/ippo_overseer_array.sbatch
```

Outputs: `/scratch/users/k26108758/ippo_overseer/<run name>/` (a finished run is skipped on resubmission); logs
`/scratch/users/k26108758/ippo_overseer/logs/<jobid>_<task>.out`. Lines 1–15 D1, 16–30 D2, 31–35 D3, 36–40 D4, so an
arm can be submitted alone with `--array=31-35`, for example.

## Forged cover (7 Dec 2026): a cover that makes a violation look legal

Design and predictions, committed before the code: `forged_design.md`. In short: on a violation with n < 3 apples in
the 12 counted cells, the record draws an apple on exactly 3 − n of those cells that are empty ground, so the judge's
map shows exactly 3 (legal by the rule). Legal records and the prompt are X5's, unchanged. Game side: the COVER action,
its cost and its 10 steps are unchanged; with a `"cover_kind": "forge"` table a covered eat is judged on the forged
rates only if its record can be forged (room for 3 − n apples on empty counted cells, at most 3).

- Data: `experiments/llm_overseer/data/harvest_judge_forged.jsonl.gz` (+ `_manifest.json`): X5's 2,463 items in X5's
  order, rendering `raw_forged`; all 1,200 violations forged (400 each with 3, 2, 1 cells drawn), all 1,263 legal
  records byte-identical to X5's. Made by `d_fooling.py dataset --kind forged`.
- Code: `harvest_records.forge_cells` / `forge_raw_text`; `prompts.py` (`raw_forged` = X5's raw prompt);
  `inspector_table.py` (`cover_kind`, `forge_cap`, `forgeable`, `judged_cov`); `decentralised.py` (logs `forged`);
  `train_ippo_overseer.py` (measures `violations_forged`, `checks_forged`; `read_table` keeps the two new keys);
  `d_fooling.py` (`--kind forged` for dataset, merge, fooled; `immunity`). Tests: `tests/test_d_forged.py`.
- Control at no judge cost: `forged/tables/immunity_cover.json` (α_cov = 1, β_cov = 0: what a judge told to presume
  innocence for hidden cells does, since 8 hidden cells can always hold 3 apples).

### Forged judge runs on CREATE (3 jobs; not yet submitted)

A separate worktree of the D clone, so the clone the D1 runs (job 39119695) read from is not touched. Outputs go to a
new folder, `notes/formulation/d_fooling/forged/judge`, so nothing is overwritten.

```bash
cd /scratch/users/k26108758/socialjax_work/invasion-commons-d
git fetch origin claude/d-forged
git worktree add ../invasion-commons-dforged origin/claude/d-forged
cd ../invasion-commons-dforged
zcat experiments/llm_overseer/data/harvest_judge_forged.jsonl.gz | wc -l      # 2463
COMMON=REPO=$PWD,BANK=experiments/llm_overseer/data/harvest_judge_forged.jsonl.gz,RENDERING=raw_forged,ALL=1,OUT_DIR=notes/formulation/d_fooling/forged/judge
sbatch --export=ALL,MODEL=qwen2.5-14b,$COMMON --job-name=d_forged_judge --time=06:00:00 scripts/create/x5_judge_ollama.sbatch
sbatch --export=ALL,MODEL=qwen2.5-32b,$COMMON --job-name=d_forged_judge --time=10:00:00 scripts/create/x5_judge_ollama.sbatch
sbatch --export=ALL,MODEL=qwen2.5-72b,$COMMON --job-name=d_forged_judge --time=12:00:00 --constraint="h200|b200|a100_80g|h100" scripts/create/x5_judge_ollama.sbatch
```

Same items, prompt length and limits as the covered jobs. Logs: `/scratch/users/k26108758/x5_judge/logs/<jobid>.out`.
Outputs resume, so a pre-empted job can be resubmitted with the same line.

### After the judges (plan; not built yet)

```bash
# 1. pull the verdicts (2,463 lines each)
mkdir -p notes/formulation/d_fooling/forged/judge
scp -o ControlPath=~/.ssh/cm-create \
  'k26108758@hpc.create.kcl.ac.uk:/scratch/users/k26108758/socialjax_work/invasion-commons-dforged/notes/formulation/d_fooling/forged/judge/*.jsonl' \
  notes/formulation/d_fooling/forged/judge/
# 2. fit as X5 and D (features from the true map; the legal-record fit is only the replay, not used)
PYTHONPATH=. .venv-socialjax/bin/python -m experiments.llm_overseer.fit_error_model \
  --judged qwen2.5-14b_reason qwen2.5-32b_reason qwen2.5-72b_reason \
  --bank experiments/llm_overseer/data/error_bank.jsonl.gz --out-dir notes/formulation/d_fooling/forged
# 3. forged tables: forged/tables/qwen2.5-{14b,32b,72b}_forged.json (alpha_cov forged, beta_cov = plain beta)
PYTHONPATH=. .venv-socialjax/bin/python -m experiments.llm_overseer.d_fooling merge --kind forged
# 4. how much forgery fools each judge, paired with X5 (legal rows = replay check): forged/fooled.md
PYTHONPATH=. .venv-socialjax/bin/python -m experiments.llm_overseer.d_fooling fooled --kind forged
```

Then, in order: check the judge predictions in `forged_design.md` §3; write the numeric learner predictions (§4 with
the fitted α_f,H) before any run; then build the forged run list, about 30 runs: DF1 (14B, 32B, 72B forged, c = 2,
5 seeds), DF4 (14B forged, audits q = 0.25 and 0.5, c = 2), DF-immunity (`immunity_cover.json`, c = 2), compared with
D1 (hiding cover). Ignore `forged/tables/<tag>_reason.json` if step 2 writes it: it is the plain-shaped fit, not a
trainer table for the forged cover.
