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
