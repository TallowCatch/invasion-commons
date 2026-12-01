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
