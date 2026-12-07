# Formulation figures: how to rebuild

All figures in `formulation.tex` are drawn in R (ggplot2) from tidy CSVs, one row per training run. The shared
journal style (white background, black axes with outward ticks, bold axis titles, outlined markers, range error bars)
is in `theme_paper.R`.

Run from the repository root:

```bash
.venv-socialjax/bin/python -m experiments.socialjax.export_fig1_cost_data
.venv-socialjax/bin/python -m experiments.socialjax.export_adversaries_data
Rscript paper/formulation/fig1.R
Rscript paper/formulation/fig_frontier.R
Rscript paper/formulation/fig_cost.R
Rscript paper/formulation/fig_curves.R
Rscript paper/formulation/fig_adversaries.R
.venv-socialjax/bin/python -m experiments.socialjax.export_blindspot_data
Rscript paper/formulation/fig_blindspot.R
.venv-socialjax/bin/python -m experiments.socialjax.run_oracle_bots --out results/runs/socialjax_oracle_bots
cp results/runs/socialjax_oracle_bots/episodes.csv paper/formulation/fig_oracle_episodes.csv
Rscript paper/formulation/fig_oracle.R
.venv-socialjax/bin/python -m experiments.socialjax.analyze_bc_results   # writes fig_x12_search.csv, fig_x12_valid.csv
Rscript paper/formulation/fig_x12.R
```

Since 7 Dec the data include the 51 runs queued on 1 Dec (5 runs per arm, 10 at ε = 0.7 and 0.9 with full
knowledge, and `FKL_`: ε = 0.7 at 3e8 steps, kept in its own panel `eps_3e8`). `formulation.tex` text still quotes
the 3-run numbers.

The exports read `results/create_pull/<run>/metrics.npz` (pulled from CREATE). Every value is the mean over the last
10% of PPO updates of a run.

| Figure in the tex | File | Script | Data |
|---|---|---|---|
| 1, results (six panels) | `fig_results_gg.pdf` | `fig1.R` | `fig1_cost_data.csv` |
| 2, oversight frontier | `fig_frontier_gg.pdf` | `fig_frontier.R` | `fig_adversaries_data.csv` |
| 3, cost | `fig_cost_gg.pdf` | `fig_cost.R` | `fig1_cost_data.csv` |
| 4, learning curves (appendix) | `fig_curves_gg.pdf` | `fig_curves.R` | `fig_curves_data.csv` |
| 5, post-hoc sanction (appendix) | `fig_posthoc_gg.pdf` | `fig_adversaries.R` | `fig_adversaries_data.csv` |
| not yet in the tex (finding 1 figure for the reframe, plan A): blind spots | `fig_blindspot_gg.pdf` | `fig_blindspot.R` | `fig_blindspot_judges.csv`, `fig_blindspot_runs.csv` |
| not yet in the tex (finding 2, plan A): ε sweep, oracle bots vs learners (1e8, 3e8) and the ε = 0.7 learning curves | `fig_oracle_gg.pdf` | `fig_oracle.R` | `fig_oracle_episodes.csv`, `fig_adversaries_data.csv`, `fig_curves_data.csv` |
| not yet in the tex (C, X12): frontier with the searched look policies | `fig_x12_frontier_gg.pdf` | `fig_x12.R` | `fig_adversaries_data.csv`, `fig_x12_valid.csv` |
| not yet in the tex (C, X12): cross-entropy search convergence | `fig_x12_search_gg.pdf` | `fig_x12.R` | `fig_x12_search.csv` |
| not in the tex: X11 + X7 summary for slides | `fig_adversaries_gg.pdf` | `fig_adversaries.R` | `fig_adversaries_data.csv` |

The older matplotlib versions (`fig_results.pdf`, `fig_cost.pdf`, from `experiments/socialjax/make_formulation_figure*.py`)
are kept for reference but are no longer used by the tex.
