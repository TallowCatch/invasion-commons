# X11 and X12: deviations from the spec, and choices it left open (30 Nov 2026, written before any run)

The predictions (`predictions.md`) are unchanged. This file records where the build differs from the spec, or fills
in something the spec did not fix, and why. Everything here was decided before any X11 or X12 run was submitted.

## Deviations

**D1. The full-knowledge mode also shows the looks (`--reveal-checks --reveal-state`).**
The spec says `--reveal-state` "adds" two layers; the formulation says agents "also" observe the targeting state, as
a stronger version of the visible-looks adversary. So every X11 arm and X12's "full" mode use both options: the
agent sees who was looked at last step and when it was last looked at (3 layers), plus its targeting state and
suspicion (2 layers). The three X12 modes are then nested: hidden, then visible, then full. Without this, "full
knowledge" would know less than "visible" in one respect (who was just looked at). Observation: 15 + 3 + 2 = 20
layers, about 35 GB of GPU memory by the X7 scaling (29 layers needed about 51 GB), so l40s cards stay allowed.

**D2. With the softmax chooser, the first `--reveal-state` layer is the agent's look chance, not a 0/1 set.**
The spec defines the layer as "in the repeat-offenders-first target set for the next step". For X12's full mode the
overseer is the softmax policy, not repeat-offenders-first, so showing the repeat-offenders set would tell the agent
about a rule the overseer does not use. The layer instead shows the agent's exact chance of being looked at in the
coming step under the softmax policy (Plackett-Luce inclusion probability, `reveal.plackett_luce_inclusion`). This is
the same information as the mixed chooser's case: the agent knows the rule and the scores, but not the random draw
(the Gumbel noise plays the role of the mixed chooser's coin). At tiny temperature it is the 0/1 target set; at
a = b = 0 it is k/N for everyone. For all the other choosers the layer is the repeat-offenders-first set, as specified.

## Choices the spec left open

**C1. The repeat-offenders-first set is shown exactly.** Repeat-offenders-first breaks ties (common: agents looked at
in the same step have equal scores) with a tiny random number. With `--reveal-state` that number is drawn one step
ahead and kept in the overseer's state, so the set shown is exactly the set the history part will pick; the mixed
chooser's coin is still drawn when it chooses, so the agent never sees it. This makes the targeted share fully
predictable, as Proposition 2's tight bound assumes. With `--reveal-state` off nothing changes (tested bit for bit
against `decentralised.py` at ae9d01a).

**C2. Scaling.** Suspicion (a decaying count of catches, decay 0.95) is shown and used as suspicion x 0.05, which is
in [0, 1] because the count can never exceed 1 / (1 - 0.95) = 20. "Steps since last looked at" is min(steps, 20) /
20, the same cap as the existing `--reveal-checks` layer; with random looks an agent goes 20 steps unlooked about
0.1% of the time.

**C3. Both features and the temperature are searched freely.** a and b may be negative (looking first at the least
suspicious or the most recently looked at is part of the family). Only a/tau and b/tau matter, so the three numbers
are not all identifiable; that does not hurt the search.

**C4. Cross-entropy method settings.**
- Initial distribution: mean (a, b, log tau) = (0, 0, 0), standard deviation (3, 3, 3), natural log. So a and b
  start roughly in [-6, 6] and tau in [e^-6, e^6] = [0.0025, 400] (two standard deviations): from near-deterministic
  to near-random.
- Each generation: 8 candidates per mode, the 3 best by objective become the new mean and standard deviation
  (population standard deviation of the 3), with a floor of 0.25 per coordinate so one noisy generation cannot freeze
  the search.
- Seeds: every candidate in generation g uses training seed g (common random numbers within a generation, a fresh
  seed each generation so the search does not tune to one seed).
- Objective: mean apples eaten per episode over the last 10% of training updates (20 of 195 updates at 5e7 steps).
- A candidate whose run leaves no `metrics.npz` is resubmitted once; if it fails again it is left out of that
  generation's ranking (logged).
- Each mode's answer is the final mean of the search distribution after generation 5 (the best single candidate is
  also logged, but it is biased upwards by selection).
- Setting: Harvest, 7 agents, k = 2, c = 1 (penalty 3.5 apples), shared network, as in `predictions.md`.

**C5. Validation.** Each mode's answer is trained from scratch at 1e8 steps with seeds 1-3 in each of the three
modes: 27 runs named `X12V_<searched mode>_in_<trained mode>_seed<s>`. The capability gap of a policy is its welfare
in hidden mode minus its welfare in visible mode, and minus its welfare in full mode (both reported).

**C6. The driver.** The driver is a CPU job on CREATE (`experiments/socialjax/cem_driver.sbatch`, 2 days, the cpu
partition's limit). It submits one GPU array of 24 runs per generation (8 per mode, all three modes together), waits by
polling `squeue` every 5 minutes rather than holding `sbatch --wait` open (a dropped connection to the scheduler would
otherwise end the wait), and writes its full state to JSON after every step. If the search outlasts 2 days, a
successor job (queued with `afternotok`) resumes from the JSON; a driver that finishes cancels its successor.

Checked on CREATE on 30 Nov before starting the driver:
- The cpu partition allows 2-day jobs (`sinfo`: time limit 2-00:00:00); public_cpu has no per-user wall-time cap.
- `sbatch` and `squeue` work from inside a running job (test job 38979527 on arc-hpc-vm003 submitted job 38979574
  and saw it in `squeue`), and the venv's Python 3.11.6 with numpy runs on the compute node.
- But our priority on the cpu partition is very low (a 20-minute test job, 38979445, was still waiting after 20
  minutes, priority 19, with about 700 jobs queued on the partition). So the driver is submitted to `cpu,interruptible_cpu` with `--requeue`: it starts on
  whichever frees first. If it is preempted on interruptible_cpu, Slurm requeues it and it resumes from the JSON.
  This is the "closest robust alternative" the spec asked for; nothing about the search changes.
