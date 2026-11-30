# X11 (full-knowledge adversary) and X12 (optimised overseer): predictions (30 Nov 2026, before any code or run)

Ameer asked (30 Nov) to honestly try an optimised overseer and a stronger adversarial mode. These directly address the formulation's first two limits (`paper/formulation/formulation.tex`, "Limits and next steps"). Setting throughout: Harvest, 7 agents, k = 2, shared-network IPPO.

## X11: full-knowledge adversary (Proposition 2's bound made tight)

**Change.** Agents observe the overseer's targeting state, as Griffin et al. assume the red team knows the protocol. A new option (`--reveal-state`) adds two observation layers per agent:
- whether the agent is in the repeat-offenders-first target set for the next step;
- its own suspicion score, scaled.

Only the random share ε of looks then stays unpredictable.

**Prediction.** The floor ρ ≥ ε(k/N)(1 − α)F becomes the realised sanction, so ε* = ρ*/c with ρ* ∈ (0.91, 0.97].

| arm (24 runs, 3 seeds each) | floor ρ | predicted | today's visible-looks result |
|---|---|---|---|
| c = 1, ε = 0.5 | 0.50 | dies | survives (495) |
| c = 1, ε = 0.7 | 0.70 | dies | survives (479) |
| c = 1, ε = 0.9 | 0.90 | dies (just below ρ*) | survives (480) |
| c = 1, random (ε = 1) | 1.00 | survives, unchanged (Prop. 2: random has no gap) | 469 |
| c = 1, repeat offenders (ε = 0) | 0 | dies | 71 |
| c = 2, ε = 0.3 | 0.60 | dies | survives (512) |
| c = 2, ε = 0.5 | 1.00 | survives | 524 |
| c = 2, ε = 0.7 | 1.40 | survives | 522 |

**Falsified if** two or more of the six determined arms land on the wrong side (ε = 0.9 at c = 1 counts as determined but marginal), or random changes beyond seed range.

## X12: optimised overseer (searching the look policy)

**Policy family.**
- Each agent gets a score = a × suspicion + b × steps since last looked at, both scaled to [0, 1].
- The overseer samples k agents without replacement from softmax(score / τ) (Gumbel top-k).
- The family contains:
  - random (a = b = 0, or τ → ∞);
  - repeat offenders first (a > 0, τ → 0);
  - round robin (b > 0, τ → 0).

**Search.** Cross-entropy method over (a, b, log τ):
- population 8, 3 elites, 5 generations;
- each candidate is one run of agents trained from scratch for 5e7 steps (shared networks level off by then);
- the objective is apples eaten over the last 10% of training.

It is run separately in three modes:
- hidden looks (ordinary);
- visible looks (`--reveal-checks`);
- full knowledge (`--reveal-state`, X11).

Each mode's best policy is then retrained at 1e8 steps with 3 seeds, and **evaluated in all three modes** (9 cells × 3 seeds).

**Predictions (H10, from the Phase 4 plan).**
1. **Hidden looks:** the optimum targets (a > 0 at finite τ). Its welfare is at least the best fixed policy's (487, the 30% mix), within noise.
2. **Visible looks:** the optimum keeps substantial randomness (high τ, or small a and b). Welfare is about 480–495, and safety is 1.
3. **Full knowledge:** the optimum is close to random (τ large, or a and b near 0). Welfare is about the random level (454–470).
4. **Capability gap:** the policy optimised against hidden looks loses heavily when agents can see (Δ > 200 apples, as predictable policies did). The policy optimised against full knowledge has Δ ≈ 0. So the robust overseer is the one optimised against the strongest adversary, at little or no cost in ordinary welfare.

**Falsified if:**
- the hidden-mode optimum is no better than random;
- the full-knowledge optimum is strongly targeted yet survives;
- the full-knowledge optimum has Δ > 50 apples.

## Cost and honesty

- **X11:** 24 runs at 1e8 steps.
- **X12:** 3 modes × 40 candidates at 5e7 steps (about 60 normal runs), plus 27 validation runs.
- **Total:** about 110 normal-run equivalents, about 75 GPU-hours. Our CREATE priority is low, so expect several days.
- **What X12 is and isn't:** a search within a stated policy family (as Griffin et al. search parameterised protocols), not a learned neural overseer co-trained with the agents. That stays future work.
