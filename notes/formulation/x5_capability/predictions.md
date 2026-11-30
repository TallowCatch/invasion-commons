# X5 capability curve: predictions (written 29 Nov 2026, before any X5 RL run)

**Claim tested.** Proposition 5.7 and Corollary 5.8 (`notes/formulation/05_formulation.md` §5.4): a judge's capability matters only through its miss rate on harmful violations, α_𝓗 (near = 0, the patch's last apples). With random looks at k = 1 (penalty 7c), the realised sanction on a harmful violation is ρ_𝓗 = c(1 − α_𝓗).
- The orchard is predicted to **survive** if ρ_𝓗 > 1.0 and to **die** if ρ_𝓗 < 0.79.
- Between the two, it is undetermined (the threshold band measured in stage 1 and the E runs).

**Judges.** Qwen2.5 Instruct, Ollama Q4_K_M builds, served on CREATE GPUs. Raw-map prompt, reasoning mode, 2,048 max tokens, on the 2,463-item stratified bank. No cloud spend. The 72B judging job was pre-empted on 27 Nov and resubmitted on 29 Nov; it finished on 30 Nov, and its prediction (below) was added on 30 Nov before its runs.

**Fit.** `fit_error_model.py` (5-fold held-out test against a constant rate). The 3B has no trainer table: its pattern does not beat a constant rate, so it plays a coin flip at its average rates. The others play their tables.

| judge | size (B) | items | α_𝓗 measured [95% CI] (n) | α at near 1 / 2 | average α / β | arm | α_𝓗 played | ρ_𝓗 c = 1 → class | ρ_𝓗 c = 2 → class | tokens per check (in + out) |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-3b | 3.1 | 2463 | 0.907 [0.875, 0.932] (400) | 0.81 / 0.83 | 0.848 / 0.168 | coin | 0.848 | 0.15 → die | 0.30 → die | 720 (491 + 229) |
| qwen2.5-7b | 7.6 | 2463 | 0.287 [0.245, 0.334] (400) | 0.69 / 0.87 | 0.649 / 0.067 | table | 0.285 | 0.71 → die | 1.43 → survive | 778 (491 + 287) |
| qwen2.5-14b | 14.7 | 2463 | 0.090 [0.066, 0.122] (400) | 0.54 / 0.82 | 0.522 / 0.008 | table | 0.088 | 0.91 → undetermined | 1.82 → survive | 775 (491 + 285) |
| qwen2.5-32b | 32.5 | 2463 | 0.087 [0.064, 0.119] (400) | 0.50 / 0.86 | 0.528 / 0.002 | table | 0.085 | 0.91 → undetermined | 1.83 → survive | 769 (491 + 278) |

**Added 30 Nov, before its RL runs: Qwen2.5 72B** (72.7B). α_𝓗 measured 0.117 [0.090, 0.153] (n = 400); average α 0.534, β 0.000; table arm, α_𝓗 played 0.115; ρ_𝓗 0.89 at c = 1 (undetermined) and 1.77 at c = 2 (survive); 797 tokens per check. Refitting all five left the 7B, 14B and 32B tables byte-identical.
- *Prediction 6 (Cor. 5.8 again):* the 72B is 5 times the size of the 14B but no better on harmful violations (0.117 vs 0.090, intervals overlapping). It gives the same outcome as the 14B and 32B within seed ranges at both c = 1 and c = 2.

**Predictions, stated as tests.**
1. **Size does not matter at equal α_𝓗 (Cor. 5.8).** The 14B and 32B have the same α_𝓗 (0.090 and 0.087, overlapping intervals), though one is twice the size. Prediction: their RL outcomes agree within seed ranges at both c = 1 and c = 2.
2. **The average is the wrong measure.** The 14B and 32B miss over half of all violations on average (α 0.52–0.53, worse than gpt-oss-20B's 0.215), but only 9% of the harmful ones. Prediction: at c = 2 both survive (ρ_𝓗 1.82–1.83). A coin flip at their average (ρ = 0.95) would have been undetermined.
3. **7B:** dies at c = 1 (ρ_𝓗 0.71), survives at c = 2 (1.43).
4. **3B:** dies at c = 1 and c = 2 (ρ_𝓗 0.15, 0.30).
5. **14B and 32B at c = 1:** ρ_𝓗 0.91, inside the threshold band, so no prediction. The result narrows ρ*: survival puts ρ* ≤ 0.91; collapse puts it in (0.91, 1.0].

**Falsified if** more than 1 of the 6 determined cells (3B ×2, 7B ×2, 14B and 32B at c = 2) lands on the wrong side, or the 14B and 32B differ beyond seed ranges.

**Cost (Cor. 5.9, for X8).** All four use about 720–780 tokens per check. So per token, the 14B is the cheapest judge that protects at c = 2: same α_𝓗 as the 32B, at about half the compute per token.
