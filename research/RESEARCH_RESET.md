# Research process reset

## Status

Axiom v1.0–v1.2 are exploratory research, not evidence of a general computational breakthrough. Preserve the original releases and negative results.

## Reproducibility audit (v1.0)

The archived v1.0 source, results and traces match the published Git blob hashes. A fresh execution in the current development environment reproduced all 360 non-timing benchmark rows and all 43,200 batch traces exactly. This is a reproducibility check, not independent replication.

## Stronger baseline challenge

Run `python research/v10_baseline_audit.py` from the repository root with the existing NumPy dependency. The script uses the original synthetic generator and seeds. A simple classifier periodically acquires all blocks, estimates signed class-conditional feature strength from the labelled audit batch, and retains the two strongest optional blocks for subsequent predictions. The core has fixed weight 0.95. Predictions precede receipt of labels; acquisition costs include full audits.

| Method | Mean accuracy | Mean acquisition cost |
|---|---:|---:|
| Axiom v1.0 | 0.893210 | 4.269028 |
| Periodic supervised top-2 (16) | 0.897629 | 3.400 |
| Periodic supervised top-2 (8) | 0.908154 | 3.750 |
| Periodic supervised top-2 (4) | 0.922792 | 4.500 |

The new script evaluates 180 policy runs. The eight-batch competitor improves average accuracy by 1.494 percentage points and reduces simulated acquisition cost by approximately 12.2%. This is a post-hoc, synthetic, generator-aware challenge on reused seeds, not a confirmatory test, real-time benchmark or claim of general dominance. Axiom's original comparison was insufficient to establish superiority. Timings have not been benchmarked for this competitor.

## New research gates

1. Choose one precise research question and document the scope and closest prior art before designing a new algorithm.
2. Reproduce established competitors and independent benchmark datasets where appropriate. Candidate resources: AFABench (https://arxiv.org/abs/2508.14734), time-varying feature acquisition evaluation (https://jmlr.org/papers/v26/23-1635.html), feature acquisition under drift (https://doi.org/10.1007/s12243-020-00775-2).
3. Define a falsifiable hypothesis, fixed evaluation protocol, risk constraints, metrics, baseline tuning budget and failure criteria. Separate exploration from held-out confirmation.
4. Match predictive performance and acquisition budgets; measure actual elapsed time and overhead in addition to simulated cost. Report paired uncertainty across independent seeds or streams.
5. Publish failures and limitations. Seek independent reproduction and expert review before claiming novelty or generality. Use the NeurIPS paper checklist (https://neurips.cc/public/guides/PaperChecklist) as a quality-control guide, not as evidence of acceptance.

## Priority

Do not introduce v1.3 merely to continue the version sequence. First establish a real gap between existing risk-controlled feature acquisition methods and the desired trade-off under distribution shift. If the gap cannot be established, narrow or abandon the hypothesis.

Research planning, code and this audit were developed with AI assistance.
