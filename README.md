# Axiom v1.0 — Intelligence by Subtraction
Experimental synthetic streaming classification prototype, 5 December 2026.

## Research question
Can reversible, evidence-based sensor-block removal and restoration, with adaptive audit scheduling, improve prediction accuracy and acquisition cost relative to static and fixed-period alternatives?

## Reproduce
Python 3 with NumPy; `python axiom_v10.py --seeds 12 --out reproduced`.
The included results use seeds 100–111, five environments, six methods, 120 batches of 96 observations per run. Each method sees identical generated data for a given seed/environment. Labels are revealed after prediction; mask changes affect subsequent batches. Full audit acquisition is counted, and auditing uses the acquired blocks only. Source includes deterministic replay assertions for five conditions. CPU timings exclude generation and are hardware dependent.

## Findings
Axiom: 89.321% accuracy, 4.269 simulated blocks/observation; periodic-8: 87.554%, 4.300; periodic-16: 86.607%, 3.729; core-only: 82.853%, 1; dense: 80.779%, 9; static selected: 81.394%, 3. Axiom is slower than all these baselines on measured batched execution time. Rapid drift is a failure mode: core-only outperforms Axiom on accuracy and cost.

## Limitations
This is a new synthetic sensor-classification experiment, not a direct v0.9 replication or cryptographic experiment. Simulated acquisition costs are equal per block. The additive classifier is fixed, and the dense baseline includes noisy/irrelevant blocks; it is not an optimally trained dense classifier. Audit interval, penalty, threshold and data generator are researcher-chosen and not independently pre-registered. The single-toggle method cannot discover arbitrary joint interactions. No real sensor latency, real-world validation, exhaustive novelty search, or independent replication. Benchmark counts are not independent trials; observations are clustered by stream/seed. No claim of general superiority or mathematical novelty.

## Related work
Fast online feature selection in streaming data: https://doi.org/10.1007/s10994-024-06712-x
RigL: https://research.google/blog/improving-sparse-training-with-rigl/
Feature drift adaptation survey: https://www.sciencedirect.com/science/article/pii/S0164121216301030

## Installation
Create a Python virtual environment and run `python -m pip install -r requirements.txt` before executing the reproduction command above.

## Contribution roadmap
1. Compare against trained dense and online feature-selection models on identical streams.
2. Test public non-sensitive sensor or streaming classification datasets, with held-out shifts and seeds.
3. Account for audit latency, memory and actual resource use.
4. Develop explicit conditions under which removal and restoration preserve predictive performance.
5. Seek independent replication and document failed hypotheses.

The initial implementation and experimental documentation were developed with AI assistance. This repository contains the synthetic classification research only. It is an experimental prototype, not a peer-reviewed result.

## Licence
MIT; see LICENSE.
