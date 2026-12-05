# Supervised Axiom branch — distributed audits

This branch builds upon the simple supervised top-two competitor that beat the original v1.0 heuristic. The goal is to redistribute the same audit expenditure in time, not introduce a new architectural name. Read PROTOCOL.md for the prospective exploratory criteria, committed before execution (7c75b29d556d5c93667254609fa2c152a4ffee21).

## Results

1,120 policy-stream runs (20 seeds, seven environments, eight policies), 12,902,400 policy-level predictions; the six matched-budget policies each use exactly 3.75 simulated blocks per prediction. All matched cost assertions passed and a deterministic replay check passed.

| Method | Accuracy (%) | Blocks per case |
|---|---:|---:|
| periodic8 | 88.967 | 3.75 |
| periodic8_refresh | 89.907 | 3.75 |
| periodic8_all | 89.896 | 3.75 |
| spread_random | 89.790 | 3.75 |
| spread_oldest | 89.961 | 3.75 |
| spread_reactive | 90.128 | 3.75 |
| core_only | 83.013 | 1 |
| dense_refresh | 90.518 | 9 |

Primary result: oldest-first probes improve on periodic refresh by 0.0536 percentage points (paired seed-bootstrap 95% interval 0.0220–0.0858 points). This fails the prespecified practical target of 0.5 points. The stronger reference is periodic refresh, not the original periodic8. Against periodic8 the improvement is 0.993 points, but most of that is accounted for by refreshing acquired weights each batch.

Secondary/exploratory result: reactive redistribution improves on oldest-first by 0.1671 points (paired seed-bootstrap 95% interval 0.1365–0.1969 points) and on periodic refresh by 0.2207 points descriptively. Its largest improvements against periodic refresh appear in rapid drift (+0.6510 points), correlated features (+0.3294 points) and recurring drift (+0.2591 points). It is not a primary confirmatory finding. No optional signal: core-only outperforms all six matched-budget policies; spending the fixed budget is unnecessary in this condition.

## Reproduction

Run `node research/supervised-branch/benchmark.js > reproduced_supervised.json`. No external packages. results.json includes every stream, summary and paired seed-level bootstrap contrasts. No measured execution-time claim. The original v1.0 generator used NumPy; this is an independent JavaScript synthetic generator with different random draws and two additional conditions. Do not compare percentages directly to the original benchmark as if paired. Same stream supplied to each policy; acquisition selected before the current observations/labels; updates after prediction. Labels are available on every batch. The correlated and no-signal scenarios stress the simple marginal-weight model, not all realistic forms of drift. Equal costs and full feedback are assumptions, the dense reference is not an optimally trained classifier, and no established published competitor has been implemented. These exploratory data do not establish novelty or general superiority.

## Decision

Do not claim the primary hypothesis succeeded. Keep periodic refresh as a strong baseline. Retain reactive redistribution as a secondary candidate, subject to independent evaluation. Next research question: can a policy avoid unnecessary probes during stable or uninformative periods while maintaining a risk constraint? Evaluate variable acquisition budgets, established active-feature-acquisition methods and an external dataset; freeze the risk metric and eligibility rules first. No version-number inflation. AI-assisted research.
