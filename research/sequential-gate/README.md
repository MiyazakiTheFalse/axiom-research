# Sequential acquisition — value-gated, shrinkage-corrected Axiom

AI-assisted exploratory research. Builds directly on the supervised reactive variant. No originality, independent replication, or universal performance claim.

## Idea

Retain the mandatory core feature. Independently audit full feature rows with probability 1/8, and use only these labelled audit rows to update signed feature means after each batch (EWMA weight .5). Estimate feature importance from those means; on each case, sequentially acquire the strongest remaining feature only while its estimated one-step reduction in expected binary classification error exceeds a threshold. The final variant soft-thresholds estimated optional feature weights, sign(w)*max(|w|-0.10,0), for both scoring and ordering. Raw estimates are maintained separately.

For an observed half-log-odds score s, assume a remaining feature contributes wX, with X conditional on class Y normally distributed with mean Yw and variance one. Under the assumed independent Gaussian model, using a positive score by symmetry and p=1/(1+exp(-2|s|)), the current Bayes error is 1-p. The expected error after acquiring the next feature is p*Phi((-|s|-w²)/|w|)+(1-p)*Phi((|s|-w²)/|w|). The gate compares the estimated reduction with the threshold. The numerical CDF is approximate; the fitted weights and Gaussian assumptions are imperfect, especially for correlated features. This is a model-based heuristic, not a formal certificate of actual predictive risk.

Random audits are selected independently of current data and labels; their full acquisition costs count even if some values are unused for prediction. No labels are used to select features for the current prediction. The entire synthetic stream is pre-generated; acquisition costs count queried values, not actual physical I/O.

## First experiment

Protocol committed before execution: PROTOCOL.md. Separate development seeds 3000–3007 and final seeds 4000–4019. 840 development policy-stream runs and 700 final runs. The development-selected simple margin gate did not satisfy the eligibility criteria. The value gate with threshold .01 saved 23.132% of mean acquisition cost relative to reactive; accuracy difference -0.1564 percentage points, paired seed-bootstrap 95% interval [-0.2112,-0.1022] points. Worst environment difference -1.0655 points (no signal), narrowly worse than the -1 point limit. **Primary test failed.** Preserve these results.

## Second experiment

The correction was prompted by the first experiment's no-signal weakness. SHRINKAGE_PROTOCOL.md was committed before executing the second stage. New disjoint development seeds 5000–5007 and final seeds 6000–6019. Twelve shrinkage/threshold combinations considered on development data; the selected configuration was lambda=.10 and value threshold=.01. 840 development runs and 560 final runs. No tuning on the second-stage final seeds.

| Method | Accuracy (%) | Mean acquired blocks per prediction |
|---|---:|---:|
| Reactive supervised | 90.1440 | 3.7500 |
| Periodic refresh | 89.9136 | 3.7500 |
| Original value gate | 89.9954 | 2.8928 |
| Shrinkage-corrected value gate | 90.0950 | 2.7537 |

All prespecified second-stage targets passed:
- Development eligibility: yes.
- Mean acquisition cost reduction: 26.5678% (target >=15%).
- Mean accuracy difference against reactive: -0.0490 percentage points; paired seed-bootstrap 95% interval [-0.0951,-0.0008] points (lower limit must be >=-0.25 points).
- Worst environment mean accuracy difference: -0.8893 points (stable; target >=-1 point).

Compared with original value gate on identical second-stage streams, accuracy improved by 0.0996 points (95% paired interval [0.0715,0.1266]) and acquisition cost declined by 0.1391 blocks (interval [-0.1401,-0.1380]). This supports the shrinkage correction within the tested setup. Second-stage accuracy remains slightly lower than reactive overall; it is not an accuracy-superiority result. Rapid drift accuracy is higher; stable and gradual conditions are weaker.

## Reproduction

Node.js, no third-party dependencies.

    node research/sequential-gate/benchmark.js > reproduced_first.json
    node research/sequential-gate/shrinkage.js > reproduced_second.json

The scripts embed the previous generator and reactive implementation. Results files contain every run, development summaries, selected configurations, held-out summaries and paired bootstrap comparisons. All scripts were executed in a JavaScript environment before committing. Both deterministic replay checks passed. The two stages total 2,940 policy-stream runs, or 33,868,800 method-level predictions (not independent trials).

## Limitations and decision

Promote the shrinkage-corrected policy to the candidate for the next external benchmark, but retain reactive and the original value gate as baselines. These tests are synthetic, researcher-selected, and model-aware, and the second stage is a follow-up prompted by the first test rather than independent confirmatory research. Labels are available after every batch and sensor costs are equal. The confidence intervals are descriptive paired seed-cluster bootstrap intervals, not a simultaneous guarantee across all scenarios. Actual CPU time, physical sensor acquisition latency, memory, delayed feedback, real-world generalisation and performance against established published methods are not measured. The reported savings are simulated feature-acquisition counts, not measured CPU savings.

The broader idea draws upon established active feature acquisition, cost-sensitive sequential decision theory, online feature selection, randomised auditing and shrinkage. See PROTOCOL.md for references; in particular AFABench (https://arxiv.org/abs/2508.14734) and the active-feature-acquisition survey (https://ijcai.org/proceedings/2026/860). No external code was copied from those papers. Next: reproduce a published baseline and evaluate this candidate on independent, non-sensitive classification datasets at matched predictive risk and with measured end-to-end runtime. Do not announce a breakthrough on this evidence alone.
