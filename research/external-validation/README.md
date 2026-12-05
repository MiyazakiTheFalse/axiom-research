# External validation: the synthetic success did not transfer

AI-assisted exploratory research. The protocol was committed before executing the benchmark (d3d8d0512d438722487a0cdd141bbaf88073309c). The candidate is a transfer of the frozen synthetic gate, with training-derived initialisation and scaling. See PROTOCOL.md.

## Reproduction

Run Python 3.13.5 with numpy==2.3.5, scipy==1.17.0, scikit-learn==1.8.0 and threadpoolctl==3.6.0. Run `python research/external-validation/benchmark.py` to produce results.json beside the script. Digits and wine datasets are bundled in scikit-learn. No network download is needed. split-results.csv archives all 120 runs with exact correct-prediction counts and acquisition totals, rounded balanced accuracy and timing. The script generates complete machine-precision results and selected validation configurations. Training, validation and test sets are disjoint within each split, with ten overlapping stratified splits per dataset. Deterministic prediction and cost replay checks passed.

## Results

120 policy-split runs; 23,760 method-level test predictions (not independent observations). Accuracy %, mean feature acquisitions per case, measured microseconds per case (training excluded, mean of split-level medians of three timed repeats).

| Dataset | Method | Accuracy | Acquisitions | us/case |
|---|---|---:|---:|---:|
| Digits odd/even | dense logistic | 91.333 | 60.400 | 1.084 |
| Digits | core logistic | 81.167 | 1.000 | 1.092 |
| Digits | fixed-prefix logistic | 90.139 | 23.500 | 1.092 |
| Digits | logistic cascade | 90.722 | 15.294 | 13.553 |
| Digits | Axiom | 81.972 | 9.660 | 6.767 |
| Digits | Axiom no-audit | 83.361 | 1.518 | 4.751 |
| Wine class 0 vs rest | dense logistic | 98.333 | 13.000 | 1.193 |
| Wine | core logistic | 91.944 | 1.000 | 1.176 |
| Wine | fixed-prefix logistic | 94.722 | 3.800 | 1.171 |
| Wine | logistic cascade | 96.111 | 1.458 | 1.652 |
| Wine | Axiom | 97.778 | 3.047 | 6.468 |
| Wine | Axiom no-audit | 97.778 | 1.483 | 5.130 |

Both primary tests failed. Digits: 36.84% fewer acquisitions versus cascade but 8.75 percentage points less accuracy; 9.36 points less than dense. Wine: accuracy within 1 point of dense and above cascade, but acquisition cost 108.95% higher than cascade. The no-audit ablation on wine matches Axiom accuracy and reduces cost; its mean cost is still slightly above cascade, which has lower accuracy. Wine test partitions are only 36 cases, so a full batch online update cannot affect subsequent predictions; this is not evidence against online adaptation under drift. Digits test partitions contain 360 cases and online updating lowered mean accuracy relative to no-audit. The latter is an ablation finding, not proof of a general causal mechanism.

## Interpretation and decision

Do not promote the current gate as a general-purpose method. The independent Gaussian model may overstate the certainty of correlated or non-Gaussian features, and marginal feature strengths may miss complementary interactions. These explanations are hypotheses, not established causes. Full-row audit overhead scales with feature count. The next experiment should distinguish prediction-model error, stopping-policy error and audit-policy cost using a discriminative or correlation-aware model and validation-calibrated stopping, with stronger comparisons on new datasets/splits. Do not tune on the evaluation outcomes and then present them as confirmation.

Physical sensor costs were not measured; all features were preloaded, training-derived preprocessing and test array preparation were outside the timed region, and the timing reflects the policy's Python implementation including online updates, not true acquisition latency. No explicit drift was induced; shuffled train/test splits do not evaluate chronological distribution shift. Repeated partitions overlap and should not be treated as independent subjects. No real-world deployment, independent replication or mathematical novelty claim. The intended external UCI occupancy data and official AFABench package could not be downloaded in the offline runtime. The logistic cascade is a trained local baseline, not a reproduction of a published AFA method. Compare with AFABench (https://arxiv.org/abs/2508.14734) when accessible.

Data documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html and https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html .
