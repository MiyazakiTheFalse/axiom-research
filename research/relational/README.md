# Relational acquisition — results

AI-assisted exploratory study. Protocol committed before execution (82f7ade5e26f32a6f887d1c5715eb8cbc8cded8b). Run `python research/relational/benchmark.py` with Python 3.13.5, NumPy 2.3.5, scikit-learn 1.8.0, SciPy 1.17.0 and threadpoolctl. Generates all 350 split-level results, 184730 method-level test predictions, and timing measurements in results.json.

The shared model learns a smoothed joint distribution of six binary features and class labels from training samples. Each feature can be unknown, zero or one. The 729 partial states are solved with one-step stopping, committed two-step lookahead, or exact finite-state Bellman recursion. For state s, stopping risk is the smaller class posterior, and the acquisition action value is .02 plus the expected child-state risk-to-go. Exact planning minimises this objective under the fitted distribution, not necessarily the held-out distribution. Two-step policy can replan after a committed pair or when the second action is not selected. This is an application of known planning methods, not a novel algorithm.

Mean test accuracy (%), feature count, and error + .02 * feature count (lower objective is better). Values rounded.

| Task | Method | Accuracy | Cost | Objective |
|---|---|---:|---:|---:|
| XOR | greedy |55.01|0.400|.45790|
| XOR | two_step |94.63|2.000|.09370|
| XOR | exact |94.63|2.000|.09370|
| XOR | full_table |94.63|6.000|.17370|
| XOR | tree |94.63|5.904|.17177|
| XOR | forest_full |94.63|6.000|.17370|
| Routed XOR | greedy |50.36|0.000|.49640|
| Routed XOR | two_step |79.38|2.647|.25913|
| Routed XOR | exact |94.63|3.000|.11370|
| Routed XOR | full_table |94.63|6.000|.17370|
| Routed XOR | tree |94.63|5.916|.17201|
| Routed XOR | forest_full |94.63|6.000|.17370|
| Digits | greedy |81.20|1.295|.21387|
| Digits | two_step |82.65|1.821|.20993|
| Digits | exact |83.28|2.261|.21243|
| Digits | full_table |83.76|6.000|.28241|
| Digits | tree |83.06|5.352|.27648|
| Digits | forest_full |83.83|6.000|.28167|
| Wine | greedy |95.37|1.619|.07867|
| Wine | two_step |95.37|1.791|.08211|
| Wine | exact |96.85|1.944|.07037|
| Wine | full_table |97.41|6.000|.14593|
| Wine | tree |95.93|2.002|.08078|
| Wine | forest_full |96.85|6.000|.15148|
| Iris | greedy |72.67|.780|.28893|
| Iris | two_step |83.11|2.011|.20911|
| Iris | exact |83.56|2.084|.20613|
| Iris | full_table |81.33|6.000|.30667|
| Iris | tree |80.22|2.413|.24604|
| Iris | forest_full |80.89|6.000|.31111|

Two-step minus greedy objective: XOR -.36420, routed XOR -.23727, digits -.003937, wine +.003444, iris -.079822. All five exploratory criteria pass, but wine merely stays within the permitted .01 degradation; it does not improve. Exact lookahead matches or beats two-step on four tasks, with two-step better on held-out digits. The stronger forest and tree outperform two-step on routed XOR in objective. XOR gains demonstrate an expected known mechanism, not a novel result. Exact lookup inference averages about 0.96, 1.31, 1.07, .97 and 1.03 microseconds per case in task order; preloaded vectorised full table is faster on every task. Runtime includes prediction and acquisition counting, not physical feature acquisition. The full table and tree/forest use different vectorisation; timing is implementation-specific.

## Limitations and deviations

Iris has four actual variables, padded with two constant binary features to keep the same six-feature state space; dense policies are charged six in this benchmark, artificially inflating their cost by two. Do not interpret iris dense comparisons as real sensor savings. Digits and wine were previously examined, although the splits differ, so they are not independent dataset-family validation. Features are selected on training only by marginal mutual information and binarised; this may discard interactions before planning, and the restricted six-feature digits accuracy is not comparable to the earlier full-resolution dense baseline. There is no logistic cascade in this experiment; the frozen protocol instead compares trees and full forests. No published AFA implementation was reproduced; no real-world drift or online audit adaptation evaluated. Repeated splits overlap, and no independent replication or statistical significance claim. The objective and thresholds were researcher-selected. Full state enumeration grows as 3^D, and the number of observations needed for reliable joint estimates also grows rapidly. A scalable decomposition or adaptive search method is the natural next question, to be compared with exact planning on small tasks and published AFA baselines on larger tasks. The detailed run-level JSON can be regenerated from the script; the table above archives summary results. All deterministic checks passed.
