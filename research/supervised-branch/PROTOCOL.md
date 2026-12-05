# Supervised Axiom branch — distributed audits

Exploratory protocol, fixed before executing the new seed range. This is a direct conceptual extension of research/v10_baseline_audit.py, not a claim of novelty or a preregistration independent of the researcher. Existing online active feature acquisition under drift includes https://doi.org/10.1007/s12243-020-00775-2 and https://ijcai.org/proceedings/2023/463; published methods are not yet reproduced here.

Question: given the same acquisition allowance as periodic supervised top-two, is it better to spread exploratory queries across time instead of acquiring every sensor at once?

Benchmark: independent JavaScript generator (not a byte-equivalent port of the archived NumPy generator). 120 batches of 96 binary-classification cases, 8 optional features and one mandatory core. 20 new seeds 2000–2019, 7 equally weighted scenarios: stable, recurring, rapid, gradual, sign change, correlated redundant features, and no optional signal. All policies see the same stream per scenario and seed. Labels and estimates are used only after prediction. Simulated costs are equal per feature block. No real sensor or external data.

Methods:
- periodic8: original supervised top-two logic, all features acquired every eighth batch; only preselected two used in prediction, full audit updates weights.
- periodic8_refresh: same schedule, but refresh acquired weights every batch with exponential averaging (weight .5 on latest batch).
- periodic8_all: same as refresh but use all acquired features in prediction on audits.
- spread_random: six extra single-feature probes per eight batches, random omitted-feature choice, refresh acquired weights, use all acquired features in prediction.
- spread_oldest: same as random, but probe the least recently acquired omitted feature; deterministic tie break by index.
- spread_reactive: same six extra probes per eight batches, but spread or concentrate them (at most three per batch) based on whether the previous batch's observed active signal has weakened by 25% or more relative to its pre-update estimate; select oldest omitted features. Enforce exact per-window budget.
- core_only and dense_refresh as unmatched-cost reference points.

All six budget-matched policies spend 3.75 blocks per case (one core, two active, and six extra block acquisitions per eight batches). Initial weights .85 for first two optional features, zero otherwise; fixed core weight .95; rank by absolute estimated strength, no future labels or hidden features for acquisition. For full audit, periodic8 replaces weights, other policies average. Cost must be asserted exactly. Spread policies may use extra acquired blocks with their existing weights before learning from the current labels. No test-seed tuning.

Primary candidate: spread_oldest versus periodic8_refresh and periodic8_all, mean stream accuracy at equal cost. Practical target: at least +0.5 percentage points against the stronger of those baselines, with a paired seed-cluster 95% interval excluding zero. Secondary: compare random and reactive schedules, scenario breakdown and failure cases. Bootstrap the 20 independent seed-level averages, not individual predictions. No confirmatory claim: generator and policies researcher-selected, no published competitor yet, no external dataset or end-to-end timing benchmark. A failure is a valid result. Preserve source and all run-level results.
