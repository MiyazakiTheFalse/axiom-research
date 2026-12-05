# Axiom v1.2 — finite-population computational irreducibility benchmark

5 December 2026. AI-assisted mathematical research note. Not peer reviewed. No claim of an original theorem, general computational lower bound, or measured speedup.

## Scope

Axiom's v1.1 certificate concerns cumulative disagreement under randomized online audits. This note instead isolates a fixed finite-population decision problem for benign binary classification. It establishes an exact minimax reference-query count within a narrow observation model. The result is a benchmark against which later contextual or online methods can be judged, not a replacement for the v1.1 anytime certificate.

## Model

N cheap classifier predictions and their corresponding fixed potential reference predictions define a latent binary disagreement vector. All vectors with exactly m disagreements are permitted (the result also applies to at least m). A query of an index reveals a disagreement with known sensitivity q, independently across distinct queried disagreement indices; it never reports a false disagreement. Queries reveal only the hit bit, not additional information about other indices. The policy has no informative side information about the locations of disagreements, and uses at most k distinct reference queries on every path. Repeated queries are excluded. Detection means at least one observed hit; unsupported alarms do not count. The vector is fixed independently of the policy's private randomness and the measurement noise. All reference query costs are equal; other costs are excluded. Offline/fixed-horizon evaluation only.

## Exact minimax benchmark

Let H be a hypergeometric random variable with population N, disagreement count m and sample size k. Define

    F(N,m,k,q) = E[(1-q)^H]
               = sum_h C(m,h) C(N-m,k-h) (1-q)^h / C(N,k),

where the sum runs from max(0,k-(N-m)) to min(m,k), and 0^0 is interpreted as 1.

The minimum achievable worst-case probability of no detected disagreement, over all permitted randomized adaptive policies, is exactly F(N,m,k,q).

Proof: condition on a policy's private random seed. Its all-zero observation path determines a fixed set S of at most k distinct queried indices. Pad S to k arbitrarily; this cannot increase the probability of a miss for any fixed disagreement set D. Under a uniform prior over m-element disagreement sets, the probability of all-zero responses for a padded set is E[(1-q)^|S intersection D|]=F. Therefore the original policy's average miss probability over this prior is at least F, including after averaging its random seed. The largest miss probability over fixed D is at least that average. Conversely, querying a uniformly selected k-element subset without replacement gives exactly F for every fixed D of size m, attaining the lower bound. The function is nonincreasing in m by coupling nested disagreement sets and in k by coupling nested samples. Thus the same worst-case value applies to the class of vectors with at least m disagreements.

For q=1 this reduces to the familiar zero-hit hypergeometric probability:

    F(N,m,k,1) = C(N-m,k)/C(N,k),

with the numerator zero when k>N-m.

Consequently, the minimum hard query budget for miss probability at most delta is the smallest k in [0,N] satisfying F<=delta, or infeasible if F(N,m,N,q)>delta. In particular, for m=1, F=1-q*k/N, which explicitly exhibits the irreducible cost of searching for a single disagreement. With q=.8 and delta=.05, even querying all indices once cannot meet the target for m=1.

This is a standard finite-population acceptance-sampling formula combined with an elementary minimax argument. Acceptance sampling and hypergeometric inference have substantial prior literature. See Pacific Northwest National Laboratory, https://vsp.pnnl.gov/help/vsample/Design_Building_Compliance_Sampling.htm ; Sample Size Determination for Food Sampling (2023), https://doi.org/10.1016/j.jfp.2023.100134 ; and Waudby-Smith & Ramdas (2020), https://arxiv.org/abs/2006.04347 , for sequential confidence sequences without replacement. The result is not presented as new mathematics. The proposed research contribution is to use exact benchmarks to assess the costs and information assumptions of reversible computational omission.

## Reproduction

Run Node.js with no third-party dependencies:

    node v1.2/irreducibility.js > reproduced_v12.json

The numerical implementation calculates the hypergeometric expression using log factorials, searches for the minimum k by monotonicity and checks both sides of the decision boundary. It uses floating-point arithmetic and a 1e-12 threshold comparison tolerance, not exact rational arithmetic. The exhaustive check enumerates all disagreement sets and all possible uniform sample subsets for N=1 through 9, two sensitivities (1 and .8), and all allowed m and k. This checks the formula numerically (768 parameter combinations, 18,432 comparisons, maximum absolute difference about 1.78e-15); it does not enumerate arbitrary adaptive policies. Their minimax bound follows from the proof. All code and results were generated and executed in a JavaScript environment before committing.

## Results

For N=12,000 and delta=.05, minimum hard query budgets with perfect audits are 29, 295, 583, 2650 and 11400 for m=1200,120,60,12,1 respectively. At sensitivity .8 these budgets are 36,369,730,3313 and infeasible. See results.json for the boundary probabilities and complete outputs. These are analytical model calculations, not observations from trained classifiers. The 295-query result is a detection guarantee conditional on at least 120 fixed disagreements; observing no hits is a test rejecting that hypothesis at the specified error level, not a posterior probability of accuracy. Disagreement is not absolute classifier error. Omitted reference query counts are not measured end-to-end computation or time savings.

## Limits and next step

The guarantee does not hold unchanged if an audit has correlated errors, false positives, variable costs, repeated measurements, changes potential predictions, or receives informative context or other side observations. The fixed-budget result cannot be applied to arbitrary stopping rules or a moving window without additional statistical work. In particular, the theorem does not imply that adaptive acquisition is useless: it shows why information beyond the hit bit is necessary to improve the worst-case bound under this exact model. There is no cryptographic application or experiment here.

The next research question is whether independently validated, genuinely predictive contextual information permits certified reductions below this uninformative baseline. Establish a contextual model, compare uniform sampling with standard stratified sampling and context-informed policies under an explicit risk guarantee, and stress-test misspecified context. Separate fixed-horizon guarantees from online validity, and account for the cost of obtaining context. No empirical superiority, novelty, or independent replication has been established.
