# Axiom research programme: the science of necessary computation

Status: public research proposal, 5 December 2026. AI-assisted draft; not peer reviewed. No priority or novelty claim. This is prospective work, not a report of completed experiments.

## Central question

How much of a classifier's computation can be omitted while retaining a defensible, auditable statement about the resulting loss, under changing conditions?

Axiom v1.0 is a preliminary synthetic streaming-classification experiment. Its adaptive ablation heuristic reduced simulated acquisition cost and improved accuracy relative to the particular fixed baselines, but lost on measured CPU time and under rapid drift. It is not evidence of general superiority. This programme preserves the v1.0 record rather than redefining it.

## Related research and differentiation

- Active feature acquisition (AFA) already studies which features to query and when to stop: IJCAI 2026 survey, https://ijcai.org/proceedings/2026/860
- AFA under feature drift already exists: https://doi.org/10.1007/s12243-020-00775-2
- Online decision trees with active feature acquisition and concept drift: https://ijcai.org/proceedings/2023/463
- Early exits with anytime-valid prediction sets: https://proceedings.mlr.press/v244/jazbec24a.html
- Off-policy confidence sequences: https://proceedings.mlr.press/v139/karampatziakis21a.html
- Anytime-valid off-policy inference under changing distributions: https://arxiv.org/abs/2210.10768
- Conformal risk control: https://arxiv.org/abs/2208.02814

The candidate contribution is a practical and theoretical trade-off between reversible omission, audit expenditure, the statistical certificate of realised excess loss, and detection delay under drift. These individual ideas have precedents. A systematic literature review must establish whether the exact combination, results or bounds are new.

## Definitions and initial mathematical baseline

For stream step t, fix a cheap predictor and a full reference predictor before the random audit draw. Let D_t = 1 if their binary decisions differ, 0 otherwise. If both decisions and the true label exist, the excess 0-1 loss of the cheap prediction relative to the reference is at most D_t. Agreement with a reference is not equivalent to correctness.

Let A_t be a fresh Bernoulli audit indicator with known probability p_t >= p_min > 0, conditional on the pre-audit history and latent potential outcomes. The audit must be independent of the current unobserved potential outcomes conditional on the information used to choose p_t. Full features and predictions are acquired only on audited observations. The random draw must not change either potential prediction; both models are frozen for this step. Record p_t before drawing A_t. The estimator Z_t = A_t D_t / p_t is observable (zero without audit). Conditional on the pre-draw information including D_t, E[Z_t] = D_t.

For any delta in (0,1), an elementary simultaneous upper bound for the realised average disagreement is

    U_t = min(1, mean(Z_1,...,Z_t) + sqrt(log(t*(t+1)/delta)/(2*t*p_min^2))).

Proof sketch: Z_t-D_t is a martingale difference with conditional interval width at most 1/p_min. Hoeffding's conditional exponential bound implies the one-sided fixed-t tail exp(-2*t*epsilon^2*p_min^2). Allocate failure probability delta/[t(t+1)] to time t and apply the union bound; these allocations sum to delta. Thus with probability at least 1-delta the upper bound holds simultaneously at all t. The same bound upper-bounds the realised mean excess 0-1 loss. It can be vacuous at low audit probabilities and says nothing about the next observation. It is an elementary baseline, not an original concentration inequality. For multiple windows or models, account for multiplicity. Compare with modern variance-adaptive confidence sequences rather than claiming superiority over them.

### An observability barrier

Construct two streams with identical observable histories until an audit of an omitted source. In the null stream the omitted source does not change; in the alternative it changes at time tau without changing any unaudited observations or feedback. Couple the algorithm's random draws between worlds. On the event that no such audit occurs during the next L steps, its observations and alarms are identical in both worlds.

If the null false-alarm probability in that interval is at most alpha, then

    P_alternative(no alarm in interval) >= P_null(no audit in interval) - alpha.

Proof: on the coupled no-audit event, a missed alarm in the alternative is the same as a missed alarm in the null. Subtract the null probability of any alarm from the no-audit probability. For independent Bernoulli audits at constant p this becomes (1-p)^L - alpha (truncate below at zero). This is a restricted indistinguishability argument, not a universal drift detection bound. For non-random periodic audits the no-audit probability must be evaluated under the actual schedule and change-time assumptions. It applies only when all non-audit observations, including feedback, are indistinguishable; obvious changes visible to the cheap predictor are outside its scope. It concerns detection of the hidden change, not necessarily degradation of cheap-predictor accuracy.

## Prospective v1.1 experiment

Hypothesis: adaptive randomized omission audits with a predeclared risk budget can reduce total feature acquisition cost compared with strong fixed-rate/randomized and periodic audit baselines, at matched realised predictive quality and acceptable detection delay. If not, report a negative result.

Design:
- Benign synthetic binary classification and public non-sensitive classification streams; no cryptographic tasks.
- Separate development seeds 0–19 and frozen evaluation seeds 1000–1049. Choose public datasets and exact preprocessing in an immutable protocol amendment before running evaluation; this document is a proposal, not a completed preregistration.
- Include stable, recurring, abrupt, gradual, invisible-to-core drift and correlated or joint feature changes. A deliberately indistinguishable paired-world stress test is required.
- Train a regularized dense classifier and a cheap predictor on identical allowable training data. Include fixed masks, fixed-rate random audits, periodic audits, v1.0 and a competent published AFA/streaming baseline where reproducible. Compare equal budget points and disclose any unavailable implementation. Include a full-information oracle as an explicitly non-deployable ceiling.
- Report prequential predictions (test before update); freeze current predictions before audits; labels arrive only after prediction. Audit policy must never read hidden data to choose the audit. Track acquisition, reference inference, policy overhead, memory, wall-clock time and label availability separately. Record random seeds, environment, audit decisions, propensities, component state and predictions.
- Primary comparison: mean cost at no more than one percentage point excess classification error relative to the trained dense reference, evaluated with paired stream-level uncertainty. Require at least 15% mean total acquisition cost reduction versus the strongest feasible matched-risk audit baseline as a prospective practical target, not a guaranteed outcome. If no method meets the risk constraint, report that explicitly.
- Secondary outcomes: observed simultaneous certificate failure rate, interval width, fraction of time certificate is informative, detection delay and missed-change fraction, false alarms, risk after change, actual CPU time. Separate descriptive and confirmatory analyses; do not equate millions of correlated predictions with millions of independent trials.
- Before confirmatory experiments, specify exact audit schedule, model training, comparison grid, uncertainty procedure, multiplicity treatment and eligibility of datasets. Freeze code, configuration, and test seeds in a dated commit.
- Negative results count. Do not retune on the held-out results and present the retuned result as confirmation. Preserve benchmark artefacts and request independent reproduction.

## Publication gates

1. Reproduce v1.0 from the public source, independently of the original development environment; report discrepancies.
2. Complete a novelty review including risk-controlled feature acquisition, selective prediction, online monitoring and change detection.
3. Obtain external technical review of the proof assumptions and compare to existing confidence-sequence methods.
4. Freeze protocol, implement baseline harness, run held-out benchmarks and publish all results with exact versions.
5. Only if warranted, prepare a citable archival release and manuscript; report author contributions and AI assistance accurately. Invite researchers to challenge claims and replicate results. No assertion of peer review, priority, or guaranteed recognition.

Working motto: Intelligence is not the amount of computation performed, but the amount that can be omitted without unacceptable loss.
