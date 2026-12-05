# Axiom v1.1: exploratory omission certificate

5 December 2026. AI-assisted research note. Not peer reviewed; not a completed confirmatory v1.1 benchmark. No novelty claim.

## Question

Can a sparse random audit of paired binary predictions provide a useful simultaneous upper bound on realised disagreement, even under time-varying disagreement? This is a narrower question than the prospective protocol in ../research/necessary-computation.md. It does not measure predictive performance or actual computational savings.

## Mathematical construction

Let D_t in {0,1} denote the latent potential disagreement between a cheap and a reference prediction, defined before the audit draw. Let p_t be the known audit probability, chosen before observing D_t, and A_t the random audit indicator. Require p_t >= p_min > 0, and conditional on pre-draw information including D_t require A_t ~ Bernoulli(p_t). Observed hit H_t=A_t D_t; without audit it is zero. The reference can be computed after the draw if it is a fixed potential prediction unaffected by that draw.

Choose a constant h with 0 < h < -log(1-p_min), for 0<p_min<1. Define theta_t = -log(1-(1-exp(-h))/p_t). Then conditional on the pre-draw information,

    E[exp(h D_t - theta_t H_t)] = 1.

For D_t=0 this is immediate; for D_t=1 the expectation equals exp(h)*(1-p_t+p_t exp(-theta_t)) = 1. The product of these factors is a nonnegative martingale on the enlarged filtration, starting at one. Ville's inequality implies that, with probability at least 1-delta, simultaneously for every t,

    mean(D_1,...,D_t) <= [sum(theta_i H_i, i<=t)+log(1/delta)]/(h*t).

Although the martingale contains latent D, the inverted upper bound is observable. For a fixed finite grid of K h values, allocate delta/K to each and take the minimum of their bounds (and 1). This preserves simultaneous coverage by a union bound. The proof permits changing disagreement sequences and predictable adaptive audit probabilities under the stated conditional randomisation assumption. It does not require disagreement to be stationary.

Binary 0-1 excess loss relative to the reference is pointwise bounded by disagreement, but neither agreement nor this certificate establishes absolute accuracy. The certificate concerns realised cumulative disagreement, NOT next-step or future risk, instantaneous drift, or a guarantee for arbitrary retrospectively chosen windows. It cannot circumvent the observability barrier in the earlier note.

This is an elementary martingale construction, not an original concentration theorem. Relevant prior work includes Karampatziakis, Mineiro & Ramdas (2021), https://proceedings.mlr.press/v139/karampatziakis21a.html and Waudby-Smith et al., https://arxiv.org/abs/2210.10768 . Comparisons to modern confidence sequences remain outstanding.

## Reproduce

Install NumPy using the repository requirements; run:

    python v1.1/certificate_lab.py > reproduced_certificate.json

The script fixes 200 seeds per scenario (1000 through 1199, offset by scenario), 12,000 observations per stream, four scenarios and two paired audit policies, yielding 1,600 policy runs and 19.2 million policy-level observations (9.6 million underlying synthetic observations). These are simulated Bernoulli disagreement sequences, not predictions from trained classifiers. The context policy audits 30% of the high-context group (25% prevalence) and 10% of the rest; the fixed policy audits 15% uniformly. Shared randomness within a scenario/seed makes the comparison paired. The floor and nine-point h grid are fixed in code. A failure means any prefix of a stream violates its simultaneous bound. The Hoeffding baseline is the earlier note's union-bound construction. The 2% certificate threshold is descriptive, not the prospective 1 percentage point excess classification error target.

## Results and limitations

See results.json for all eight condition-level summaries. Fixed-policy mean final certificates: rare 1.086%, abrupt 2.985%, recurring 2.344%, anti-context 3.057%; old bound 20.517%, 21.931%, 21.422%, 21.989%, respectively. The maximum observed simultaneous failure fraction was 1.5% in any 200-replicate cell; 14 of 1600 policy runs failed (paired runs are dependent). This finite simulation is not a validation of all assumptions or a proof of coverage.

Context-targeted auditing gave a slightly narrower final bound in the rare scenario but wider bounds in all three other scenarios at approximately the same audit rate. Uniform audits are therefore a serious baseline. The low audit rate is imposed by the experimental design, not an achieved cost optimisation. No wall-clock performance, true sensor acquisition, model training, actual classification error, public datasets, detection delay, or independent reproduction is measured. No claim to outperform modern variance-adaptive or off-policy confidence sequences. Choices of scenarios, thresholds, grid and sample size were made during exploratory development, not independently preregistered.

## Next gate

Implement and compare competent published confidence-sequence baselines; then freeze the full trained-classifier benchmark protocol before held-out evaluation. A useful next question is whether valid certificates can remain informative in predeclared recent windows during drift, at a matched audit budget and with multiplicity correctly handled. The prospective 15% cost reduction goal has not been tested.
