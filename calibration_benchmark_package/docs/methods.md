# Binary methods and statistical assumptions

For vector estimates, matched populations, and label shift, see the [K-class guide](multiclass.md).

The [two-class walkthrough](../examples/binary_with_multiclass.ipynb) fits both APIs to the same counts. Use class order `[negative, positive]` and read `fit.estimate[1]` for the positive fraction. Use the binary API for fixed class quotas and the multiclass API for random calibration under label shift.

## Model and inputs

The binary API estimates positive-class prevalence with random or stratified calibration. Random calibration assumes matched population prevalence. `V=[V0,V1]` counts target predictions. `C=[[TN,FP],[FN,TP]]` has true classes in rows and predicted classes in columns. Arrays are ordered (0,1). `N=sum(V)` and `m=sum(C)` must be positive. For stratified methods using calibration, both fixed row quotas must be positive. Counts must be finite nonnegative integers; integral floats are accepted. Booleans, complex values, strings, fractional counts, and totals above `2**53-1` are rejected.

Let pi be true-positive prevalence, f the false-positive rate, t sensitivity, and q=f+(t-f)pi. Conditional on a fixed classifier:

- `V ~ Multinomial(N, [1-q,q])`.
- `vec(C) ~ Multinomial(m, [(1-pi)(1-f),(1-pi)f,pi(1-t),pi*t])`.
- The two samples are independent. Calibration row totals n0,n1 are random.

The classifier is assumed fixed; its training uncertainty is not modeled. For random calibration the same pi, f, and t apply to both populations. For stratified calibration, `FP~Bin(n0,f)` and `TP~Bin(n1,t)` condition on fixed row sizes; their ratio is not a prevalence observation. The target and calibration share f and t. Equal population prevalence does not require equal observed proportions. Equality of *overall accuracy alone* would not suffice to identify these methods under future shifts; transportability concerns class-conditional f and t.

Matched prevalence here means equality between the calibration and target populations. It does not model the classifier training population or establish equality of training and calibration distributions.

## Methods

Write qhat=V1/N, fhat=FP/n0, that=TP/n1, d=that-fhat.

1. **Classify-and-count** returns qhat and optionally an exact binomial Clopper–Pearson interval for q. It is a baseline for predicted prevalence; the package's evaluation does not silently call its interval a prevalence interval.
2. **Raw corrected count** returns r=(qhat-fhat)/d. Its variance is
   `v=[qhat(1-qhat)/N + (1-r)^2*fhat(1-fhat)/n0 + r^2*that(1-that)/n1]/d^2`.
   The point and Wald interval `r +/- z*sqrt(v)` are untruncated. This extends the fixed-quota notebook's formula by using realized row sizes. It is a first-order asymptotic approximation, not a finite-sample exact interval.
3. **Constrained correction** returns clip(r,0,1), the exact binary constrained least-squares solution for nonsingular stochastic confusion rows, including reversed classifiers with t<f. Its percentile interval resamples target predictions and, for random calibration, the complete calibration table. For stratified calibration, it independently resamples predictions in each fixed-size calibration row. Optional `interval="asymptotic"` clips the two **raw** Wald endpoints; it does not recenter on the clipped point.
4. **Shrinkage correction** replaces each row by `(C_row+lambda*H_row)/(n_row+lambda)`, where `H=[[1-epsilon,epsilon],[epsilon,1-epsilon]]`. Defaults lambda=20 and epsilon=.05 add `[[19,1],[1,19]]`. The same fixed pseudocounts are used in every bootstrap attempt.
5. **Moment propagation** draws independent component posteriors for q, f, t, all using Beta(1,1) by default; it projects each correction and reports their mean and equal-tail quantiles. The API's `component_prior=(a,b)` means success/failure parameters. This is a component propagation procedure, not the structural full posterior.
6. **Weak full Bayes** uses independent Beta(1,1) priors on pi,f,t and the matched likelihood below.
7. **Shrinkage full Bayes** uses pi~Beta(1,1), f~Beta(lambda*epsilon,lambda*(1-epsilon)), t~Beta(lambda*(1-epsilon),lambda*epsilon), matched to the row pseudocounts in method 4.
8. **Matched MLE** defines `c_j=sum_i C_ij`, `b_j=C_1j/c_j`, `r_j=(V_j+c_j)/(N+m)`, `p=sum_j b_j*r_j`, and `A=sum_j b_j^2*r_j`. The estimate is p and variance is `(A-p^2)/(N+m)+(p-A)/m`. A calibration-empty predicted column with target mass makes the estimate nonunique; a column absent from both samples contributes zero.
9. **Raw PPI** returns `qhat+(FN-FP)/m`. Variance is `qhat*(1-qhat)/N + [(FN+FP)/m-((FN-FP)/m)^2]/m`. Point and Wald endpoints remain untruncated. Variances use empirical-distribution plug-in moments, without sample-size-minus-one corrections.
10. **Labels** returns n1/m with a Clopper–Pearson interval. This is complete-case estimation using calibration true labels only; predictions play no role. MLE, PPI, and Labels require representative random calibration and are rejected for fixed class quotas.

Clopper–Pearson endpoints use Beta quantiles with exact 0/1 endpoint conventions. Requested confidence levels determine all quantiles and normal critical values.

## Bayesian computation

The observed matched likelihood, up to combinatorial constants, is

`Bin(V1;N,q) * Bin(n1;m,pi) * Bin(FP;n0,f) * Bin(TP;n1,t)`.

The `Bin(n1;m,pi)` factor is essential. The historical quota-based binary CIMH sampler omits this factor by design and is available only for stratified calibration. Explicit `bayes_backend="gibbs"` samples this same matched posterior using conjugate latent-label Gibbs updates:

- x~Bin(V1,pi*t/q) and y~Bin(V0,pi*(1-t)/(1-q)).
- pi~Beta(a_pi+n1+x+y, b_pi+n0+N-x-y).
- f~Beta(a_f+FP+V1-x, b_f+TN+V0-y).
- t~Beta(a_t+TP+x, b_t+FN+y).

The default random-calibration backend, `bayes_backend="stan"`, preserves the original Stan model text, prior orientation, NUTS settings and ArviZ diagnostics. It requires an existing CmdStan installation. An explicit output directory retains the chain files and parameter summary. Its trajectories differ from Gibbs even with the same seed. The default `auto` resolves to Stan for random calibration and original CIMH for stratified calibration. CIMH currently supports one chain and a uniform prevalence prior, with descriptive one-chain split-half stability/ESS diagnostics. Its exact original draw ordering is preserved in historical runners.

The retained draws give the posterior mean and marginal equal-tail interval. Independent chain streams and dispersed initial values support cross-chain diagnostics. Rank-normalized/folded split R-hat, bulk and tail effective sample size, mean effective sample size and MCSE are computed for pi,f,t,q. Low-information or poorly mixing chains remain flagged even when point estimates are finite. Diagnostic thresholds are heuristic checks, not proof of convergence or precision. Exact floating-point boundary draws are reported in diagnostics if numerical safeguards are needed.

Validation uses an independently derived exact finite Beta mixture for small N: sum over all x in 0..V1, y in 0..V0, weight each configuration by its binomial multiplicities times the three Beta functions, and integrate pi analytically. This directly tests the calibration-composition likelihood factor and prior orientation. It does not replace future comparison against the saved Stan production run at research scale.

## Explicit failure policy

- Invalid shapes/counts/options raise exceptions before fitting.
- Inverse methods with an empty calibration true-class row return `empty_calibration_class`; shrinkage/Bayes can use their proper prior information instead.
- `abs(t-f)<=tol` returns `nonidentifiable` for inverse methods. The main API does not reproduce the generic source solver's arbitrary boundary tie-break. The binary reproduction walkthrough preserves the archive’s tie-break.
- For constrained and shrinkage percentile intervals, `bootstrap_invalid="auto"` selects `"min_80pct"` in both calibration designs. The fit attempts the requested number of resamples once. It takes the requested quantiles of all finite corrected draws if at least ⌈0.8 × attempts⌉ are usable. Finite draws clipped to 0 or 1 count as usable.
- With some omitted draws and enough usable draws, the fit reports `bootstrap_partial` and returns the interval. Below the minimum it reports `bootstrap_incomplete`, retains the original point estimate and returns NaN bounds. Diagnostics give the minimum, attempted, usable and invalid counts. An undefined original fit still reports its own failure status.
- For source reproduction, `bootstrap_invalid="fail"` requires all attempts to succeed and `"omit"` requires one finite draw. The archived random and stratified workflows apply their source policies. [Paired coverage and width results](validation.md#binary-bootstrap-interval-coverage)
- No interval requested means None endpoints; a failed requested interval means NaN endpoints.
- Finite Bayesian results with problematic diagnostics have `sampler_diagnostic_flag`, not `ok`.

Stan caches its compiled model and uses a temporary fit directory by default. Provide `stan_directory` to keep chain files and the diagnostic summary.

## Historical naming map

| Package method | Binary notebook | Random-calibration implementation |
|---|---|---|
| classify_count | E0, no interval | E0, CP for q |
| corrected_count | E1/E2 | additional diagnostic method |
| constrained_bootstrap | E3 | E1 |
| shrinkage_bootstrap | E4 | E2 |
| moment_propagation | E5 | E3 |
| bayes_weak | E6, quota likelihood | E4, matched likelihood |
| bayes_shrinkage | E7, quota likelihood | E5, matched likelihood |
| mle / ppi / labels | absent | MLE / PPI / Labels |

Source paths are relative to the parent repository root, outside `calibration_benchmark_package/`. Primary sources are `binary-random-calibration/results/full_20260922T011446_433534Z/source_snapshot/prevalence_k5_parallel.py` (random counts, bootstrap, components, Stan likelihood), `binary-random-calibration/binary_core.py` (K=2 adaptation), `multiclass-added-estimators/run_experiment.py` (matched MLE/PPI), and the original binary notebooks (raw correction and projected Wald). The binary methods described here implement the random and stratified calibration designs in those sources.
